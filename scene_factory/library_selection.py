"""Deterministic asset selection and explicit floor/surface placement.

The model provides semantic intent and world XY. This module never invents
missing assets or treats an AABB top as a surface. By default it never moves
XY to hide a failure; the opt-in selection.settle_max_shift_m lets it move each
object to the nearest free spot within that many metres (and accept a child
whose centre rests on its support with most of its footprint supported), and
records every move. Collision checks are conservative oriented boxes, not
full mesh physics.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

if __package__:
    from . import _enable_legacy_imports
    _enable_legacy_imports()
from auto_asset_binding import normalize_options
from multiview_spec import validate
from library_layout import validate_layout


class LibrarySelectionError(ValueError):
    def __init__(self, message, report):
        self.report = report
        super().__init__(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _rotate(point, yaw):
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    return [c*point[0]-s*point[1], s*point[0]+c*point[1]]


def _corners(position, dimensions, yaw):
    return [[position[0]+p[0], position[1]+p[1]]
            for p in [_rotate([x*dimensions[0]/2,y*dimensions[1]/2],yaw)
                      for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]]]


def _inside(point, polygon, tolerance=1e-6):
    if len(polygon) < 3:
        return False
    signs = []
    for a,b in zip(polygon, polygon[1:]+polygon[:1]):
        cross = (b[0]-a[0])*(point[1]-a[1])-(b[1]-a[1])*(point[0]-a[0])
        if abs(cross)>tolerance:
            signs.append(cross>0)
    return bool(signs) and (all(signs) or not any(signs))


def _overlap_xy(left, right, tolerance=.002):
    for polygon in (left,right):
        for a,b in zip(polygon, polygon[1:]+polygon[:1]):
            normal = [-(b[1]-a[1]),b[0]-a[0]]
            length = math.hypot(*normal)
            if length <= 1e-12:
                continue
            axis = [v/length for v in normal]
            l = [sum(x*y for x,y in zip(p,axis)) for p in left]
            r = [sum(x*y for x,y in zip(p,axis)) for p in right]
            if min(max(l),max(r))-max(min(l),min(r)) <= tolerance:
                return False
    return True


def _fit(asset, target, options, footprint=False):
    source = [v*asset['meters_per_unit'] for v in asset['dimensions_import_units']]
    ratios = [a/b for a,b in zip(source,target)]
    fixed = asset.get('placement_rules',{}).get('allow_uniform_scale') is False
    def result(scale):
        dimensions = [x*scale for x in source]
        return scale,dimensions,max(abs(a-b)/b for a,b in zip(dimensions,target))
    if footprint and not fixed:
        # Settle mode: prefer the scale that keeps the asset inside the model's whole
        # target box, so stacks do not grow and floor-to-ceiling items stay under the
        # ceiling; else one that keeps only the footprint inside, so a row of objects
        # laid out edge to edge still fits.
        for limit in (max(ratios), max(ratios[0], ratios[1])):
            snug = min(options['max_uniform_scale'],max(options['min_uniform_scale'],1/limit))
            candidate = result(snug)
            if candidate[2] <= options['dimension_tolerance']+1e-12:
                return candidate
    scale = min(options['max_uniform_scale'],max(options['min_uniform_scale'],2/(min(ratios)+max(ratios))))
    return result(1. if fixed else scale)


def _category_index(catalog):
    # The catalog is immutable inside a batch snapshot.
    index = getattr(catalog, '_library_category_index', None)
    if index is None:
        index = {}
        for asset in catalog.assets.values():
            index.setdefault(asset.get('category'),[]).append(asset)
        index = {key:tuple(sorted(values,key=lambda a:a['asset_id'])) for key,values in index.items()}
        catalog._library_category_index = index
    return index


SUPPORT_COVERAGE = .6      # settle mode: share of a child's footprint that must rest on its support
MIN_OBJECT_DIMENSION_M, MAX_OBJECT_DIMENSION_M = .01, 30.   # schema.py object 'dimensions' bounds

# These movable retail articles can occur on a floor or a measured shelf. The
# catalog's preferred floor placement does not mean that their base requires
# the building floor. Furniture, wheeled stands and fixed appliances stay out.
PORTABLE_FLOOR_CATEGORIES = frozenset({
    'basket', 'bottle', 'bottled_drink_pack', 'bottled_soft_drink_pack',
    'bottled_water_pack', 'boxed_toy', 'bucket', 'cardboard_box',
    'cleaning_bottle', 'cooking_pot', 'detergent_bottle', 'electric_kettle',
    'electric_rice_cooker', 'kettle', 'laundry_basket', 'lunch_box',
    'medicine_box', 'nested_buckets', 'packaged_food_box', 'packaged_snack_box',
    'plastic_crate', 'polystyrene_box', 'retail_gift_box', 'rice_cooker',
    'shopping_basket', 'shopping_basket_stack', 'snack_box', 'stacked_stools',
    'stool', 'stool_stack', 'teapot', 'tissue_box', 'toolbox', 'toy_box',
    'wash_basin', 'wash_basin_stack', 'wire_basket', 'wooden_crate',
})


def _portable_floor_prop(asset, options):
    if not options.get('allow_portable_floor_props_on_support', False):
        return False
    anchor = asset.get('anchor') or {}
    point = anchor.get('point')
    return (asset.get('placement') == 'floor'
            and asset.get('category') in PORTABLE_FLOOR_CATEGORIES
            and asset.get('scale_source') == 'measured'
            and anchor.get('type') == 'bottom_center'
            and isinstance(point, list) and len(point) == 3
            and all(type(v) in (int, float) and math.isfinite(v) and abs(v) <= 1e-6
                    for v in point))


def _area(polygon):
    return sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(polygon, polygon[1:]+polygon[:1]))/2


def _clip(subject, clip):
    """Intersection of two convex polygons (Sutherland-Hodgman)."""
    if _area(clip) < 0:
        clip = clip[::-1]
    output = [list(p) for p in subject]
    for a, b in zip(clip, clip[1:]+clip[:1]):
        if not output:
            break
        points, output = output, []
        def side(p):
            return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
        previous = points[-1]
        for current in points:
            sc, sp = side(current), side(previous)
            if (sc >= 0) != (sp >= 0):
                t = sp/(sp-sc)
                output.append([previous[0]+t*(current[0]-previous[0]), previous[1]+t*(current[1]-previous[1])])
            if sc >= 0:
                output.append(current)
            previous = current
    return output


def _support_fit(local, polygon):
    """'full' if the footprint lies inside the polygon, 'partial' if its centre does
    and at least SUPPORT_COVERAGE of it is supported, else None."""
    if all(_inside(p, polygon) for p in local):
        return 'full', 1.
    centre = [sum(p[0] for p in local)/len(local), sum(p[1] for p in local)/len(local)]
    if not _inside(centre, polygon):
        return None, 0.
    footprint = abs(_area(local))
    covered = abs(_area(_clip(local, polygon))) if footprint > 0 else 0.
    coverage = covered/footprint if footprint > 0 else 0.
    return ('partial' if coverage >= SUPPORT_COVERAGE else None), coverage


def _penetration(left, right):
    """Overlap depth of two convex XY polygons along their best separating axis; 0 if apart."""
    best = float('inf')
    for polygon in (left, right):
        for a, b in zip(polygon, polygon[1:]+polygon[:1]):
            normal = (b[1]-a[1], a[0]-b[0])
            length = math.hypot(*normal)
            if length <= 1e-12:
                continue
            axis = (normal[0]/length, normal[1]/length)
            l = [p[0]*axis[0]+p[1]*axis[1] for p in left]
            r = [p[0]*axis[0]+p[1]*axis[1] for p in right]
            depth = min(max(l), max(r))-max(min(l), min(r))
            if depth <= 0:
                return 0.
            best = min(best, depth)
    return best


WALL_ANCHOR_M = .15        # a floor object this close to a wall is treated as standing against it
# Settle mode never omits large floor objects (checkout counters, coolers, island and
# end-cap shelves): footprint at least LARGE_FOOTPRINT_M2, or at least
# LARGE_TALL_HEIGHT_M tall with a footprint of LARGE_TALL_FOOTPRINT_M2. They claim
# their spot before smaller objects and may move LARGE_SHIFT_FACTOR times the normal
# budget to find one; a large object that still has no free spot blocks the scene.
LARGE_FOOTPRINT_M2 = .5
LARGE_TALL_HEIGHT_M, LARGE_TALL_FOOTPRINT_M2 = 1.2, .2
LARGE_SHIFT_FACTOR = 2.
FOOTPRINT_SLACK = .02      # settle mode: an asset this much wider/deeper than requested counts as overshooting


def _is_large(dims):
    footprint = dims[0]*dims[1]
    return footprint >= LARGE_FOOTPRINT_M2 or (dims[2] >= LARGE_TALL_HEIGHT_M and footprint >= LARGE_TALL_FOOTPRINT_M2)


def _in_room(corners, room):
    return all(-room['width']/2-1e-6 <= p[0] <= room['width']/2+1e-6 and -1e-6 <= p[1] <= room['depth']+1e-6
               for p in corners)


def normalize_floor_axes(layout, only=None):
    """Swap width and depth of floor objects the model sized in world axes and then turned by 90 or 270 degrees.

    Such an object sticks out of the room as given but lies wholly inside once width and depth are
    exchanged. The yaw is never changed and no other value moves. Returns (layout, notes), a note
    being {object_id, given_dimensions_m, used_dimensions_m} in layout order. The layout is the same
    object when nothing is swapped and a copy otherwise. only names the objects that may be swapped:
    the batch passes the ones a selection of the layout as given reported outside the room or
    without an asset, so a scene that passes as given (a smaller asset, a settle shift) is never
    touched. select_and_place itself never edits the layout it is given.
    """
    room, given = layout['room'], {}
    for entry in layout['objects']:
        if (entry['support_id'] != 'floor' or abs((entry['rotation_z_deg'] % 180) - 90) > 1e-6
                or (only is not None and entry['id'] not in only)):
            continue
        width, depth, height = entry['target_dimensions_m']
        turned = [depth, width, height]
        if (not _in_room(_corners(entry['xy']+[0], [width, depth, height], entry['rotation_z_deg']), room)
                and _in_room(_corners(entry['xy']+[0], turned, entry['rotation_z_deg']), room)):
            given[entry['id']] = [width, depth, height]
    if not given:
        return layout, []
    result, notes = copy.deepcopy(layout), []
    for entry in result['objects']:
        if entry['id'] in given:
            width, depth, height = given[entry['id']]
            entry['target_dimensions_m'] = [depth, width, height]
            notes.append({'object_id': entry['id'], 'given_dimensions_m': [width, depth, height],
                          'used_dimensions_m': [depth, width, height]})
    return result, notes


def _refusal(errors, unsupported):
    """Message of the first failing layer: missing assets, then support surfaces, then geometry."""
    if any(error['code'] == 'missing_compatible_asset' for error in errors):
        return 'Library has no compatible assets for some requested objects'
    if unsupported:
        return 'Object footprint does not fit a verified support surface: ' + unsupported[0]
    return 'Selected asset placement violates geometry constraints'


def _settle(requests, dims, supports, room, max_shift, step=.02, protected=frozenset(), structures=(),
            fixed_floor_z=None):
    """Find each object the nearest free spot within max_shift metres of the model's position.

    supports maps an object id to its measured support polygons in local metres
    and the height of the highest one. Protected (large) floor objects are placed
    first and may move up to LARGE_SHIFT_FACTOR * max_shift, then the rest.
    Fixed architectural infill is placed before either group and never moved.
    Within each group, objects standing against a wall
    (shelves, coolers) go first, tallest first, then free-standing ones, larger
    footprints first; each keeps the model's position when free. Supported
    objects follow, parent before child, protected and larger ones first. A spot
    is free when it is
    inside the room (floor) or rests on a measured support polygon (fully, or
    with its centre on it and SUPPORT_COVERAGE of its footprint supported), and
    clear of every already placed object whose height range it shares, except
    its own ancestors. Statically observed walls and columns are also occupied.
    An object whose top would reach above the ceiling has no
    free spot. Moving a parent carries its descendants. Returns
    ({object_id: [dx, dy]}, {object_id: [x, y]}, [object ids with no free spot]).
    """
    fixed_floor_z = fixed_floor_z or {}
    origin = {k: list(r['xy']) for k, r in requests.items()}
    xy = {k: list(r['xy']) for k, r in requests.items()}
    children = {}
    for key, req in requests.items():
        children.setdefault(req['support_id'], []).append(key)
    radius = {k: math.hypot(dims[k][0], dims[k][1])/2 for k in requests}
    def offsets_within(limit, grid=step):
        n = int(limit/grid+1e-9)
        return sorted(((i*grid, j*grid) for i in range(-n, n+1) for j in range(-n, n+1)
                       if math.hypot(i*grid, j*grid) <= limit+1e-9),
                      key=lambda o: (round(math.hypot(*o), 9), o))
    offsets = offsets_within(max_shift)
    large_offsets = offsets_within(max_shift*LARGE_SHIFT_FACTOR) if protected else offsets
    fine_front_offsets = (offsets_within(max_shift, .01)
                          if any(z > 0 for z in fixed_floor_z.values()) and step > .01 else None)
    structural_bounds = [(_corners(s['center_m'],s['size_m'],s['rotation_z_deg']),
                          s['center_m'][2]-s['size_m'][2]/2, s['center_m'][2]+s['size_m'][2]/2)
                         for s in structures]

    def ancestors(key):
        found = []
        while requests[key]['support_id'] != 'floor':
            key = requests[key]['support_id']; found.append(key)
        return found

    def z_range(key):
        chain = ancestors(key)[::-1] + [key]
        bottom = fixed_floor_z.get(chain[0], 0.)
        for below, above in zip(chain, chain[1:]):
            bottom += supports.get(below, ([], dims[below][2]))[1] + requests[above].get('clearance_m', 0)
        return bottom, bottom+dims[key][2]

    def corners_at(key, point):
        return _corners(list(point)+[0], dims[key], requests[key]['rotation_z_deg'])

    def carry(key, dx, dy):
        for child in children.get(key, []):
            for store in (xy, origin):
                store[child] = [store[child][0]+dx, store[child][1]+dy]
            carry(child, dx, dy)

    def wall_distance(key):
        c = corners_at(key, origin[key])
        return min(min(p[0] for p in c)+room['width']/2, room['width']/2-max(p[0] for p in c),
                   room['depth']-max(p[1] for p in c))

    def in_room(corners):
        return all(-room['width']/2-1e-6 <= p[0] <= room['width']/2+1e-6 and -1e-6 <= p[1] <= room['depth']+1e-6
                   for p in corners)

    placed = []

    def clear(key, point, corners):
        low, high = z_range(key)
        if any(min(high,z1)-max(low,z0) > .02 and _overlap_xy(corners, footprint, tolerance=.02)
               for footprint, z0, z1 in structural_bounds):
            return False
        skip = set(ancestors(key))
        for other, other_corners, other_low, other_high in placed:
            if other in skip or min(high, other_high)-max(low, other_low) <= .002:
                continue
            if math.hypot(point[0]-xy[other][0], point[1]-xy[other][1]) >= radius[key]+radius[other]:
                continue
            if _penetration(corners, other_corners) > 1e-6:
                return False
        return True

    def on_support(key, corners, parent, wanted):
        px, py = xy[parent]; yaw = requests[parent]['rotation_z_deg']
        local = [_rotate([p[0]-px, p[1]-py], -yaw) for p in corners]
        for polygon in supports.get(parent, ([], 0.))[0]:
            kind, _ = _support_fit(local, polygon)
            if kind == 'full' or (kind == 'partial' and wanted == 'partial'):
                return True
        return False

    floor = children.get('floor', [])
    # Large objects claim their spot first; smaller ones move around them. Against a
    # wall, taller units are fixtures and keep the wall; elsewhere the larger footprint
    # wins, so a slightly taller small display cannot push a long counter aside.
    def floor_key(k):
        against_wall = wall_distance(k) <= WALL_ANCHOR_M
        return (k not in fixed_floor_z, k not in protected, not against_wall,
                -round(dims[k][2], 2) if against_wall else 0.,
                -dims[k][0]*dims[k][1], k)
    order = sorted(floor, key=floor_key)
    depth_of = {k: len(ancestors(k)) for k in requests}
    order += sorted((k for k in requests if requests[k]['support_id'] != 'floor'),
                    key=lambda k: (depth_of[k], requests[k]['support_id'], k not in protected,
                                   -dims[k][0]*dims[k][1], k))
    unplaced = []
    for key in order:
        support = requests[key]['support_id']
        if any(a in unplaced for a in ancestors(key)):
            unplaced.append(key); continue
        if z_range(key)[1] > room['height']+1e-6:
            # Would reach through the ceiling even on its support's highest surface.
            unplaced.append(key); continue
        chosen = None
        allowed_offsets = (((0., 0.),) if key in fixed_floor_z else
                           large_offsets if key in protected else offsets)
        if (fine_front_offsets and support == 'floor' and key not in protected
                and min(p[1] for p in corners_at(key, origin[key])) <= .25):
            # A rigid sill can leave only a few centimetres between it and the
            # first fixture. Search that strip more finely within the same budget.
            allowed_offsets = fine_front_offsets
        for wanted in (('any',) if support == 'floor' else ('full', 'partial')):
            for dx, dy in allowed_offsets:
                point = [round(origin[key][0]+dx, 6), round(origin[key][1]+dy, 6)]
                corners = corners_at(key, point)
                # A supported object may overhang its support, but never the room.
                if not in_room(corners):
                    continue
                if support != 'floor' and not on_support(key, corners, support, wanted):
                    continue
                if clear(key, point, corners):
                    chosen = point
                    break
            if chosen:
                break
        if chosen is None:
            unplaced.append(key)
            chosen = [round(origin[key][0], 6), round(origin[key][1], 6)]
        carry(key, chosen[0]-xy[key][0], chosen[1]-xy[key][1])
        xy[key] = chosen
        if key not in unplaced:
            placed.append((key, corners_at(key, chosen), *z_range(key)))
    moves = {}
    for key, req in requests.items():
        dx, dy = xy[key][0]-req['xy'][0], xy[key][1]-req['xy'][1]
        if math.hypot(dx, dy) > 1e-6 and key not in unplaced:
            moves[key] = [round(dx, 6), round(dy, 6)]
    return moves, xy, unplaced

def select_and_place(bundle, layout, catalog, options=None, *, observed_frames=(),
                     fixture_styles=None, floor_style=None, axis_swaps=()):
    """Return effective canonical bundle, v1 bindings, and an auditable report.

    All declared objects must bind. Failed candidates are quarantined at scene
    level by the batch coordinator; a generic box is never silently rendered.
    A blocked scene reports every failing layer at once: the objects without an
    asset, the footprints without a support surface and the geometry violations
    of the objects that could be placed. axis_swaps carries the notes of
    normalize_floor_axes, recorded next to the objects they describe.
    """
    validate(bundle)
    validate_layout(layout, scene_id=bundle['scene_id'])
    options = normalize_options(options)
    result = copy.deepcopy(bundle)
    entries = {e['id']:e for e in result['shared_scene']['base_scene']['objects']}
    requests = {e['id']:e for e in layout['objects']}
    if len(requests)!=len(layout['objects']) or set(entries)!=set(requests):
        raise ValueError('Library intent and canonical object IDs differ')
    report = {'schema_version':'library_selection_v1','scene_id':bundle['scene_id'],
              'input_bundle_sha256':digest(bundle),'layout_sha256':digest(layout),
              'catalog_sha256':getattr(catalog,'source_sha256',None) or digest(catalog.data),
              'status':'pending','objects':{},'errors':[],
              'appearance_match_verified':False,'visual_acceptance':False,
              'collision_method':'conservative oriented bounding boxes; parent/descendant pairs exempt'}
    selected, used = {},Counter()
    fixture_styles = fixture_styles or {}
    observed_frames = set(observed_frames) | set(fixture_styles)
    stocked_shelves = {row['object_id']: row for row in layout.get('retail_details', {}).get('fixtures', [])
                       if row['mode'] == 'shelf'}
    swapped = {note['object_id']:note for note in axis_swaps or ()}
    from retail_photo_details import (DOUBLE_SIDED_PEG_SHELF, ENTRANCE_CATEGORY_ALIASES, FRONT_GLAZING_ID,
                                      GLAZING_CATEGORIES, entrance_infill, parametric_fixture_dimensions)
    index = _category_index(catalog)
    # Readiness re-hashes the model and re-validates the intake receipt. Every
    # object of one category walks the same candidate list, so one scene would
    # repeat that work once per object. Memoize for this call only: files cannot
    # change mid-selection, and a later call still re-checks from scratch, which
    # is what makes a modified asset or receipt fail the next scene.
    readiness = {}
    def candidate_readiness(asset):
        key = asset['asset_id']
        if key not in readiness:
            readiness[key] = catalog.production_readiness(asset)
        return readiness[key]
    # Material hashing is the pricier half of the same repeated walk. Both
    # lookups are read-only, so one success per material is enough for this
    # selection; failures are re-raised every time rather than cached, so a
    # broken material still surfaces on every object that reaches it.
    verified_materials = set()
    def verify_material(material_id):
        if material_id not in verified_materials:
            catalog.verify_material_hashes(material_id)
            verified_materials.add(material_id)
    settling = options.get('settle_max_shift_m', 0.) > 0
    for identifier,req in requests.items():
        intended = 'floor' if req['support_id']=='floor' else 'table'
        # An entrance frontage the model named in its own words takes the glazing path of its library name.
        category = ENTRANCE_CATEGORY_ALIASES.get(req['category'],req['category'])
        photo_style = fixture_styles.get(identifier)
        parametric_dims = parametric_fixture_dimensions(layout, identifier, photo_style=photo_style)
        candidates, rejected = [],Counter()
        pool=index.get(req['category'],())
        donor_category = None
        if parametric_dims is not None and category in GLAZING_CATEGORIES:
            # The donor is only a verified import root. The physical frontage
            # builder replaces all donor geometry before any view is rendered.
            pool=[asset for category in ('glass_display_cabinet','cabinet') for asset in index.get(category,())]
        elif parametric_dims is not None and req['category'] == DOUBLE_SIDED_PEG_SHELF and not pool:
            donor_category = 'shelf'
            pool = index.get(donor_category, ())
        for asset in pool:
            if any(child['support_id']==identifier for child in requests.values()) and not asset.get('support_surfaces'):
                rejected['no_verified_support_surfaces']+=1;continue
            portable = intended != 'floor' and _portable_floor_prop(asset, options)
            if (asset.get('scope') != 'single_prop'
                    or (asset.get('placement') not in ({'floor'} if intended=='floor' else {'table','surface','support'})
                        and not portable)):
                rejected['placement_or_scope']+=1;continue
            ready,reasons = candidate_readiness(asset)
            if not ready:
                rejected.update(reasons);continue
            if asset.get('front_axis')!='-Y' or asset.get('up_axis')!='+Z':
                rejected['noncanonical_axes']+=1;continue
            if req['rotation_z_deg'] and asset.get('placement_rules',{}).get('can_rotate_z') is False:
                rejected['rotation_forbidden']+=1;continue
            scale,dims,error = _fit(asset,req['target_dimensions_m'],options,footprint=settling)
            if portable and (max(dims[:2]) > 1.0 or dims[2] > 1.25):
                rejected['portable_prop_size_limit'] += 1;continue
            if error > options['dimension_tolerance']+1e-12 and parametric_dims is None:
                rejected['dimension_mismatch']+=1;continue
            # The scene contract bounds every placed box to 0.01..30 m per axis. A
            # thin asset (mat, cable, phone case) scaled down can fall below that;
            # reject the candidate here instead of failing validation after selection.
            if not all(MIN_OBJECT_DIMENSION_M <= value <= MAX_OBJECT_DIMENSION_M for value in dims):
                rejected['scaled_size_out_of_bounds']+=1;continue
            for material_id in sorted(asset.get('material_variant_ids',[])):
                material = catalog.get_material_variant(material_id)
                if asset['geometry_variant_id'] not in material['compatible_geometry_ids']:
                    rejected['material_geometry_incompatible']+=1;continue
                verify_material(material_id)
                candidates.append((asset,material_id,scale,dims,error))
        obj_report = {'category':req['category'],'support_id':req['support_id'],
                      'candidates_examined':len(pool),
                      'rejection_counts':dict(rejected)}
        if category != req['category']:
            obj_report['category_mapping'] = {'from':req['category'],'to':category}
        if identifier in swapped and req['target_dimensions_m'] == swapped[identifier]['used_dimensions_m']:
            obj_report['axis_normalized'] = {key:value for key,value in swapped[identifier].items() if key != 'object_id'}
        report['objects'][identifier]=obj_report
        if not candidates:
            report['errors'].append({'code':'missing_compatible_asset','object_id':identifier,
                                     'category':req['category']});continue
        load=[]
        for child in requests.values():
            if child['support_id']==identifier:
                w,d=child['target_dimensions_m'][:2]
                turned=round(((child['rotation_z_deg']-req['rotation_z_deg'])%180)/90)%2==1
                load.append((d,w) if turned else (w,d))
        def capacity_short(asset,scale):
            # Settle mode: prefer furniture whose measured surfaces can hold what the model put
            # on it (e.g. a clear-top shelf variant over a fully stocked one). Each item must be
            # able to rest on one surface with SUPPORT_COVERAGE, and the items together must not
            # exceed the largest surface's area.
            if not settling or not load:
                return False
            units=asset['meters_per_unit']*scale
            boxes=[]
            for surface in asset.get('support_surfaces',[]):
                polygon=[[v*units for v in point] for point in surface['polygon_xy']]
                xs,ys=[p[0] for p in polygon],[p[1] for p in polygon]
                boxes.append((max(xs)-min(xs),max(ys)-min(ys),abs(_area(polygon))))
            if not boxes:
                return True
            def fits(item):
                return any(min(1.,sx/item[0])*min(1.,sy/item[1])>=SUPPORT_COVERAGE for sx,sy,_ in boxes)
            return not all(fits(item) for item in load) or max(b[2] for b in boxes)<sum(w*d for w,d in load)
        def footprint_overshoot(dims):
            # Settle mode: a model slot in a row of coolers or counters is exactly as wide as
            # the gap between neighbours. Prefer an asset that does not overshoot it.
            if not settling:
                return False
            target=req['target_dimensions_m']
            return dims[0]>target[0]*(1+FOOTPRINT_SLACK) or dims[1]>target[1]*(1+FOOTPRINT_SLACK)
        needs_stock = identifier in stocked_shelves
        def verified_shelf(c):
            tiers = c[0].get('shelf_tiers_m', ())
            return len(tiers) >= 2
        tier_evidence_available = any(verified_shelf(c) for c in candidates)
        def rank(c):
            asset,material,scale,dims,error=c
            pair=asset['geometry_variant_id'],material
            tie=digest([options['seed'],bundle['scene_id'],identifier,*pair])
            return (capacity_short(asset,scale),footprint_overshoot(dims),
                    needs_stock and not verified_shelf(c),
                    bool(used[pair]) if options['diversity'] else False,round(error,12),tie)
        force_observed_frame = identifier in observed_frames and parametric_dims is not None
        direct = []
        if (parametric_dims is not None and options.get('prefer_catalog_fixture_geometry')
                and category not in GLAZING_CATEGORIES and donor_category is None
                and not force_observed_frame):
            direct = [c for c in candidates if c[4] <= options['dimension_tolerance']+1e-12]
            if needs_stock and tier_evidence_available:
                # A good bounding box alone says nothing about usable decks.
                # Where a safe photo-driven builder is available, reserve a
                # native frame for geometry with measured stocking tiers.
                direct = [c for c in direct if verified_shelf(c) and not footprint_overshoot(c[3])]
        candidate=min(direct or candidates,key=rank)
        asset,material_id,scale,dims,error=candidate
        seed_dimensions=list(dims)
        if direct:
            obj_report.update(dimension_policy='catalog_fixture_preserved',
                              geometry_source='external_catalog_glb')
        elif parametric_dims is not None:
            dims=parametric_dims
            candidate=(asset,material_id,scale,dims,error)
            obj_report.update(dimension_policy='parametric_photo_detail',
                geometry_source='shared_parametric_builder',catalog_seed_dimensions_m=seed_dimensions,
                catalog_seed_category=asset['category'],
                requested_dimensions_m=parametric_dims)
            if donor_category is not None:
                obj_report['native_asset_gap'] = req['category']
            if needs_stock and tier_evidence_available and not force_observed_frame:
                obj_report['geometry_selection_reason'] = 'compatible_native_shelf_tiers_unverified'
            if force_observed_frame:
                obj_report['geometry_selection_reason'] = 'photo_observed_frame'
                if photo_style:
                    obj_report['photo_style'] = photo_style
        used[(asset['geometry_variant_id'],material_id)]+=1
        selected[identifier]=candidate
        obj_report.update(asset_id=asset['asset_id'],material_variant_id=material_id,
                          uniform_scale=scale,dimensions_m=dims,relative_size_error=error,
                          scale_source=asset.get('scale_source'),status='selected')
        if needs_stock and obj_report.get('geometry_source') != 'shared_parametric_builder':
            obj_report['verified_shelf_tiers_m'] = [round(z*scale*asset['meters_per_unit'], 6)
                                                  for z in asset.get('shelf_tiers_m', ())]
        if obj_report.get('dimension_policy') == 'parametric_photo_detail':
            obj_report['requested_dimensions_m']=req['target_dimensions_m']
        if intended != 'floor' and asset.get('placement') == 'floor':
            obj_report['placement_policy'] = 'portable_floor_prop_on_measured_support'
    # An object without an asset no longer ends the check here: everything that can be placed is
    # placed, measured and tested, so one report lists missing assets, unsupported footprints and
    # geometry violations together.
    fixed_floor_z = {}
    glazing = requests.get(FRONT_GLAZING_ID)
    if (glazing and glazing['category'] == 'storefront_glazing'
            and glazing['support_id'] == 'floor' and glazing['rotation_z_deg'] == 0
            and FRONT_GLAZING_ID in selected
            and report['objects'][FRONT_GLAZING_ID].get('geometry_source') == 'shared_parametric_builder'):
        slot = entrance_infill(layout)
        if (slot and glazing['xy'] == slot['position_m'][:2]
                and selected[FRONT_GLAZING_ID][3] == slot['dimensions_m']):
            fixed_floor_z[FRONT_GLAZING_ID] = slot['position_m'][2]
            report['objects'][FRONT_GLAZING_ID]['fixed_frame_infill'] = slot
    shift = options.get('settle_max_shift_m', 0.)
    fraction = options.get('settle_max_omitted_fraction', 0.)
    total, backed, dropped = len(requests), set(), []
    def placeable(key):
        # Only an object that and whose every ancestor has an asset can be placed.
        if key not in selected:return False
        if key not in backed:
            support = requests[key]['support_id']
            if support != 'floor' and not placeable(support):return False
            backed.add(key)
        return True
    if settling and fraction > 0:
        # A small floor object without any compatible asset may be left out together with what
        # stands on it, as long as both stay within the omitted share of the scene.
        family = {key for key, req in requests.items() if key not in selected and req['support_id'] == 'floor'
                  and key not in fixed_floor_z and key not in stocked_shelves
                  and not _is_large(req['target_dimensions_m'])}
        grew = True
        while grew:
            grew = False
            for key, req in requests.items():
                if key not in family and req['support_id'] in family:
                    family.add(key);grew = True
        if family and not family.intersection(stocked_shelves) and len(family) <= fraction*total+1e-9:
            def origin(key):
                while requests[key]['support_id'] in family:key = requests[key]['support_id']
                return key
            dropped = sorted(family)
            roots = {key: origin(key) for key in dropped}
            # Left out is not missing: their entries go, and so does the error that would have named them.
            report['errors'] = [error for error in report['errors'] if error.get('object_id') not in family]
            base = result['shared_scene']['base_scene']
            base['objects'] = [entry for entry in base['objects'] if entry['id'] not in family]
            for key in dropped:
                requests.pop(key);entries.pop(key);selected.pop(key,None)
                report['objects'][key].update(status='omitted', omission_reason=
                    'no compatible asset for a small floor object; left out under settle_max_omitted_fraction'
                    if key == roots[key] else
                    'stands on '+roots[key]+', which was left out because it has no compatible asset')
    active = [key for key in requests if placeable(key)]
    if settling:
        # Model layouts are estimates; selected assets can be a few cm larger
        # than the estimate. Settle with the actual selected dimensions, move
        # nothing further than the configured budget, and record every move.
        dims = {key: selected[key][3] for key in active}
        # Large by the model's requested size or by the selected asset's size: an asset
        # chosen a few cm smaller than requested must not turn a counter into a
        # omittable small object.
        protected = frozenset(fixed_floor_z) | frozenset(key for key in active if requests[key]['support_id'] == 'floor'
                              and (_is_large(dims[key]) or _is_large(requests[key]['target_dimensions_m'])))
        supports = {}
        for key in active:
            asset, _, scale, _, _ = selected[key]
            units = asset['meters_per_unit']*scale
            surfaces = asset.get('support_surfaces', [])
            supports[key] = ([[[v*units for v in point] for point in surface['polygon_xy']] for surface in surfaces],
                             max([surface['z']*units for surface in surfaces] or [dims[key][2]]))
        moves, settled, unplaced = _settle({key: requests[key] for key in active}, dims, supports,
            result['shared_scene']['base_scene']['room'], shift, protected=protected,
            structures=layout.get('retail_details', {}).get('structures', []), fixed_floor_z=fixed_floor_z)
        for key in active:
            requests[key] = {**requests[key], 'xy': [round(settled[key][0], 6), round(settled[key][1], 6)]}
        omitted = []
        large_unplaced = sorted(key for key in unplaced if key in protected)
        # Only large objects may move past the normal budget; their descendants ride along.
        far = sorted(key for key, value in moves.items() if key in protected and math.hypot(*value) > shift+1e-6)
        for key in large_unplaced:
            # Never silently dropped: the normal checks below report its overlap or
            # bounds problem and block the scene.
            report['objects'][key]['omission_refused'] = 'large_object'
        stocked_unplaced = set(unplaced).intersection(stocked_shelves)
        for key in stocked_unplaced:
            report['objects'][key]['omission_refused'] = 'photo_evidenced_stocked_shelf'
        if (unplaced and not large_unplaced and not stocked_unplaced
                and len(unplaced)+len(dropped) <= fraction*total+1e-9):
            # Every descendant of an unplaced object is itself unplaced, so the
            # remaining support graph stays closed.
            omitted = sorted(unplaced)
            base = result['shared_scene']['base_scene']
            base['objects'] = [entry for entry in base['objects'] if entry['id'] not in unplaced]
            for key in omitted:
                requests.pop(key); entries.pop(key); selected.pop(key)
                report['objects'][key].update(status='omitted',
                    omission_reason='no position free of overlaps on a measured support within the settle budget')
            moves = {key: value for key, value in moves.items() if key not in unplaced}
            active = [key for key in active if key not in unplaced]
        report['settling'] = {'max_shift_m': shift, 'moved_objects': len(moves), 'moves_m': moves,
                              'unresolved_objects': unplaced, 'omitted_objects': sorted(omitted + dropped),
                              'large_objects': sorted(protected), 'large_objects_unplaced': large_unplaced,
                              'large_object_max_shift_m': shift*LARGE_SHIFT_FACTOR,
                              'large_objects_moved_beyond_budget': [key for key in far if key in moves],
                              'max_omitted_fraction': fraction,
                              'support_coverage_min': SUPPORT_COVERAGE,
                              'method': 'nearest free spot per object within the budget; large floor objects first and '
                                        'never omitted; children rest on measured support surfaces; categories, sizes '
                                        'and yaw unchanged'}
    resolved,visiting,failed={},set(),set()
    unsupported=[]
    def resolve(identifier):
        if identifier in resolved:return resolved[identifier]
        if identifier in failed:return None
        if identifier in visiting:raise ValueError('Library support graph has a cycle')
        if identifier not in requests:raise ValueError('Unknown support instance '+identifier)
        visiting.add(identifier)
        req=requests[identifier]
        asset,material_id,scale,dims,error=selected[identifier]
        z=fixed_floor_z.get(identifier, 0.)
        if req['support_id']!='floor':
            parent_id=req['support_id']
            parent=resolve(parent_id)
            if parent is None:
                # Nothing can stand on an object that could not be placed.
                failed.add(identifier);visiting.remove(identifier)
                return None
            parent_asset,_,parent_scale,_,_=selected[parent_id]
            parent_req=requests[parent_id]
            child_corners=_corners(req['xy']+[0],dims,req['rotation_z_deg'])
            local=[_rotate([p[0]-parent[0],p[1]-parent[1]],-parent_req['rotation_z_deg']) for p in child_corners]
            surfaces,partial=[],[]
            units=parent_asset['meters_per_unit']*parent_scale
            for surface in parent_asset.get('support_surfaces',[]):
                polygon=[[v*units for v in p] for p in surface['polygon_xy']]
                if all(_inside(p,polygon) for p in local):
                    surfaces.append(surface)
                elif settling:
                    kind,coverage=_support_fit(local,polygon)
                    if kind=='partial':partial.append((coverage,surface))
            if not surfaces and partial:
                # Settle mode only: centre of mass on the surface and most of the
                # footprint supported (a box a little wider than the one below it).
                coverage,surface=max(partial,key=lambda item:(item[0],item[1]['z']))
                surfaces=[surface]
                report['objects'][identifier]['support_coverage']=round(coverage,4)
            if not surfaces:
                # Recorded and left unplaced; the rest of the scene is still placed and checked.
                report['errors'].append({'code':'no_verified_support_surface','object_id':identifier,
                                         'support_id':parent_id})
                unsupported.append(identifier);failed.add(identifier);visiting.remove(identifier)
                return None
            surface=max(surfaces,key=lambda s:s['z'])
            z=parent[2]+surface['z']*units
            report['objects'][identifier]['surface_id']=surface['id']
        elif req['clearance_m'] > 1e-6:
            raise ValueError('Floor placements must have zero clearance: '+identifier)
        position=req['xy']+[z+req['clearance_m']]
        entry=entries[identifier]
        entry.update(position=position,dimensions=dims,rotation_z_deg=req['rotation_z_deg'])
        resolved[identifier]=position
        report['objects'][identifier]['position_m']=position
        visiting.remove(identifier)
        return position
    try:
        for identifier in active:resolve(identifier)
    except (ValueError,KeyError,TypeError) as exc:
        report['status']='blocked'
        if not report['errors']:report['errors'].append({'code':'invalid_support_graph','message':str(exc)})
        raise LibrarySelectionError(str(exc),report) from None
    room=result['shared_scene']['base_scene']['room']
    footprints={}
    placed=[identifier for identifier in entries if identifier in resolved]
    for identifier in placed:
        entry=entries[identifier]
        corners=_corners(entry['position'],entry['dimensions'],entry['rotation_z_deg'])
        footprints[identifier]=corners
        if (any(p[0]<-room['width']/2-1e-6 or p[0]>room['width']/2+1e-6
                or p[1]<-1e-6 or p[1]>room['depth']+1e-6 for p in corners)
                or entry['position'][2]<-1e-6 or entry['position'][2]+entry['dimensions'][2]>room['height']+1e-6):
            report['errors'].append({'code':'asset_outside_room','object_id':identifier})
    def ancestors(identifier):
        values=set()
        while requests[identifier]['support_id']!='floor':
            identifier=requests[identifier]['support_id'];values.add(identifier)
        return values
    keys=sorted(resolved)
    for i,left in enumerate(keys):
        for right in keys[i+1:]:
            if left in ancestors(right) or right in ancestors(left):continue
            l,r=entries[left],entries[right]
            overlap=min(l['position'][2]+l['dimensions'][2],r['position'][2]+r['dimensions'][2])-max(l['position'][2],r['position'][2])
            if overlap>.002 and _overlap_xy(footprints[left],footprints[right]):
                report['errors'].append({'code':'asset_bounds_overlap','object_ids':[left,right]})
    for structure in layout.get('retail_details', {}).get('structures', []):
        center=structure['center_m'];size=structure['size_m']
        corners=_corners(center,size,structure['rotation_z_deg'])
        bottom,top=center[2]-size[2]/2,center[2]+size[2]/2
        for identifier in placed:
            entry=entries[identifier]
            overlap=min(top,entry['position'][2]+entry['dimensions'][2])-max(bottom,entry['position'][2])
            if overlap>.02 and _overlap_xy(corners,footprints[identifier],tolerance=.02):
                report['errors'].append({'code':'asset_structure_overlap','object_id':identifier,
                                         'structure_id':structure['id']})
    if report['errors']:
        report['status']='blocked'
        raise LibrarySelectionError(_refusal(report['errors'],unsupported),report)
    bindings={'schema_version':1,'instances':[]}
    for identifier,(asset,material_id,scale,_,_) in selected.items():
        bindings['instances'].append({'object_id':identifier,'asset_id':asset['asset_id'],
             'material_variant_id':material_id,'uniform_scale':scale,
             'rotation_xyz_deg':[0,0,requests[identifier]['rotation_z_deg']]})
    from camera_alignment import align
    result,camera_report=align(result,layout)
    if camera_report:report['camera_alignment']=camera_report
    validate(result)
    report.update(status='passed',bound_objects=len(selected),fallback_objects=0,
                  omitted_objects=len(report.get('settling',{}).get('omitted_objects',[])),
                  effective_bundle_sha256=digest(result),options=options)
    if floor_style:
        report['photo_floor_style'] = floor_style
    return result,bindings,report


def preserved_fixtures(report, bundle, layout, bindings):
    """Check that the selection decision belongs to these renderer inputs."""
    if (report.get('status') != 'passed' or report.get('scene_id') != bundle['scene_id'] or
            report.get('layout_sha256') != digest(layout) or
            report.get('effective_bundle_sha256') != digest(bundle)):
        raise ValueError('Retail fixture selection does not match the scene bundle or layout')
    bound = {b['object_id']: b['asset_id'] for b in bindings['instances']}
    eligible = {s['object_id'] for s in layout.get('retail_details', {}).get('fixtures', [])
                if s['mode'] in ('shelf', 'fridge')}
    result = set()
    for identifier, item in report['objects'].items():
        if item.get('dimension_policy') != 'catalog_fixture_preserved' or item.get('status') != 'selected':
            continue
        if (identifier not in eligible or identifier not in bound or bound[identifier] != item['asset_id']
                or not report.get('options', {}).get('prefer_catalog_fixture_geometry')):
            raise ValueError('Cannot preserve unverified catalog fixture: '+identifier)
        result.add(identifier)
    return result

