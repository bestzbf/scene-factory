"""Bounded photo-inferred architectural and fixture detail for all retail jobs.

The model supplies data, never code or a per-store human profile. The shared
builder turns the same semantic fields into editable geometry for every view.
"""
import copy
import math

from schema import obj, vector
from spec_v2 import _walk, material, part

ID = {'type': 'string', 'minLength': 1, 'maxLength': 70, 'pattern': r'^[A-Za-z0-9][A-Za-z0-9_-]*$'}
COLOR = vector(3, 0, 1)
KINDS = ['mixed', 'snack', 'beverage', 'can', 'cup', 'household', 'gift', 'tobacco', 'box']
GLAZING_CATEGORIES = {'storefront_glazing', 'glazed_entrance', 'glass_entrance',
                      'glazed_entrance_door', 'glass_entrance_door', 'glazed_double_door',
                      'glazed_storefront_entrance'}
# Names the model gives an entrance frontage although the catalog lists no glazing category. Each is
# handled as its library name: selection borrows a cabinet as import root and the builder replaces it.
ENTRANCE_CATEGORY_ALIASES = {'glass_entrance_door_assembly': 'storefront_glazing',
                             'glazed_double_door': 'storefront_glazing',
                             'glazed_storefront_entrance': 'storefront_glazing'}


def is_glazing(category):
    return ENTRANCE_CATEGORY_ALIASES.get(category, category) in GLAZING_CATEGORIES


DOUBLE_SIDED_PEG_SHELF = 'double_sided_peg_shelf'
OPEN_SHELF_CATEGORIES = {'shelf', 'display_rack', 'wire_display_rack', 'countertop_display_rack',
                         'cup_display_rack', DOUBLE_SIDED_PEG_SHELF}
SHELF_REPLACEMENT_CATEGORIES = OPEN_SHELF_CATEGORIES | {'tobacco_display'}
FRIDGE_FIXTURE_CATEGORIES = {
    'glass_door_refrigerator', 'glass_display_refrigerator',
    'open_display_refrigerator', 'refrigerator',
}
FIXTURE_STYLES = {
    'wire_blue_plinth': 'shelf', 'wire_green_baskets': 'shelf', 'wire_can_rack': 'shelf',
    'lit_cooler': 'fridge', 'glass_lid_chest': 'chest', 'warm_bakery_trays': 'bakery',
}
SCHEMA = obj({
    'structures': {'type': 'array', 'maxItems': 40, 'items': obj({
        'id': ID, 'role': {'type': 'string', 'enum': ['wall_segment', 'column', 'beam', 'door_frame']},
        'center_m': vector(3), 'size_m': vector(3, .02, 30),
        'rotation_z_deg': {'type': 'number', 'minimum': -360, 'maximum': 360},
        'color': COLOR})},
    'fixtures': {'type': 'array', 'maxItems': 160, 'items': obj({
        'object_id': ID, 'mode': {'type': 'string', 'enum': ['preserve', 'shelf', 'fridge']},
        'kind': {'type': 'string', 'enum': KINDS},
        'levels': {'type': 'integer', 'minimum': 1, 'maximum': 10},
        'frame_color': COLOR, 'rail_color': COLOR,
        'back_panel': {'type': 'boolean'}, 'endcaps': {'type': 'boolean'},
        'stock_cell_m': {'type': 'number', 'minimum': .07, 'maximum': .3},
        'top_height_m': {'type': 'number', 'minimum': 0, 'maximum': .4}})},
    'floor_tiles': {'type': 'array', 'maxItems': 1, 'items': obj({
        'size_m': {'type': 'number', 'minimum': .1, 'maximum': 2},
        'color': COLOR, 'grout_color': COLOR,
        'roughness': {'type': 'number', 'minimum': .05, 'maximum': 1}})},
})
APPEARANCE_SCHEMA = obj({
    'visible_strip_lights': {'type': 'array', 'maxItems': 24, 'items': ID},
    'metal_floor': {'type': 'array', 'maxItems': 1, 'items': obj({
        'finish': {'type': 'string', 'enum': ['brushed', 'tread_plate']},
        'base_color': COLOR,
        'roughness': {'type': 'number', 'minimum': .18, 'maximum': .65},
    })},
    'glass_lid_freezers': {'type': 'array', 'maxItems': 64, 'items': ID},
})
SCHEMA_WITH_APPEARANCE = obj({**SCHEMA['properties'], 'appearance': APPEARANCE_SCHEMA})

STOCK_SCHEMA = {'type': 'array', 'maxItems': 160, 'items': obj({
    'object_id': ID,
    'tiers': {'type': 'array', 'minItems': 1, 'maxItems': 10, 'items': obj({
        'tier': {'type': 'integer', 'minimum': 0, 'maximum': 9},
        'view_id': ID,
        'facings': {'type': 'integer', 'minimum': -1, 'maximum': 192},
        'coverage_pct': {'type': 'integer', 'minimum': -1, 'maximum': 100},
        'depth_rows': {'type': 'integer', 'minimum': -1, 'maximum': 8},
    })},
})}


def detail_schema(*, appearance=False, stock=False):
    base = SCHEMA_WITH_APPEARANCE if appearance else SCHEMA
    return obj({**base['properties'], 'stock_observations': STOCK_SCHEMA}) if stock else base


def stored_detail_schema(detail):
    return detail_schema(appearance='appearance' in detail, stock='stock_observations' in detail)


def stock_tiers_by_fixture(layout):
    return {row['object_id']: {tier['tier']: tier for tier in row['tiers']}
            for row in (layout or {}).get('retail_details', {}).get('stock_observations', ())}


def normalize_stock_observations(detail, view_ids):
    """Drop advisory readings that cannot be attached to a visible physical deck."""
    fixtures = {spec['object_id']: spec for spec in detail['fixtures']}
    changes = []
    combined = {}
    for shelf in detail.get('stock_observations', ()):
        key = shelf['object_id']
        spec = fixtures.get(key)
        joined = combined.setdefault(key, {})
        for tier in shelf['tiers']:
            index = tier['tier']
            if (not spec or spec['mode'] not in ('shelf', 'fridge')
                    or index >= spec['levels'] or tier['view_id'] not in view_ids or index in joined):
                changes.append({'object_id': key, 'tier': index,
                                'reason': 'stock reading does not name a distinct deck and supplied view'})
                continue
            facings, covered, rows = (tier[name] for name in ('facings', 'coverage_pct', 'depth_rows'))
            positive, empty = max(facings, covered, rows) > 0, 0 in (facings, covered, rows)
            if positive and empty:
                changes.append({'object_id': key, 'tier': index,
                                'reason': 'stock reading disagrees about whether the deck is empty'})
            elif positive or empty:
                joined[index] = tier
    detail['stock_observations'] = [
        {'object_id': key, 'tiers': list(tiers.values())} for key, tiers in combined.items() if tiers]
    return changes


STOCK_CONTRACT = '''
STOCK BY PHYSICAL DECK FROM ORIGINAL PHOTOS: Supply stock_observations only for mode=shelf and
mode=fridge fixtures with visible, physical load-bearing decks. Rows of hooked products are not decks.
Reuse fixture object_id. Number decks from 0 at
the bottom to levels-1 at the top, including the exposed top of an open fixture. For each observed
deck, name the clearest original view_id. Estimate facings as the number of separate packages
across the front of ONE long face over its entire width, treating a multi-pack as one facing.
Estimate coverage_pct as the percent of that face's width occupied by packages, excluding empty
segments. Dense small goods often have dozens of facings and over 85 percent coverage. Do not
count all depth rows as facings. Report depth_rows only if a top or oblique view shows the
number of rows from aisle edge toward the back. Use -1 for a quantity you cannot judge; skip a
tier hidden by another fixture, glare, or heavy crop. Use zero for a clearly empty deck only.
When only gross fill is visible, provide coverage_pct and use -1 for the count. Approximate
these values from the original images, independently for each tier; avoid restating a nominal
count or copying the same fraction across levels. For an open shelf with merchandise on its
highest deck, give a positive top_height_m in the associated fixture. Use stock_observations=[]
when there is no reliable estimate.
'''

CONTRACT = f'''
PHOTO-INFERRED RETAIL DETAIL: Supply retail_details as part of this same shared reconstruction.
structures are actual editable rectangular wall segments, columns, overhead beams and door-frame members. center_m is the WORLD geometric centre; size_m is before yaw. Model side-zone openings and cross-aisle lintels as separated physical segments, leaving the aperture empty. A retained shell wall remains opaque: if a real entrance is on that boundary, omit that shell surface and reconstruct its surrounding segments. Never cover an opening with a full wall. Do not duplicate a structural member in both objects and structures. Keep all geometry inside the room, with at most 0.10 m shell thickness beyond the boundary. Do not use image planes or full-photo overlays.
fixtures contains observed merchandising detail keyed to existing object_id, independent of camera.
Allowed categories for mode=shelf: {', '.join(sorted(SHELF_REPLACEMENT_CATEGORIES))}.
Allowed categories for mode=fridge: {', '.join(sorted(FRIDGE_FIXTURE_CATEGORIES))}.
Use mode=shelf only for an allowed category with physical load-bearing decks in the original photos. Keep ordinary pegboards and hanging-only fixtures (such as merchandise_pegboard_display) in their catalog category with mode=preserve or omit their fixture detail. Rows of hanging packets or hooks must never be encoded as shelf tiers. When a repair changes the object category, update its fixture mode and stock observations accordingly. Do not relabel a fixture to make it eligible for replacement.
Use mode=fridge for the supported glass-front beverage refrigerators, and mode=preserve for actually empty or unrelated fixtures. Estimate real tier count (levels 1 through 10; set 1 as the placeholder in preserve mode), rail/frame colours, typical physical package pitch in metres (stock_cell_m 0.07 through 0.30), back panel and endcap presence. Distinguish short cans from tall bottles, soft snack packets, cups, household packages and cartons. Choose mixed only for genuinely mixed displays. top_height_m is the height of stock on the highest deck, included WITHIN the object's target_dimensions_m total height. Use zero for a bare top. For each shelf use a local X length and local Y depth before yaw; rotating by 90 degrees changes aisle direction. The local builder packs those products in small groups with gaps, instead of placing a sample in every cell. The packaging atlas does not recover exact brands. Explicit objects supported by a fixture retain their measured catalog support, so that fixture will preserve its frame and only refine stock.
Use category=double_sided_peg_shelf, mode=shelf and back_panel=true only for a free-standing gondola with physical decks and peg merchandise facing both aisles. The shared builder provides two faces and simple hanging stock, using a library shelf as an import root.
floor_tiles contains one metric tile pattern only when the photos show tile joints, or [] otherwise. All sizes and colours must be inferred from these photographs. For camera poses, use each visible fixture's TOP surface and vertical front edge as separate constraints; ceiling coverage, foreground occlusion and aisle vanishing direction must agree with the original in every view. A high surveillance camera looking steeply down must not turn into a horizontal room overview.
APPEARANCE EVIDENCE: Fill all three lists inside appearance from the original photos. Use [] when that feature is not visible. In a render review, the original photos still decide what is present.
- visible_strip_lights contains IDs from lights of real narrow fluorescent or LED fixtures visible near the ceiling, including fixtures identifiable from their hardware and reflections. Define each as a downward RECTANGLE AREA light at the physical source, size along its long edge and size_y along its short edge. Use one light per fixture. Exclude soft fill and daylight proxies. The renderer uses the same dimensions to provide a visible diffuser without adding illumination twice.
- metal_floor contains one finish only where the primary walking surface itself is reflective metal. Use tread_plate for raised diagonal or alternating grip patterns and brushed for continuous satin sheet metal. Give the metal's neutral base color and roughness, not the color of a bright reflection. Keep floor_tiles empty for these surfaces. Glossy ceramic, painted concrete and vinyl are not metal.
- glass_lid_freezers contains IDs from objects with category chest_freezer whose horizontal or sloped glass cover is visible through seams, tracks, handles or reflections. Transparent lids can reveal stock; that is not evidence the cabinet is open. Keep the fixture mode preserve. The renderer retains the imported cabinet, adding a thin inset transparent cover only when its top is open. Do not list open bins, opaque lids, or upright refrigerators.
'''


def validate_details(raw):
    detail = raw.get('retail_details')
    if detail is None:
        return
    _walk(detail, stored_detail_schema(detail), 'retail_details')
    entries = {o['id']: o for o in raw['objects']}
    seen = set()
    for spec in detail['fixtures']:
        identifier = spec['object_id']
        if identifier not in entries or identifier in seen:
            raise ValueError('Unknown or duplicate photo fixture: '+identifier)
        category = entries[identifier]['category']
        if spec['mode'] == 'shelf' and category not in SHELF_REPLACEMENT_CATEGORIES:
            raise ValueError('Photo shelf replacement requires a shelf category: '+identifier)
        if spec['mode'] == 'fridge' and category not in FRIDGE_FIXTURE_CATEGORIES:
            raise ValueError('Photo fridge replacement requires a refrigerator category: '+identifier)
        seen.add(identifier)
    if 'stock_observations' in detail:
        by_id = {spec['object_id']: spec for spec in detail['fixtures']}
        view_ids = {view['id'] for view in raw['views']}
        observed = set()
        for reading in detail['stock_observations']:
            key = reading['object_id']
            spec = by_id.get(key)
            if key in observed or not spec or spec['mode'] not in ('shelf', 'fridge'):
                raise ValueError('Unknown or duplicate observed stock fixture: '+key)
            observed.add(key)
            indices = set()
            for tier in reading['tiers']:
                index = tier['tier']
                if index in indices or index >= spec['levels'] or tier['view_id'] not in view_ids:
                    raise ValueError('Stock observation does not match a physical deck and view: '+key)
                indices.add(index)
    seen = set(entries)
    room = raw['room']
    for spec in detail['structures']:
        identifier = spec['id']
        if identifier in seen:
            raise ValueError('Duplicate photo structure: '+identifier)
        seen.add(identifier)
        x,y,z = spec['center_m'];w,d,h=spec['size_m']
        yaw=math.radians(spec['rotation_z_deg'])
        ex=(abs(w*math.cos(yaw))+abs(d*math.sin(yaw)))/2
        ey=(abs(w*math.sin(yaw))+abs(d*math.cos(yaw)))/2
        if (x-ex < -room['width']/2-.101 or x+ex > room['width']/2+.101
                or y-ey < -.101 or y+ey > room['depth']+.101
                or z-h/2 < -.101 or z+h/2 > room['height']+.101):
            raise ValueError('Photo structure exceeds the shared room: '+identifier)
    if detail['floor_tiles'] and 'floor' in raw['architecture']['omit_surfaces']:
        raise ValueError('Photo tile material requires a floor')


def expand_structures(raw, shared):
    """Use existing bounded canonical parts; no executable model output."""
    for spec in raw.get('retail_details', {}).get('structures', []):
        identifier='photo_structure_'+spec['id']
        mat_id='photo_material_'+spec['id']
        shared['materials'].append(material(mat_id, list(spec['color']), roughness=.72))
        shared['custom_objects'].append({
            'id': identifier, 'position': list(spec['center_m']),
            'rotation_degrees': [0,0,spec['rotation_z_deg']], 'material_id': mat_id,
            'confidence': .65, 'observed': True, 'support_id': '',
            'parts': [part('box', size=list(spec['size_m']))]})


def inferred_settings(layout, settings, *, floor_style=None):
    result = copy.deepcopy(settings)
    detail=(layout or {}).get('retail_details', {})
    if detail.get('appearance', {}).get('metal_floor') and floor_style is None:
        result.pop('floor_tiles', None)
    elif detail.get('floor_tiles'):
        result['floor_tiles']=copy.deepcopy(detail['floor_tiles'][0])
        # Photo-inferred shop tiles need a little physical grain at close range.
        result['floor_tiles'].setdefault('terrazzo', True)
        if floor_style == 'dark_gray_terrazzo':
            floor = result['floor_tiles']
            gray = min(.17, .55 * sum(floor['color']) / 3.)
            floor.update(color=[gray*.95, gray, gray*1.015],
                         grout_color=[.50*gray,.53*gray,.54*gray],
                         roughness=min(.21, floor['roughness']))
    for spec in detail.get('fixtures', []):
        result.setdefault('fixtures', {}).setdefault(spec['object_id'], {}).update(kind=spec['kind'])
    return result


def fixture_build_frame(entry, spec, room):
    """Express long-Y fixture footprints in the shared builder's long-X frame.

    The world footprint and allocated height are unchanged. A single-sided
    transposed fixture faces toward the room interior. This resolves a common
    model encoding of wall runs without shrinking a long run to a catalog seed.
    """
    dimensions=list(entry['dimensions'] if 'dimensions' in entry else entry['target_dimensions_m'])
    width,depth,height=dimensions
    yaw=entry['rotation_z_deg']
    min_length=.5 if spec['mode']=='shelf' else .6 if spec['mode']=='glazing' else .4
    max_depth=.5 if spec['mode']=='glazing' else 1.4
    transpose=(depth>max_depth or width<min_length) and width<=max_depth and depth>=min_length
    if transpose:
        dimensions=[depth,width,height]
        turn=90
        if spec['mode']=='fridge' or spec.get('back_panel'):
            xy=entry['position'][:2] if 'position' in entry else entry['xy']
            angle=math.radians(yaw+turn)
            front=(math.sin(angle),-math.cos(angle))
            interior=(-xy[0],room['depth']/2-xy[1])
            if sum(a*b for a,b in zip(front,interior))<0:turn=-90
        yaw+=turn
    else:
        turn=0
    width,depth,height=dimensions
    if spec['mode']=='shelf':
        dimensions[2]=height-spec['top_height_m']-.035
        valid=.5<=width<=12 and .18<=depth<=1.4 and .7<=dimensions[2]<=2.5
    elif spec['mode']=='fridge':
        # Same length as a shelf run; a longer bank would fall back to catalog donors under 4 m.
        valid=.4<=width<=12 and .35<=depth<=1.4 and 1.2<=height<=2.8
    elif spec['mode']=='glazing':
        valid=.6<=width<=8 and .02<=depth<=.5 and 1.8<=height<=3.2
    elif spec['mode']=='chest':
        valid=.6<=width<=3 and .45<=depth<=1.2 and .6<=height<=1.2
    elif spec['mode']=='bakery':
        valid=.65<=width<=5 and .35<=depth<=.9 and 1.1<=height<=2.3
    else:
        valid=False
    if not valid:
        return None
    result = {'dimensions_m':dimensions,'rotation_z_deg':yaw,'local_axis_turn_degrees':turn}
    if spec['mode'] == 'fridge' and width >= 1.45:
        # Multi-bay housings need multiple panes even when under 3 m.
        result['door_count'] = max(2, round(width / .8))
    return result


def parametric_fixture_dimensions(layout, identifier, *, photo_style=None):
    """Return the exact final allocation only if the shared builder can fulfill it.

    Explicit children depend on measured catalog supports and are ineligible.
    This is also called by selection, so geometry checks use the final bounds.
    """
    objects={o['id']:o for o in layout['objects']}
    entry=objects[identifier]
    if entry['support_id']!='floor' or any(o['support_id']==identifier for o in objects.values()):
        return None
    spec=next((s for s in layout.get('retail_details',{}).get('fixtures',[])
               if s['object_id']==identifier),None)
    spec = styled_fixture_spec(spec, entry, photo_style)
    if is_glazing(entry['category']) and 'retail_details' in layout:
        spec={'mode':'glazing'}
    if not spec:return None
    frame = fixture_build_frame(entry, spec, layout['room'])
    if frame is None:
        return None
    if entry['category'] == DOUBLE_SIDED_PEG_SHELF and not is_double_sided(
            {'position': entry['xy']}, frame, spec, layout):
        return None
    return list(entry['target_dimensions_m'])


def styled_fixture_spec(spec, entry, style):
    if style is None:
        return spec
    mode = FIXTURE_STYLES[style]
    category = entry['category']
    if ((mode in ('shelf','fridge') and spec and spec['mode'] == mode)
            or (mode == 'chest' and category == 'chest_freezer')
            or (mode == 'bakery' and category in ('bakery_display', 'bakery_rack'))):
        return {**(spec or {}), 'mode':mode, 'object_id':entry['id'], 'photo_style':style}
    return spec


def replace_glazing(root,spec):
    """A bounded physical frontage: glass panes, mullions, rails and handles."""
    import bpy
    from retail_stock_geometry import Mesh
    from generate_scene import material
    for child in list(root.children_recursive):bpy.data.objects.remove(child,do_unlink=True)
    root.scale=(1,1,1);root.location=spec['position']
    root.rotation_euler=(0,0,math.radians(spec['rotation_z_deg']))
    width,depth,height=spec['dimensions_m'];mesh=Mesh('AutomaticGlazing_'+root.name)
    frame=material('AutomaticGlazingFrame',(.045,.052,.055),.28,.6)
    glass=material('AutomaticFrontageGlass',(.82,.9,.92),.06,0)
    shader=next(n for n in glass.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    shader.inputs['Transmission Weight'].default_value=.92;shader.inputs['IOR'].default_value=1.45
    handle=material('AutomaticGlassHandle',(.4,.44,.47),.22,.8)
    glazing_from_frame = spec.get('frame_infill', False)
    rail=.035;frame_depth=min(depth,.055);panes=max(2 if glazing_from_frame else 1,math.ceil(width/1.35))
    stripe = material('AutomaticGlazingBlueBand',(.025,.13,.41),.33,.12) if glazing_from_frame else None
    for index in range(panes+1):
        x=-width/2+rail/2+index*(width-rail)/panes
        mesh.box((x,0,height/2),(rail,frame_depth,height),frame)
    for z in (rail/2,height-rail/2):mesh.box((0,0,z),(width,frame_depth,rail),frame)
    pane_width=(width-rail)/panes-rail
    for index in range(panes):
        x=-width/2+rail/2+(index+.5)*(width-rail)/panes
        mesh.box((x,0,height/2),(pane_width,min(.008,depth/3),height-2*rail),glass)
        if stripe is not None:
            mesh.box((x,0,height*.44),(pane_width,min(depth,.018),.048),stripe)
    for sign in (-1,1):
        x=sign*min(.11,width/5)
        mesh.box((x,-depth/2+.006,min(1.05,height/2)),(.016,.012,.32),handle)
    obj=mesh.finish(root,bevel=0);obj['representation']='automatic_physical_glazing'
    return {'id':root.name,'stock_units':0,'dimensions_m':list(spec['dimensions_m'])}


FRONT_FRAME_IDS = ("entrance_frame_left", "entrance_frame_right", "entrance_frame_top")
FRONT_GLAZING_ID = "observed_front_glazing"


def entrance_frame(layout):
    """Find the measured front frame, separate from any transparent infill."""
    parts = {p['id']: p for p in layout.get('retail_details', {}).get('structures', [])
             if p['role'] == 'door_frame'}
    if layout['architecture']['front_wall'] or not all(k in parts for k in FRONT_FRAME_IDS):
        return None
    left, right, top = (parts[k] for k in FRONT_FRAME_IDS)
    for piece in (left, right, top):
        if not (-.10 <= piece['center_m'][1] <= .35
                and abs((piece['rotation_z_deg'] + 90.) % 180. - 90.) <= 1e-6):
            return None
    def edge(piece, axis, side):
        return piece['center_m'][axis] + side*piece['size_m'][axis]/2
    x0, x1 = edge(left, 0, -1), edge(right, 0, 1)
    y0, y1 = min(edge(p, 1, -1) for p in (left,right,top)), max(edge(p, 1, 1) for p in (left,right,top))
    z0, z1 = min(edge(p, 2, -1) for p in (left,right)), edge(top, 2, 1)
    inner_left, inner_right = edge(left, 0, 1), edge(right, 0, -1)
    lintel = edge(top, 2, -1)
    if (inner_right - inner_left < .60 or y1-y0 > .5
            or min(left['size_m'][2], right['size_m'][2]) < 1.6
            or not 1.8 <= lintel <= min(3.2, layout['room']['height'])
            or abs(z0) > .10):
        return None
    return {'bounds': ([x0,y0,z0], [x1,y1,z1]),
            'opening': (inner_left, inner_right, top['center_m'][1], lintel)}


def entrance_infill(layout):
    """Seat the glass inside its jambs, above a floor-level sill when present."""
    frame = entrance_frame(layout)
    if frame is None:
        return None
    left, right, center_y, lintel = frame['opening']
    depth = .055
    y = max(.028, center_y)
    width = right-left-.06
    sills = []
    for member in layout.get('retail_details', {}).get('structures', []):
        if (member['role'] != 'door_frame' or member['id'] in FRONT_FRAME_IDS
                or abs((member['rotation_z_deg']+90.) % 180.-90.) > 1e-6):
            continue
        x, sy, z = member['center_m']
        w, d, h = member['size_m']
        if (abs(z-h/2) <= .025 and .02 <= z+h/2 <= .14
                and x-w/2 <= left+.03 and x+w/2 >= right-.03
                and abs(sy-y) < (d+depth)/2-.005):
            sills.append((z+h/2, member['id']))
    bottom, sill = max(sills, default=(0., None))
    height = lintel-.03-bottom
    if not (.6 <= width <= 8 and 1.8 <= height <= 3.2):
        return None
    return {'position_m': [round((left+right)/2, 6), round(y, 6), round(bottom, 6)],
            'dimensions_m': [round(width, 6), depth, round(height, 6)],
            'threshold_id': sill}


def photo_appearance_layout(layout, observations):
    """Apply only recorded material/architecture observations to the inferred scene."""
    appearance = (observations or {}).get('appearance', {})
    if not appearance or 'retail_details' not in layout:
        return layout, []
    result = copy.deepcopy(layout)
    notes = []
    for spec in result['retail_details']['fixtures']:
        observed = appearance.get('fixture_stock_kind', {}).get(spec['object_id'])
        if observed is not None and observed != spec['kind'] and spec['mode'] != 'preserve':
            notes.append({'id': spec['object_id'], 'feature':'fixture_stock_kind',
                          'before':spec['kind'], 'after':observed})
            spec['kind'] = observed
    slot = entrance_infill(result) if appearance.get('entrance_style') == 'glazed_blue_band' else None
    if slot:
        identifier = FRONT_GLAZING_ID
        generated = next((o for o in result['objects'] if o['id'] == identifier), None)
        has_other_glass = any(o['id'] != identifier and is_glazing(o['category'])
                              for o in result['objects'])
        has_dependents = any(o['support_id'] == identifier for o in result['objects'])
        if (not has_other_glass and not has_dependents
                and identifier not in {o['id'] for o in result['retail_details']['structures']}
                and (generated is None or generated['category'] == 'storefront_glazing')):
            placement = {'id': identifier, 'category': 'storefront_glazing',
                         'xy': slot['position_m'][:2], 'target_dimensions_m': slot['dimensions_m'],
                         'rotation_z_deg': 0, 'support_id': 'floor', 'clearance_m': 0}
            if generated != placement:
                if generated is None:
                    result['objects'].append(placement)
                else:
                    generated.update(placement)
                notes.append({'id':identifier, 'feature':'photo_observed_glazing',
                              'geometry_source':'inferred_front_frame_opening',
                              'threshold_id':slot['threshold_id']})
    return result, notes


def is_double_sided(entry, frame, spec, layout):
    """Infer a freestanding gondola's central spine from shared architecture."""
    if spec['mode']!='shelf' or not spec.get('back_panel') or frame['dimensions_m'][1]<.5:
        return False
    yaw=math.radians(frame['rotation_z_deg'])
    side=( -math.sin(yaw), math.cos(yaw))
    xy=entry['position'][:2];depth=frame['dimensions_m'][1]
    room=layout['room'];omit=layout['architecture']['omit_surfaces']
    walls=[]
    for name,center,normal in [('left',[-room['width']/2,room['depth']/2],[1,0]),
                               ('right',[room['width']/2,room['depth']/2],[1,0]),
                               ('back',[0,room['depth']],[0,1])]:
        if name not in omit:walls.append((center,normal,0,None))
    if layout['architecture']['front_wall']:walls.append(([0,0],[0,1],0,None))
    for structure in layout.get('retail_details',{}).get('structures',[]):
        if structure['role']!='wall_segment':continue
        w,d,h=structure['size_m'];angle=math.radians(structure['rotation_z_deg'])
        if d>w:angle+=math.pi/2
        normal=[-math.sin(angle),math.cos(angle)]
        walls.append((structure['center_m'][:2],normal,min(w,d),max(w,d)))
    for center,normal,thickness,span in walls:
        if abs(sum(a*b for a,b in zip(side,normal)))<.9:continue
        delta=[xy[i]-center[i] for i in range(2)]
        if span is not None:
            tangent=[normal[1],-normal[0]]
            if abs(sum(a*b for a,b in zip(delta,tangent)))>span/2+frame['dimensions_m'][0]/2:continue
        distance=abs(sum(a*b for a,b in zip(delta,normal)))-depth/2-thickness/2
        if distance<.3:return False
    return True


def build_fixtures(bundle, layout, atlas, groups, *, preserved_fixtures=(), fixture_styles=None):
    """Rebuild bounded catalog fixture slots from model-inferred shared detail.

    Fixtures with explicit supported objects keep the verified catalog frame;
    this avoids removing supported children or changing their contact surface.
    """
    import bpy
    from reviewed_retail_fixtures import replace_shelf, replace_fridge
    entries={o['id']:o for o in bundle['shared_scene']['base_scene']['objects']}
    rebuilt=[];skipped=[]
    specs={s['object_id']: s for s in (layout or {}).get('retail_details', {}).get('fixtures', [])}
    stock_readings = stock_tiers_by_fixture(layout)
    semantic = {o['id']: o for o in (layout or {}).get('objects', [])}
    for identifier, style in (fixture_styles or {}).items():
        if identifier in semantic:
            styled = styled_fixture_spec(specs.get(identifier), semantic[identifier], style)
            if styled:
                specs[identifier] = styled
    glazing={o['id'] for o in (layout or {}).get('objects',[])
             if 'retail_details' in (layout or {}) and is_glazing(o['category']) and o['support_id']=='floor'}
    specs = [s for s in specs.values() if s['object_id'] not in glazing]
    specs += [{'object_id':identifier,'mode':'glazing','top_height_m':0} for identifier in sorted(glazing)]
    for spec in specs:
        identifier=spec['object_id']
        if spec['mode']=='preserve' or identifier in preserved_fixtures:continue
        root=bpy.data.objects.get(identifier);entry=entries[identifier]
        if root is None:raise ValueError('Photo fixture root is missing: '+identifier)
        if any(i != identifier for i in groups.get(identifier, [])):
            skipped.append({'id':identifier,'reason':'measured support retained for explicit child objects'})
            continue
        frame=fixture_build_frame(entry,spec,bundle['shared_scene']['base_scene']['room'])
        if frame is None:
            skipped.append({'id':identifier,'reason':'outside shared fixture-builder dimension range'})
            continue
        total_height=entry['dimensions'][2]
        payload={**spec, 'position':list(entry['position']), 'rotation_z_deg':entry['rotation_z_deg'],
                 **frame, 'stock_style':'photo_assortment',
                 'top_height':spec.get('top_height_m', 0.), 'stock_tiers':stock_readings.get(identifier, {})}
        payload['double_sided']=is_double_sided(entry,frame,spec,layout)
        payload['peg_stock'] = (semantic.get(identifier, {}).get('category') == DOUBLE_SIDED_PEG_SHELF
                                and payload['double_sided'])
        if spec['mode']=='shelf':
            record=replace_shelf(root,payload,atlas,bundle['scene_id'])
        elif spec['mode']=='glazing':
            payload['frame_infill'] = identifier == FRONT_GLAZING_ID
            record=replace_glazing(root,payload)
        elif spec['mode'] in ('chest','bakery'):
            from retail_fixture_appearance import replace_shaped_fixture
            record=replace_shaped_fixture(root,payload,atlas,bundle['scene_id'])
        else:
            record=replace_fridge(root,payload,atlas,bundle['scene_id'])
        for child in root.children_recursive:
            if child.type=='MESH':
                child['representation']='automatic_photo_inferred_'+spec['mode']
                child['fixture_id']=identifier
        root['geometry_source']='automatic_parametric_retail'
        rebuilt.append({**record,'mode':spec['mode'],'geometry_source':'shared_parametric_builder',
                        'local_axis_turn_degrees':frame['local_axis_turn_degrees'],
                        'double_sided':payload['double_sided'],
                        **({'photo_style': spec['photo_style']} if 'photo_style' in spec else {}),
                        'detail_source':'automatic_photo_inference','allocated_height_m':total_height})
    return rebuilt,skipped
