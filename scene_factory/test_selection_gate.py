"""Selection gate: every failing layer in one report, axis normalization, small-object omission and entrance names."""
import copy
import unittest
from unittest.mock import patch

from batch import atomic_json, file_sha256, read_json
import batch_multiview as runner
import library_layout
import library_repair
import library_selection
from library_selection import LibrarySelectionError, normalize_floor_axes, select_and_place
import retail_photo_details as details
from test_library_layout import fixture
from test_library_selection import Catalog
import vision_multiview as vision

MISSING = 'Library has no compatible assets for some requested objects'
GEOMETRY = 'Selected asset placement violates geometry constraints'
ENTRANCE_NAMES = ('glass_entrance_door_assembly', 'glazed_double_door', 'glazed_storefront_entrance')


def floor(identifier, category, xy, dims, yaw=0):
    return {'id': identifier, 'category': category, 'xy': list(xy), 'target_dimensions_m': list(dims),
            'rotation_z_deg': yaw, 'support_id': 'floor', 'clearance_m': 0}


def donor(catalog, category, dims, placement='floor'):
    """An asset of one more category, built from the test table's verified files. A table donor keeps its surface."""
    asset_id = category + '_seed'
    seed = copy.deepcopy(catalog.assets['table'])
    seed.update(asset_id=asset_id, category=category, geometry_variant_id=asset_id, placement=placement,
                support_surfaces=seed['support_surfaces'] if placement != 'floor' else [],
                material_variant_ids=[asset_id + '_mat'], dimensions_import_units=list(dims))
    catalog.assets[asset_id] = seed
    return catalog


def overhanging_tray(raw):
    """A tray off the edge of the fixture table, with a remote standing on the tray."""
    raw['objects'].append({'id': 'tray', 'category': 'tray', 'xy': [.77, 3], 'target_dimensions_m': [.3, .2, .04],
                           'rotation_z_deg': 0, 'support_id': 'table', 'clearance_m': .001})
    raw['objects'].append({**copy.deepcopy(fixture()['objects'][0]), 'id': 'tiny', 'xy': [.77, 3], 'support_id': 'tray'})
    return donor(Catalog(), 'tray', [.3, .2, .04], placement='table')


def fingerprint(bundle, bindings, report):
    """Everything a passing selection decides, serialized exactly as the batch stores it."""
    import hashlib, json
    kept = {key: report[key] for key in ('objects', 'settling', 'bound_objects', 'omitted_objects', 'camera_alignment')
            if key in report}
    return hashlib.sha256(json.dumps([bindings, bundle, kept], sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def passing_cases():
    """Selections that pass before and after the gate change: (name, layout, catalog, options)."""
    overlap = fixture(); other = copy.deepcopy(overlap['objects'][1]); other.update(id='second', xy=[1.3, 3])
    overlap['objects'].append(other)
    diversity = fixture(); catalog = Catalog(); variant = copy.deepcopy(catalog.assets['table'])
    variant.update(asset_id='table_b', geometry_variant_id='table_b', material_variant_ids=['table_b_mat'])
    catalog.assets['table_b'] = variant
    diversity['objects'][0].update(xy=[-1, 3]); diversity['objects'][1]['xy'] = [-1, 3]
    diversity['objects'].append({**copy.deepcopy(diversity['objects'][1]), 'id': 'second_table', 'xy': [1, 3]})
    shelf = fixture(); shelf['objects'] = shelf['objects'][1:]; shelf['room']['width'] = 10
    shelf['objects'][0].update(category='shelf', target_dimensions_m=[8.7, .5, 2.2])
    shelf['retail_details'] = {'fixtures': [{'object_id': 'table', 'mode': 'shelf', 'kind': 'mixed', 'levels': 6,
        'frame_color': [.5, .5, .5], 'rail_color': [.1, .2, .1], 'back_panel': True, 'endcaps': True,
        'stock_cell_m': .3, 'top_height_m': 0}], 'structures': [], 'floor_tiles': []}
    frontage = fixture(); frontage['objects'] = frontage['objects'][1:]
    frontage['objects'][0].update(category='storefront_glazing', target_dimensions_m=[3, .12, 2.6], xy=[0, .2])
    frontage['retail_details'] = {'fixtures': [], 'structures': [], 'floor_tiles': []}
    omitted = fixture(); omitted['objects'][1]['target_dimensions_m'] = [.6, .4, .8]
    omitted['objects'].append({**copy.deepcopy(omitted['objects'][1]), 'id': 'second', 'xy': [.2, 3]})
    for index in range(6):
        loose = copy.deepcopy(omitted['objects'][0]); loose.update(id=f'loose_{index}', xy=[-.05 + .06 * index, 3.1], support_id='second')
        omitted['objects'].append(loose)
    small = Catalog(); small.assets['table']['dimensions_import_units'] = [.6, .4, .8]
    small.assets['table']['support_surfaces'][0]['polygon_xy'] = [[-.3, -.2], [.3, -.2], [.3, .2], [-.3, .2]]
    portable = fixture(); portable['objects'][0].update(category='nested_buckets', target_dimensions_m=[.3, .3, .5])
    asset = copy.deepcopy(Catalog().assets['remote_control'])
    asset.update(category='nested_buckets', placement='floor', dimensions_import_units=[.3, .3, .5], scale_source='measured',
                 anchor={'type': 'bottom_center', 'point': [0, 0, 0]})
    portable_catalog = Catalog(); portable_catalog.assets.pop('remote_control'); portable_catalog.assets['nested_buckets'] = asset
    crate = fixture(); crate['room']['height'] = 2.
    box = {'category': 'crate', 'target_dimensions_m': [.6, .4, .7], 'rotation_z_deg': 0, 'clearance_m': 0, 'xy': [0, 3]}
    crate['objects'] = [crate['objects'][1], {**box, 'id': 'crate_low', 'support_id': 'table'},
                        {**box, 'id': 'crate_high', 'support_id': 'crate_low'},
                        {**box, 'id': 'bin_01', 'category': 'bin', 'support_id': 'floor', 'xy': [1.5, 1]}]
    crate_catalog = Catalog()
    crate_catalog.assets['crate'] = {**crate_catalog.assets['remote_control'], 'asset_id': 'crate', 'category': 'crate',
        'geometry_variant_id': 'crate', 'material_variant_ids': ['crate_mat'], 'dimensions_import_units': [.6, .4, .7],
        'support_surfaces': [{'id': 'lid', 'z': .7, 'polygon_xy': [[-.3, -.2], [.3, -.2], [.3, .2], [-.3, .2]]}]}
    crate_catalog.assets['bin'] = {**crate_catalog.assets['crate'], 'asset_id': 'bin', 'category': 'bin',
                                   'geometry_variant_id': 'bin', 'material_variant_ids': ['bin_mat'], 'placement': 'floor'}
    return [
        ('plain', fixture(), Catalog(), None),
        ('fixed scale', fixture(), Catalog(), {'min_uniform_scale': 1, 'max_uniform_scale': 1}),
        ('settled overlap', overlap, Catalog(), {'settle_max_shift_m': .2}),
        ('diversity', diversity, catalog, {'seed': 52, 'diversity': True}),
        ('parametric shelf', shelf, donor(Catalog(), 'shelf', [1.5, .8, 1.68]), {'prefer_catalog_fixture_geometry': True}),
        ('frontage', frontage, donor(Catalog(), 'cabinet', [1.5, .8, .75]), None),
        ('settled omission', omitted, small, {'settle_max_shift_m': .1, 'settle_max_omitted_fraction': .25}),
        ('portable prop', portable, portable_catalog, {'allow_portable_floor_props_on_support': True}),
        ('stacked crate omission', crate, crate_catalog, {'settle_max_shift_m': .1, 'settle_max_omitted_fraction': .25})]


class SelectionGateTests(unittest.TestCase):
    def solve(self, raw, catalog=None, options=None, **kwargs):
        return select_and_place(library_layout.expand_response(raw), raw, catalog or Catalog(), options, **kwargs)

    def blocked(self, raw, catalog=None, options=None, **kwargs):
        with self.assertRaises(LibrarySelectionError) as caught:
            self.solve(raw, catalog, options, **kwargs)
        self.assertEqual(caught.exception.report['status'], 'blocked')
        self.assertIsInstance(caught.exception, ValueError)
        return caught.exception

    def crowded(self):
        """The fixture table with its remote, one table reaching past the wall and one overlapping it."""
        raw = fixture()
        raw['objects'] += [floor('second', 'table', [2.6, 3], [1.5, .8, .75]), floor('third', 'table', [1, 3], [1.5, .8, .75])]
        return raw

    def test_a_missing_asset_no_longer_hides_placement_errors(self):
        raw = self.crowded(); raw['objects'][0]['category'] = 'not_in_library'
        error = self.blocked(raw)
        report = error.report
        self.assertEqual([row['code'] for row in report['errors']],
                         ['missing_compatible_asset', 'asset_outside_room', 'asset_bounds_overlap'])
        self.assertEqual(report['errors'], [
            {'code': 'missing_compatible_asset', 'object_id': 'remote', 'category': 'not_in_library'},
            {'code': 'asset_outside_room', 'object_id': 'second'},
            {'code': 'asset_bounds_overlap', 'object_ids': ['table', 'third']}])
        self.assertEqual(str(error), MISSING)
        # What has an asset is still placed and measured, so the repair model sees real positions.
        self.assertEqual(report['objects']['table']['position_m'], [0, 3, 0])
        self.assertEqual(report['objects']['second']['position_m'], [2.6, 3, 0])
        self.assertNotIn('position_m', report['objects']['remote'])
        _, editable, structures = library_repair.selection_patch_contract(raw, {'asset_selection_failure': report})
        self.assertEqual((editable, structures), ({'remote', 'table', 'second', 'third'}, set()))

    def test_an_unsupported_footprint_no_longer_stops_the_remaining_checks(self):
        raw = self.crowded(); raw['objects'] = raw['objects'][1:]
        catalog = overhanging_tray(raw)
        error = self.blocked(raw, catalog)
        report = error.report
        self.assertEqual([row['code'] for row in report['errors']],
                         ['no_verified_support_surface', 'asset_outside_room', 'asset_bounds_overlap'])
        self.assertEqual(report['errors'][0], {'code': 'no_verified_support_surface', 'object_id': 'tray', 'support_id': 'table'})
        self.assertEqual(str(error), 'Object footprint does not fit a verified support surface: tray')
        # Everything with a place of its own is still placed and checked.
        self.assertEqual(report['objects']['table']['position_m'], [0, 3, 0])
        self.assertEqual(report['objects']['second']['position_m'], [2.6, 3, 0])
        # What stands on the unplaced tray is not placed either and adds no error of its own.
        self.assertNotIn('position_m', report['objects']['tray'])
        self.assertNotIn('position_m', report['objects']['tiny'])
        _, editable, _ = library_repair.selection_patch_contract(raw, {'asset_selection_failure': report})
        self.assertEqual(editable, {'table', 'second', 'third', 'tray', 'tiny'})

    def test_every_unsupported_footprint_is_listed_and_the_message_names_the_first(self):
        raw = fixture(); raw['objects'][0]['xy'] = [.77, 3]
        raw['objects'] += [floor('desk', 'table', [1.4, 1], [1.5, .8, .75]),
                           {**copy.deepcopy(raw['objects'][0]), 'id': 'pen', 'xy': [2.17, 1], 'support_id': 'desk'}]
        error = self.blocked(raw)
        self.assertEqual([row['object_id'] for row in error.report['errors']], ['remote', 'pen'])
        self.assertEqual({row['support_id'] for row in error.report['errors']}, {'table', 'desk'})
        self.assertEqual(str(error), 'Object footprint does not fit a verified support surface: remote')

    def test_message_follows_the_first_failing_layer(self):
        raw = self.crowded()
        self.assertEqual(str(self.blocked(raw)), GEOMETRY)
        # A support surface fails as well: the geometry violations do not hide it.
        catalog = overhanging_tray(raw)
        self.assertEqual(str(self.blocked(raw, catalog)), 'Object footprint does not fit a verified support surface: tray')
        # An asset is missing as well: it comes first, and every layer is still listed.
        raw['objects'].append(floor('mystery', 'not_in_library', [-1.5, 1], [.3, .3, .3]))
        error = self.blocked(raw, catalog)
        self.assertEqual(str(error), MISSING)
        self.assertEqual([row['code'] for row in error.report['errors']],
                         ['missing_compatible_asset', 'no_verified_support_surface', 'asset_outside_room', 'asset_bounds_overlap'])
        # A single failing layer reads exactly as before the change.
        raw = fixture(); raw['objects'][0]['category'] = 'not_in_library'
        error = self.blocked(raw)
        self.assertEqual((str(error), error.report['errors']), (MISSING, [
            {'code': 'missing_compatible_asset', 'object_id': 'remote', 'category': 'not_in_library'}]))
        raw = fixture(); raw['objects'][0]['xy'] = [.77, 3]
        error = self.blocked(raw)
        self.assertEqual(str(error), 'Object footprint does not fit a verified support surface: remote')
        self.assertEqual(error.report['errors'], [{'code': 'no_verified_support_surface', 'object_id': 'remote', 'support_id': 'table'}])

    def test_passing_selections_are_unchanged(self):
        # Fingerprints taken from the code before the gate change, over the same cases.
        expected = GOLDEN
        for name, raw, catalog, options in passing_cases():
            with self.subTest(case=name):
                before = copy.deepcopy(raw)
                bundle, bindings, report = self.solve(raw, catalog, options)
                self.assertEqual(report['status'], 'passed')
                self.assertEqual(fingerprint(bundle, bindings, report), expected[name])
                self.assertEqual(raw, before)

    def test_turned_floor_object_sized_in_world_axes_is_normalized(self):
        # A rear shelf run as a real shop recorded it: 6.8 m along world X, written as width X = 6.8 and
        # then turned 90 degrees, which the selector reads as a 6.8 m reach towards the rear wall.
        raw = fixture(); raw['objects'] = [floor('rear_shelf', 'shelf', [.4, 10.7], [6.8, .75, 2.15], 90)]
        raw['room'].update(width=10, depth=12)
        raw['retail_details'] = {'fixtures': [{'object_id': 'rear_shelf', 'mode': 'shelf', 'kind': 'mixed', 'levels': 6,
            'frame_color': [.5, .5, .5], 'rail_color': [.1, .2, .1], 'back_panel': True, 'endcaps': True,
            'stock_cell_m': .3, 'top_height_m': 0}], 'structures': [], 'floor_tiles': []}
        catalog = donor(Catalog(), 'shelf', [1.5, .8, 1.68])
        before = copy.deepcopy(raw)
        result, notes = normalize_floor_axes(raw)
        self.assertEqual(raw, before)
        self.assertIsNot(result, raw)
        self.assertEqual(notes, [{'object_id': 'rear_shelf', 'given_dimensions_m': [6.8, .75, 2.15], 'used_dimensions_m': [.75, 6.8, 2.15]}])
        self.assertEqual(result, {**before, 'objects': [{**before['objects'][0], 'target_dimensions_m': [.75, 6.8, 2.15]}]})
        self.assertEqual(normalize_floor_axes(result), (result, []))
        error = self.blocked(raw, catalog)
        self.assertEqual([row['code'] for row in error.report['errors']], ['asset_outside_room'])
        self.assertNotIn('axis_normalized', error.report['objects']['rear_shelf'])
        # The layout handed to selection and to the builder is the normalized one, and selection leaves it as is.
        normalized = {**before, 'objects': [{**before['objects'][0], 'target_dimensions_m': [.75, 6.8, 2.15]}]}
        self.assertEqual(result, normalized)
        bundle, bindings, report = self.solve(result, catalog, axis_swaps=notes)
        self.assertEqual(result, normalized)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['objects']['rear_shelf']['axis_normalized'],
                         {'given_dimensions_m': [6.8, .75, 2.15], 'used_dimensions_m': [.75, 6.8, 2.15]})
        shelf = bundle['shared_scene']['base_scene']['objects'][0]
        self.assertEqual((shelf['position'], shelf['dimensions'], shelf['rotation_z_deg']), ([.4, 10.7, 0], [.75, 6.8, 2.15], 90))

    def test_axes_are_normalized_only_under_that_condition(self):
        turned = lambda yaw, xy, dims: floor('shelf', 'shelf', xy, dims, yaw)   # noqa: E731
        untouched = [turned(0, [0, 3], [.4, 1.2, .9]), turned(180, [-2.25, 3], [.4, 1.2, .9]),      # not turned 90/270
                     turned(90, [0, 3], [.4, 1.2, .9]),                                             # inside as given
                     turned(90, [-2.9, 3], [.4, 1.2, .9]),                                          # outside either way
                     turned(90, [-2.25, 3], [1.2, .4, .9]),                                         # given inside, swap outside
                     {**turned(90, [-2.25, 3], [.4, 1.2, .9]), 'support_id': 'table'},             # not on the floor
                     {**turned(90, [-2.25, 3], [.4, 1.2, .9]), 'target_dimensions_m': [.4, 7, .9]}]  # too long either way
        for entry in untouched:
            with self.subTest(entry=entry):
                raw = fixture(); raw['objects'] = [entry, raw['objects'][1]]
                self.assertEqual(normalize_floor_axes(raw), (raw, []))
        for yaw in (90, 270, -90, -270):
            raw = fixture(); raw['objects'] = [turned(yaw, [-2.25, 3], [.4, 1.2, .9]), raw['objects'][1]]
            result, notes = normalize_floor_axes(raw)
            self.assertEqual((result['objects'][0]['target_dimensions_m'], [n['object_id'] for n in notes]), ([1.2, .4, .9], ['shelf']))

    def test_only_the_named_objects_are_swapped(self):
        # Two runs the model sized in world axes and turned: a rear run and a run along the left wall.
        raw = fixture(); raw['room'].update(width=10, depth=12)
        raw['objects'] = [floor('rear_shelf', 'shelf', [.4, 10.7], [6.8, .75, 2.15], 90),
                          floor('side_shelf', 'shelf', [-4.6, 6], [.5, 4, 2], 270)]
        dimensions = lambda layout: {o['id']: o['target_dimensions_m'] for o in layout['objects']}   # noqa: E731
        result, notes = normalize_floor_axes(raw)
        self.assertEqual(([n['object_id'] for n in notes], dimensions(result)),
                         (['rear_shelf', 'side_shelf'], {'rear_shelf': [.75, 6.8, 2.15], 'side_shelf': [4, .5, 2]}))
        result, notes = normalize_floor_axes(raw, only={'side_shelf', 'not_in_the_layout'})
        self.assertEqual(([n['object_id'] for n in notes], dimensions(result)),
                         (['side_shelf'], {'rear_shelf': [6.8, .75, 2.15], 'side_shelf': [4, .5, 2]}))
        self.assertEqual(dimensions(raw), {'rear_shelf': [6.8, .75, 2.15], 'side_shelf': [.5, 4, 2]})
        # Nothing named: the layout comes back as it is. Both named: the same result as without only.
        self.assertEqual(normalize_floor_axes(raw, only=set()), (raw, []))
        self.assertEqual(normalize_floor_axes(raw, only={'rear_shelf', 'side_shelf'}), normalize_floor_axes(raw))

    def test_stale_normalization_notes_are_not_recorded(self):
        raw = fixture()
        note = {'object_id': 'table', 'given_dimensions_m': [.8, 1.5, .75], 'used_dimensions_m': [1.5, .8, .75]}
        _, _, report = self.solve(raw, axis_swaps=[note, {**note, 'object_id': 'remote'}])
        self.assertEqual(report['objects']['table']['axis_normalized'],
                         {'given_dimensions_m': [.8, 1.5, .75], 'used_dimensions_m': [1.5, .8, .75]})
        self.assertNotIn('axis_normalized', report['objects']['remote'])
        _, _, report = self.solve(raw, axis_swaps=[{**note, 'used_dimensions_m': [9, 9, 9]}])
        self.assertNotIn('axis_normalized', report['objects']['table'])

    def test_cooler_bank_up_to_twelve_metres_is_built_by_the_shared_builder(self):
        bank = floor('bank', 'glass_door_refrigerator', [0, 3], [8.2, .9, 2.05])
        spec = {'mode': 'fridge', 'object_id': 'bank'}
        for length, doors in ((8., 10), (8.2, 10), (12., 15)):
            frame = details.fixture_build_frame({**bank, 'target_dimensions_m': [length, .9, 2.05]}, spec, {'depth': 6})
            self.assertEqual((frame['dimensions_m'], frame['door_count']), ([length, .9, 2.05], doors))
        self.assertIsNone(details.fixture_build_frame({**bank, 'target_dimensions_m': [12.1, .9, 2.05]}, spec, {'depth': 6}))
        self.assertIsNone(details.fixture_build_frame({**bank, 'target_dimensions_m': [8.2, .9, 2.81]}, spec, {'depth': 6}))
        self.assertIsNone(details.fixture_build_frame({**bank, 'target_dimensions_m': [8.2, 1.41, 2.05]}, spec, {'depth': 6}))
        raw = fixture(); raw['room']['width'] = 14; raw['objects'] = [bank]
        raw['retail_details'] = {'fixtures': [{**spec, 'kind': 'beverage', 'levels': 5, 'frame_color': [.5, .5, .5],
            'rail_color': [.1, .2, .1], 'back_panel': False, 'endcaps': False, 'stock_cell_m': .1, 'top_height_m': 0}],
            'structures': [], 'floor_tiles': []}
        catalog = donor(Catalog(), 'glass_door_refrigerator', [3.5, .8, 2.1])
        bundle, bindings, report = self.solve(raw, catalog)
        record = report['objects']['bank']
        self.assertEqual((record['status'], record['geometry_source'], record['dimensions_m']),
                         ('selected', 'shared_parametric_builder', [8.2, .9, 2.05]))
        self.assertEqual(bundle['shared_scene']['base_scene']['objects'][0]['dimensions'], [8.2, .9, 2.05])

    def omitted_scene(self):
        """A mat no asset fits, a bag standing on it, and seven objects that select normally."""
        raw = fixture()
        raw['objects'] += [floor('mat', 'floor_mat', [2, 1], [.6, .4, .012]), floor('second', 'table', [-1.6, 4.5], [1.5, .8, .75])]
        raw['objects'].append({**copy.deepcopy(raw['objects'][0]), 'id': 'bag', 'xy': [2, 1], 'support_id': 'mat'})
        for index in range(4):
            raw['objects'].append({**copy.deepcopy(raw['objects'][0]), 'id': f'loose_{index}', 'xy': [-2.1 + .3 * index, 4.5],
                                   'support_id': 'second'})
        return raw

    def test_small_floor_object_without_an_asset_blocks_unless_omission_is_enabled(self):
        raw = self.omitted_scene()
        for options in (None, {'settle_max_shift_m': .1}, {'settle_max_shift_m': .1, 'settle_max_omitted_fraction': 0}):
            with self.subTest(options=options):
                error = self.blocked(raw, options=options)
                self.assertEqual(str(error), MISSING)
                self.assertEqual(error.report['errors'], [{'code': 'missing_compatible_asset', 'object_id': 'mat', 'category': 'floor_mat'}])
                self.assertNotIn('status', error.report['objects']['mat'])
                self.assertEqual(error.report.get('settling', {}).get('omitted_objects', []), [])

    def test_small_floor_object_without_an_asset_is_omitted_with_what_stands_on_it(self):
        raw = self.omitted_scene()
        bundle, bindings, report = self.solve(raw, options={'settle_max_shift_m': .1, 'settle_max_omitted_fraction': .25})
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['objects']['mat']['status'], 'omitted')
        self.assertIn('no compatible asset', report['objects']['mat']['omission_reason'])
        self.assertEqual(report['objects']['bag']['status'], 'omitted')
        self.assertIn('mat', report['objects']['bag']['omission_reason'])
        self.assertEqual(report['settling']['omitted_objects'], ['bag', 'mat'])
        self.assertEqual(report['omitted_objects'], 2)
        self.assertEqual(report['errors'], [])
        self.assertEqual({e['id'] for e in bundle['shared_scene']['base_scene']['objects']},
                         {'table', 'remote', 'second', 'loose_0', 'loose_1', 'loose_2', 'loose_3'})
        self.assertEqual({b['object_id'] for b in bindings['instances']},
                         {'table', 'remote', 'second', 'loose_0', 'loose_1', 'loose_2', 'loose_3'})
        self.assertEqual(report['bound_objects'], 7)
        self.assertEqual(report['objects']['table']['status'], 'selected')
        # The omission is bounded: two of nine objects exceed a tenth of the scene.
        error = self.blocked(raw, options={'settle_max_shift_m': .1, 'settle_max_omitted_fraction': .1})
        self.assertEqual([row['code'] for row in error.report['errors']], ['missing_compatible_asset'])
        self.assertNotIn('status', error.report['objects']['mat'])

    def test_omission_never_drops_a_large_or_a_supported_object(self):
        raw = self.omitted_scene(); raw['objects'][2].update(category='checkout_counter', target_dimensions_m=[1.2, .6, .95])
        error = self.blocked(raw, options={'settle_max_shift_m': .1, 'settle_max_omitted_fraction': .25})
        self.assertEqual([row['code'] for row in error.report['errors']], ['missing_compatible_asset'])
        self.assertNotIn('status', error.report['objects']['mat'])
        raw = self.omitted_scene(); raw['objects'][0]['category'] = 'not_in_library'
        error = self.blocked(raw, options={'settle_max_shift_m': .1, 'settle_max_omitted_fraction': .25})
        # The remote stands on a table, so it is never left out; the mat on the floor is.
        self.assertEqual([row['object_id'] for row in error.report['errors']], ['remote'])
        self.assertEqual(error.report['objects']['mat']['status'], 'omitted')

    def test_entrance_names_take_the_glazing_path_of_their_library_name(self):
        def scene(category):
            raw = fixture(); raw['objects'] = [floor('door', category, [0, .06], [2.65, .1, 2.65]), raw['objects'][1]]
            raw['retail_details'] = {'fixtures': [], 'structures': [], 'floor_tiles': []}
            return raw
        catalog = donor(Catalog(), 'cabinet', [1.5, .8, .75])
        library_named = self.solve(scene('storefront_glazing'), catalog)
        for name in ENTRANCE_NAMES:
            with self.subTest(category=name):
                raw = scene(name)
                bundle, bindings, report = self.solve(raw, catalog)
                record = report['objects']['door']
                self.assertEqual(report['status'], 'passed')
                # What is selected and built is what the library name selects; only the report keeps the model's name.
                self.assertEqual((bundle, bindings), library_named[:2])
                self.assertEqual(record['category'], name)
                self.assertEqual(record['category_mapping'], {'from': name, 'to': 'storefront_glazing'})
                self.assertEqual((record['geometry_source'], record['catalog_seed_category'], record['dimensions_m']),
                                 ('shared_parametric_builder', 'cabinet', [2.65, .1, 2.65]))
                self.assertEqual(bindings['instances'][0]['asset_id'], 'cabinet_seed')
                self.assertEqual(bundle['shared_scene']['base_scene']['objects'][0]['dimensions'], [2.65, .1, 2.65])
                self.assertTrue(details.is_glazing(name))
                # The shared builder can fulfill the object's own size, which is what selection and build_fixtures ask.
                self.assertEqual(details.parametric_fixture_dimensions(raw, 'door'), [2.65, .1, 2.65])
                self.assertEqual(details.parametric_fixture_dimensions(scene('storefront_glazing'), 'door'), [2.65, .1, 2.65])
        self.assertNotIn('category_mapping', library_named[2]['objects']['door'])
        # Names the model did not use for an entrance are not mapped.
        raw = fixture(); raw['objects'][0]['category'] = 'not_in_library'
        self.assertNotIn('category_mapping', self.blocked(raw).report['objects']['remote'])

    def test_entrance_name_outside_the_glazing_range_is_mapped_but_still_has_no_asset(self):
        # A frontage the builder cannot fulfill (deeper than 0.5 m) keeps the ordinary missing-asset result.
        raw = fixture(); raw['objects'] = [floor('door', 'glass_entrance_door_assembly', [0, .4], [2.4, .8, 2.38]), raw['objects'][1]]
        raw['retail_details'] = {'fixtures': [], 'structures': [], 'floor_tiles': []}
        error = self.blocked(raw, donor(Catalog(), 'cabinet', [1.5, .8, .75]))
        self.assertEqual(error.report['errors'], [{'code': 'missing_compatible_asset', 'object_id': 'door', 'category': 'glass_entrance_door_assembly'}])
        self.assertEqual(error.report['objects']['door']['category_mapping'],
                         {'from': 'glass_entrance_door_assembly', 'to': 'storefront_glazing'})


class BatchAxisNormalizationTests(unittest.TestCase):
    def setUp(self):
        from test_auto_asset_batch import AutomaticAssetBatchTests
        self.save_catalog = lambda: atomic_json(self.catalog_path, self.library.data)
        AutomaticAssetBatchTests.setUp(self)
        self.args.max_repairs = 1
        self.args.pipeline_options = {'scene_wire_format': 'library_layout_v1', 'repair_mode': 'library_layout'}
        model = {'provider': 'openai_chat', 'model': 'fixture', 'base_url': 'http://127.0.0.1:1/v1', 'api_key_env': ''}
        self.args.model_configs = {role: model for role in ('analysis', 'review', 'repair')}
        chair = self.library.data['assets'][0]
        for identifier, category, dims in (('bench_01', 'bench', [1.2, .4, .9]), ('chair_wide', 'chair', [.6, .5, .9])):
            asset = copy.deepcopy(chair)
            asset.update(asset_id=identifier, family_id=category, geometry_variant_id=identifier, category=category,
                         dimensions_import_units=dims, material_variant_ids=['mat_' + identifier])
            material = copy.deepcopy(self.library.data['material_variants']['mat_01'])
            material.update(material_variant_id='mat_' + identifier, compatible_geometry_ids=[identifier])
            self.library.data['assets'].append(asset)
            self.library.data['material_variants']['mat_' + identifier] = material
        self.save_catalog()
        self.scene_objects = [floor('seat', 'chair', [1.5, 2], [.5, .6, .9]), floor('bench', 'bench', [-2.25, 4], [.4, 1.2, .9], 90),
                              floor('mystery', 'not_in_library', [0, 1], [.3, .3, .3])]

    def layout(self, scene_id, views):
        raw = fixture(); raw['scene_id'] = scene_id
        raw['views'] = [{**v, 'source_image': 'input:' + v['id'], 'camera': copy.deepcopy(raw['views'][0]['camera'])} for v in views]
        raw['objects'] = copy.deepcopy(self.scene_objects)
        return raw

    def analyze(self, scene_id, views, output, **kwargs):
        raw = self.layout(scene_id, views)
        bundle = vision.normalize_response(library_layout.expand_response(raw), views, scene_id)[0]
        atomic_json(output, bundle); atomic_json(output.parent / 'initial_layout.json', raw)
        atomic_json(output.parent / 'analysis_provenance.json', {'bundle_sha256': file_sha256(output),
            'layout_sha256': file_sha256(output.parent / 'initial_layout.json')})
        return bundle

    def repair(self, layout, bundle, *args, **kwargs):
        fixed = copy.deepcopy(layout)
        fixed['objects'] = [o for o in fixed['objects'] if o['id'] != 'mystery']
        return vision.normalize_response(library_layout.expand_response(fixed), bundle['views'], fixed['scene_id'])[0], fixed

    def generate(self, repair, selection=None):
        """Run the scene with the repair model replaced. Returns (result, every layout handed to selection)."""
        from test_batch_multiview import GroupedBatchTests
        if selection is not None:
            self.args.asset_selection_options = selection
        group = runner.load_groups(self.groups_path)[0]
        render = lambda *a: GroupedBatchTests.fake_render(self, *a)   # noqa: E731
        handed, select = [], library_selection.select_and_place
        def counted(bundle, layout, *args, **kwargs):
            handed.append({o['id']: o for o in layout['objects']})
            return select(bundle, layout, *args, **kwargs)
        with patch.object(library_selection, 'select_and_place', side_effect=counted), \
             patch.object(library_layout, 'analyze', side_effect=self.analyze), patch.object(runner, 'run_stage', side_effect=render), \
             patch.object(library_repair, 'repair', side_effect=repair):
            return runner.run_job(group, self.args, self.pipeline), handed

    def test_normalized_layout_is_written_selected_and_compared_on_resume(self):
        first, handed = self.generate(RuntimeError('interrupted after the blocked selection'))
        self.assertEqual((first['status'], first['failed_stage']), ('failed', 'automatic_library_selection_repair'))
        # As given the bench fits no asset: the catalog's bench is 1.2 m wide and 0.4 m deep. The selection
        # is repeated once with the bench's width and depth exchanged.
        self.assertEqual([objects['bench']['target_dimensions_m'] for objects in handed], [[.4, 1.2, .9], [1.2, .4, .9]])
        scene = self.args.output_dir / 'lab'
        self.assertEqual([o['target_dimensions_m'] for o in read_json(scene / 'initial_layout.json')['objects'] if o['id'] == 'bench'], [[.4, 1.2, .9]])
        recorded = next(o for o in read_json(scene / 'iteration_00/library_layout.json')['objects'] if o['id'] == 'bench')
        self.assertEqual((recorded['target_dimensions_m'], recorded['rotation_z_deg'], recorded['xy']), ([1.2, .4, .9], 90, [-2.25, 4]))
        report = read_json(scene / 'iteration_00/asset_selection.json')
        self.assertEqual([e['code'] for e in report['errors']], ['missing_compatible_asset'])
        self.assertEqual(report['objects']['bench']['axis_normalized'],
                         {'given_dimensions_m': [.4, 1.2, .9], 'used_dimensions_m': [1.2, .4, .9]})
        self.assertEqual(report['objects']['bench']['position_m'], [-2.25, 4, 0])
        second, handed = self.generate(self.repair)
        # Resumed, the same two attempts reproduce the layout on disk, so the comparison passes.
        self.assertEqual([objects['bench']['target_dimensions_m'] for objects in handed], [[.4, 1.2, .9], [1.2, .4, .9], [1.2, .4, .9]])
        self.assertEqual((second['status'], second['iteration']), ('generated_unreviewed', 'iteration_01'), second)
        built = {e['id']: e for e in read_json(scene / 'iteration_01/scene_bundle.json')['shared_scene']['base_scene']['objects']}
        self.assertEqual((built['bench']['dimensions'], built['bench']['rotation_z_deg'], built['bench']['position']),
                         ([1.2, .4, .9], 90, [-2.25, 4, 0]))
        self.assertNotIn('mystery', built)
        self.assertEqual({b['object_id'] for b in read_json(scene / 'iteration_01/asset_bindings.json')['instances']}, {'seat', 'bench'})

    def turned_scene(self):
        """A chair 5 cm through the left wall as given: 0.6 m along world X although the catalog's chair is 0.5 m wide."""
        self.scene_objects = [floor('seat', 'chair', [1.5, 2], [.5, .6, .9]), floor('turned_seat', 'chair', [-2.25, 4.5], [.5, .6, .9], 90)]
        self.assertEqual([note['object_id'] for note in normalize_floor_axes({'room': fixture()['room'], 'objects': self.scene_objects})[1]],
                         ['turned_seat'])

    def test_a_fixture_reported_outside_the_room_is_swapped_and_selected_again(self):
        self.turned_scene()
        result, handed = self.generate(AssertionError('no repair is expected'))
        self.assertEqual((result['status'], result['iteration']), ('generated_unreviewed', 'iteration_00'), result)
        self.assertEqual([objects['turned_seat']['target_dimensions_m'] for objects in handed], [[.5, .6, .9], [.6, .5, .9]])
        scene = self.args.output_dir / 'lab'
        recorded = next(o for o in read_json(scene / 'iteration_00/library_layout.json')['objects'] if o['id'] == 'turned_seat')
        self.assertEqual((recorded['target_dimensions_m'], recorded['rotation_z_deg'], recorded['xy']), ([.6, .5, .9], 90, [-2.25, 4.5]))
        self.assertEqual([o['target_dimensions_m'] for o in read_json(scene / 'initial_layout.json')['objects'] if o['id'] == 'turned_seat'], [[.5, .6, .9]])
        report = read_json(scene / 'iteration_00/asset_selection.json')
        self.assertEqual((report['status'], report['errors']), ('passed', []))
        self.assertEqual(report['objects']['turned_seat']['axis_normalized'],
                         {'given_dimensions_m': [.5, .6, .9], 'used_dimensions_m': [.6, .5, .9]})
        self.assertNotIn('axis_normalized', report['objects']['seat'])
        built = {e['id']: e for e in read_json(scene / 'iteration_00/scene_bundle.json')['shared_scene']['base_scene']['objects']}
        self.assertEqual((built['turned_seat']['dimensions'], built['turned_seat']['rotation_z_deg'], built['turned_seat']['position']),
                         ([.6, .5, .9], 90, [-2.25, 4.5, 0]))

    def test_a_layout_that_passes_as_given_is_selected_once_and_keeps_its_dimensions(self):
        # With settling on, the chair as given moves 6 cm inside the room and the selection passes.
        self.turned_scene()
        result, handed = self.generate(AssertionError('no repair is expected'), selection={'seed': 31, 'settle_max_shift_m': .2})
        self.assertEqual((result['status'], result['iteration']), ('generated_unreviewed', 'iteration_00'), result)
        self.assertEqual([objects['turned_seat']['target_dimensions_m'] for objects in handed], [[.5, .6, .9]])
        scene = self.args.output_dir / 'lab'
        recorded = next(o for o in read_json(scene / 'iteration_00/library_layout.json')['objects'] if o['id'] == 'turned_seat')
        self.assertEqual((recorded['target_dimensions_m'], recorded['rotation_z_deg'], recorded['xy']), ([.5, .6, .9], 90, [-2.25, 4.5]))
        report = read_json(scene / 'iteration_00/asset_selection.json')
        self.assertNotIn('axis_normalized', report['objects']['turned_seat'])
        built = {e['id']: e for e in read_json(scene / 'iteration_00/scene_bundle.json')['shared_scene']['base_scene']['objects']}
        self.assertEqual((built['turned_seat']['dimensions'], built['turned_seat']['rotation_z_deg'], built['turned_seat']['position']),
                         ([.5, .6, .9], 90, [-2.19, 4.5, 0]))


# SHA-256 over [bindings, bundle, report objects/settling] of each passing case, computed with the
# selector before the selection-gate change (2026-11-24). A different value means a selection that
# used to pass now decides something else.
GOLDEN = {
    'plain': '81c79d2318c174414f5d8d63da45a825f1f73574ece17ece93dc9efb2c3e5153',
    'fixed scale': '7ecf298581bc7751902fb8c1825dbbaf409c766eeca6ffe47a7de47f4268eec3',
    'settled overlap': '22fd186acde0cf847b3863ef10c5ad08344c868da15118fa04bdbe84cb32c3f9',
    'diversity': 'd77973d5118f1bf2299ffa96f8b6740d55dddf1ae84ffafca93627e8ccfdbaf3',
    'parametric shelf': '3a9c6194352a28fb6f7568eee03b95675a428bd3322d4f75d510fcfe7557999f',
    'frontage': '827447213bd053c0d1141bb65071601396c6e392a95f57be7cde412e5e2d6171',
    'settled omission': 'bea047fd5cde8632dbecff98a6b19aaabf870d3951134a4252f8e230421a7e67',
    'portable prop': '02eb9e3b04011f9eddde559254c286ea77892ab6fb7aa77778782140714e7a23',
    'stacked crate omission': '81ddd407bd8ab7f20bb7c9a212a2ef4fed1ca2d53f1b5432ba318114f130a90c'}


if __name__ == '__main__':
    unittest.main()
