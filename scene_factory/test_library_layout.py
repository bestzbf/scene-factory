"""Library layout contract tests, including loopback transport recovery."""
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from batch import file_sha256, read_json
import library_layout as layout
import library_repair
import model_api
from multiview_spec import validate
from test_model_api import FixtureServer, Handler, PNG, chat
import vision_multiview as vision


def fixture():
    return {
        'schema_version': 'library_layout_v1', 'scene_id': 'room', 'scene_type': 'living_room',
        'description': 'Synthetic local contract test, not photo reconstruction.', 'seed': 42,
        'room': {'width': 5, 'depth': 6, 'height': 3, 'wall_color': [.6, .6, .6],
                 'floor_color': [.3, .3, .3], 'ceiling_color': [.8, .8, .8]},
        'views': [{'id': 'view_01', 'source_image': 'input:view_01', 'width': 1, 'height': 1,
                   'camera': {'position': [0, .5, 1.6], 'target': [0, 4, 1],
                              'lens_mm': 24, 'roll_degrees': 0}}],
        'architecture': {'omit_surfaces': [], 'front_wall': False},
        'lighting': {'energy': 500, 'color': [1, .95, .9], 'world_strength': .1},
        'lights': [], 'exposure': 0, 'world_color': [.3, .35, .4],
        'objects': [
            {'id': 'remote', 'category': 'remote_control', 'xy': [0, 3],
             'target_dimensions_m': [.05, .18, .02], 'rotation_z_deg': 0,
             'support_id': 'table', 'clearance_m': .001},
            {'id': 'table', 'category': 'table', 'xy': [0, 3],
             'target_dimensions_m': [1.5, .8, .75], 'rotation_z_deg': 0,
             'support_id': 'floor', 'clearance_m': 0}],
        'assumptions': ['Source geometry and physical scale are not measured here.']}


def catalog_fixture(count=1):
    return {'schema_version': 'asset_catalog_v1', 'root': '/not-sent-to-model',
            'assets': [{'asset_id': 'secret_asset_' + str(i), 'category': 'table',
                        'status': 'technical_ready', 'placement': 'floor',
                        'dimensions_import_units': [1.5, .8, .75], 'meters_per_unit': 1,
                        'model_file': 'private/model_' + str(i) + '.glb',
                        'support_surfaces': [{'z': .75}]}
                       for i in range(count)]}


class RetailAppearanceContractTests(unittest.TestCase):
    def test_photo_shelf_accepts_cup_display_rack_but_not_counters_or_pegboards(self):
        from retail_photo_details import parametric_fixture_dimensions

        raw = fixture()
        rack = raw['objects'][1]
        rack.update(id='cup_display', category='cup_display_rack',
                    target_dimensions_m=[.61, .27, 1.29])
        raw['objects'] = [rack]
        tier = {'tier': 2, 'view_id': 'view_01', 'facings': 3, 'coverage_pct': 78, 'depth_rows': -1}
        raw['retail_details'] = {
            'structures': [], 'floor_tiles': [],
            'fixtures': [{'object_id': rack['id'], 'mode': 'shelf', 'kind': 'cup', 'levels': 4,
                          'frame_color': [.1, .25, .39], 'rail_color': [.3, .43, .2],
                          'back_panel': True, 'endcaps': False, 'stock_cell_m': .12,
                          'top_height_m': .12}],
            'stock_observations': [{'object_id': rack['id'], 'tiers': [tier]}],
        }
        normalized, changes = layout.canonicalize_model_layout(raw)
        layout.validate_layout(normalized)
        self.assertEqual(changes, [])
        self.assertEqual(normalized, raw)
        self.assertEqual(parametric_fixture_dimensions(normalized, rack['id']), [.61, .27, 1.29])

        for category in ('checkout_counter', 'display_counter', 'table', 'merchandise_pegboard_display'):
            with self.subTest(category=category):
                rack['category'] = category
                normalized, _ = layout.canonicalize_model_layout(raw)
                with self.assertRaisesRegex(ValueError, 'Photo shelf replacement requires a shelf category'):
                    layout.validate_layout(normalized)

        rack['category'] = 'merchandise_pegboard_display'
        raw['retail_details']['fixtures'][0]['mode'] = 'preserve'
        normalized, _ = layout.canonicalize_model_layout(raw)
        layout.validate_layout(normalized)
        self.assertEqual(normalized['objects'], raw['objects'])
        self.assertEqual(normalized['retail_details']['stock_observations'], [])
        self.assertIsNone(parametric_fixture_dimensions(normalized, rack['id']))

    def test_analysis_and_visual_repair_share_the_shelf_category_contract(self):
        import automatic_repair
        from retail_photo_details import SHELF_REPLACEMENT_CATEGORIES

        prefix = 'Allowed categories for mode=shelf: '
        expected = prefix + ', '.join(sorted(SHELF_REPLACEMENT_CATEGORIES)) + '.'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / 'photo.png'
            photo.write_bytes(PNG)
            raw = fixture()
            raw['retail_details'] = {
                'structures': [], 'fixtures': [], 'floor_tiles': [], 'stock_observations': [],
                'appearance': {'visible_strip_lights': [], 'glass_lid_freezers': [], 'metal_floor': []},
            }
            views = [{**raw['views'][0], 'source_image': str(photo)}]
            catalog = response_catalog_fixture()
            with patch.object(vision, '_analysis_request', return_value=(raw, {})) as infer, \
                    patch.object(automatic_repair, '_input_images', return_value=([photo], [], {}, [])):
                bundle = layout.analyze('room', views, root / 'initial_bundle.json', catalog, retail_details=True)
                library_repair.repair(raw, bundle, root / 'repair', {'revised_bundle': bundle}, catalog, None,
                                      phase='visual', retail_details=True)

            self.assertEqual(infer.call_count, 2)
            for request in infer.call_args_list:
                prompt = request.args[0]
                self.assertEqual(next(line for line in prompt.splitlines() if line.startswith(prefix)), expected)
                self.assertIn('hanging-only fixtures (such as merchandise_pegboard_display)', prompt)
                self.assertIn('Rows of hooked products are not decks.', prompt)

    def test_glass_display_refrigerator_accepts_fridge_detail(self):
        from library_layout import validate_layout
        from retail_photo_details import parametric_fixture_dimensions

        raw = fixture()
        cabinet = raw['objects'][1]
        cabinet.update(id='display_fridge', category='glass_display_refrigerator',
                       target_dimensions_m=[.9, .65, 1.8])
        raw['objects'] = [cabinet]
        fixture_detail = {
            'object_id': 'display_fridge', 'mode': 'fridge', 'kind': 'beverage', 'levels': 4,
            'frame_color': [.4, .4, .4], 'rail_color': [.2, .2, .2], 'back_panel': True,
            'endcaps': False, 'stock_cell_m': .1, 'top_height_m': 0,
        }
        raw['retail_details'] = {'structures': [], 'fixtures': [fixture_detail], 'floor_tiles': []}
        validate_layout(raw)
        self.assertEqual(parametric_fixture_dimensions(raw, 'display_fridge'), [.9, .65, 1.8])
        cabinet['category'] = 'chest_freezer'
        with self.assertRaisesRegex(ValueError, 'requires a refrigerator category'):
            validate_layout(raw)

    def test_request_requires_appearance_and_legacy_layout_still_validates(self):
        from library_layout import canonicalize_model_layout, schema_for, validate_layout

        raw = fixture()
        raw['retail_details'] = {'structures': [], 'fixtures': [], 'floor_tiles': []}
        validate_layout(raw)
        schema = schema_for(raw['views'], raw['scene_id'], retail_details=True)
        retail = schema['properties']['retail_details']
        self.assertIn('appearance', retail['required'])
        self.assertIn('stock_observations', retail['required'])
        raw['retail_details']['appearance'] = {
            'visible_strip_lights': [], 'glass_lid_freezers': [],
            'metal_floor': [{'finish': 'tread_plate', 'base_color': [.23, .24, .25], 'roughness': .3}],
        }
        normalized, _ = canonicalize_model_layout(raw)
        self.assertEqual(normalized, raw)
        validate_layout(normalized)
        raw['retail_details']['appearance']['metal_floor'][0]['roughness'] = .01
        with self.assertRaisesRegex(ValueError, 'roughness'):
            validate_layout(raw)

    def test_stock_readings_only_bind_to_visible_decks_of_known_fixtures(self):
        raw = fixture()
        shelf = raw['objects'][0]
        shelf.update(id='snacks', category='shelf', target_dimensions_m=[1.5,.6,1.8],
                     support_id='floor', clearance_m=0)
        raw['objects'] = [shelf]
        view_id = raw['views'][0]['id']
        fixture_detail = dict(object_id='snacks',mode='shelf',kind='snack',levels=4,
                              frame_color=[.4,.4,.4],rail_color=[.2,.2,.2],back_panel=True,
                              endcaps=False,stock_cell_m=.1,top_height_m=0)
        observed = dict(tier=1,view_id=view_id,facings=18,coverage_pct=92,depth_rows=-1)
        empty = dict(observed,tier=3,facings=0,coverage_pct=0,depth_rows=-1)
        raw['retail_details'] = {
            'structures': [], 'fixtures': [fixture_detail], 'floor_tiles': [],
            'stock_observations': [
                {'object_id':'snacks','tiers':[observed,empty,dict(observed,tier=4),
                    dict(observed,tier=2,view_id='missing'),dict(observed,tier=0,facings=0)]},
                {'object_id':'unknown','tiers':[observed]},
            ],
        }
        normalized, changes = layout.canonicalize_model_layout(raw)
        layout.validate_layout(normalized)
        self.assertEqual(normalized['retail_details']['stock_observations'],
                         [{'object_id':'snacks','tiers':[observed,empty]}])
        self.assertEqual(len(changes),4)

    def test_low_unused_fallback_energy_is_normalized_only_with_explicit_lights(self):
        raw = fixture()
        raw['lighting']['energy'] = 0
        without_lights, _ = layout.canonicalize_model_layout(raw)
        with self.assertRaisesRegex(ValueError, 'energy'):
            layout.validate_layout(without_lights)
        raw['lights'] = [dict(id='ceiling_strip', type='AREA', position=[0,3,2.9],
                              target=[0,3,0], color=[1,1,1], energy=180,
                              size=1.2,size_y=.12,shape='RECTANGLE',spread_degrees=110)]
        normalized, changes = layout.canonicalize_model_layout(raw)
        layout.validate_layout(normalized)
        self.assertEqual(normalized['lighting']['energy'],50)
        self.assertEqual(normalized['lights'],raw['lights'])
        self.assertEqual(changes[0]['field'],'lighting.energy')

    def test_near_support_offsets_are_bounded_before_physical_validation(self):
        raw = fixture()
        raw['objects'][0]['clearance_m'] = .12
        raw['objects'][1]['clearance_m'] = .20
        layout_data, changes = layout.canonicalize_model_layout(raw)
        layout.validate_layout(layout_data)
        self.assertEqual([o['clearance_m'] for o in layout_data['objects']],[.05,0])
        self.assertEqual(len(changes),2)
        raw['objects'][0]['clearance_m'] = .40
        invalid, _ = layout.canonicalize_model_layout(raw)
        with self.assertRaisesRegex(ValueError, 'clearance_m'):
            layout.validate_layout(invalid)


def response_catalog_fixture():
    """The request schema admits library categories only; this library admits all of fixture()."""
    catalog = catalog_fixture()
    catalog['assets'].append({'asset_id': 'secret_asset_remote', 'category': 'remote_control',
                              'status': 'approved', 'placement': 'table',
                              'dimensions_import_units': [.05, .18, .02], 'meters_per_unit': 1,
                              'model_file': 'private/model_remote.glb', 'support_surfaces': []})
    return catalog


class LibraryLayoutTests(unittest.TestCase):
    def test_unbound_case_stack_resolves_to_stable_catalog_carton_supports(self):
        raw = fixture()
        raw['objects'][0].update(support_id='floor', clearance_m=0)
        raw['objects'][1].update(id='cases', category='stacked_beverage_cases',
                                 target_dimensions_m=[.52,.96,.87])
        expanded, changes = layout.expand_beverage_case_stacks(raw)
        layout.validate_layout(expanded)
        cartons = {x['id']: x for x in expanded['objects'] if x['category'] == 'beverage_carton'}
        self.assertEqual(len(cartons), 6)
        self.assertEqual(len([x for x in cartons.values() if x['support_id'] == 'floor']), 2)
        for carton in cartons.values():
            if carton['support_id'] != 'floor':
                self.assertEqual(cartons[carton['support_id']]['xy'], carton['xy'])
        self.assertEqual(changes[0]['id'], 'cases')
        self.assertEqual(raw['objects'][1]['category'], 'stacked_beverage_cases')
        raw['objects'][0]['support_id'] = 'cases'
        self.assertEqual(layout.expand_beverage_case_stacks(raw), (raw, []))

    def test_identical_photo_column_keeps_the_asset_but_conflicting_positions_fail(self):
        raw = fixture()
        raw['objects'].append({'id': 'pillar', 'category': 'structural_column', 'xy': [-1, 3],
            'target_dimensions_m': [.4, .3, 3], 'rotation_z_deg': 0, 'support_id': 'floor', 'clearance_m': 0})
        pillar = {'id': 'pillar', 'role': 'column', 'center_m': [-1, 3, 1.5],
            'size_m': [.4, .3, 3], 'rotation_z_deg': 0, 'color': [.8, .8, .8]}
        raw['retail_details'] = {'structures': [pillar], 'fixtures': [], 'floor_tiles': []}
        normalized, changes = layout.canonicalize_model_layout(raw)
        layout.validate_layout(normalized)
        self.assertEqual(normalized['objects'], raw['objects'])
        self.assertEqual(normalized['retail_details']['structures'], [])
        self.assertEqual(raw['retail_details']['structures'], [pillar])
        self.assertEqual([change['object_id'] for change in changes], ['pillar'])
        pillar['center_m'][0] = -.9
        normalized, changes = layout.canonicalize_model_layout(raw)
        self.assertEqual(changes, [])
        with self.assertRaisesRegex(ValueError, 'Duplicate photo structure: pillar'):
            layout.validate_layout(normalized)

    def test_model_evidence_is_not_changed_to_clear_a_camera_or_exposure_guess(self):
        from make_v2_examples import area
        raw=fixture()
        raw['scene_type']='shop'
        raw['exposure']=.8
        raw['lights']=[area('main',[0,3,2.8],[0,3,0],900)]
        raw['views'][0]['camera']['position']=[0,-1.8,5.6]
        raw['views'][0]['camera']['target']=[0,3,1]
        layout.validate_layout(raw)
        normalized,changes=layout.canonicalize_model_layout(raw)
        self.assertEqual(normalized,raw)
        self.assertEqual(changes,[])

    def test_display_stand_uses_its_native_geometry_when_given_shelf_detail(self):
        raw = fixture()
        stand = raw['objects'][1]
        stand['category'] = 'display_stand'
        detail = {'object_id': stand['id'], 'mode': 'shelf', 'kind': 'gift', 'levels': 3,
                  'frame_color': [.7,.7,.7], 'rail_color': [.5,.5,.5],
                  'back_panel': False, 'endcaps': False, 'stock_cell_m': .12, 'top_height_m': .10}
        raw['retail_details'] = {'structures': [], 'fixtures': [detail], 'floor_tiles': []}
        normalized, changes = layout.canonicalize_model_layout(raw)
        layout.validate_layout(normalized)
        self.assertEqual(normalized['objects'], raw['objects'])
        self.assertEqual(normalized['retail_details']['fixtures'][0]['mode'], 'preserve')
        self.assertEqual(raw['retail_details']['fixtures'][0]['mode'], 'shelf')
        self.assertEqual([row['object_id'] for row in changes], [stand['id']])

    def test_expand_is_immutable_and_resolves_out_of_order_graph_provisionally(self):
        raw = fixture()
        before = copy.deepcopy(raw)
        result = layout.expand_response(raw)
        validate(result)
        self.assertEqual(raw, before)
        objects = result['shared_scene']['base_scene']['objects']
        self.assertEqual(objects[0]['position'], [0, 3, .751])
        self.assertEqual(objects[1]['position'], [0, 3, 0])
        self.assertEqual([obj['category'] for obj in objects], ['box', 'box'])
        self.assertEqual(result['shared_scene']['lights'], [])
        self.assertFalse(result['shared_scene']['render']['replace_base_lights'])

    def test_scene_and_views_bound_to_trusted_identity(self):
        raw = fixture()
        views = [{'id': 'view_01', 'source_image': '/tmp/a.png', 'width': 1, 'height': 1}]
        layout.validate_layout(raw, views, 'room')
        with self.assertRaisesRegex(ValueError, 'scene identity'):
            layout.validate_layout(raw, views, 'another_room')
        for key, value in [('id', 'other'), ('width', 2), ('height', 2), ('source_image', 'a.png')]:
            wrong = copy.deepcopy(raw)
            wrong['views'][0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                layout.validate_layout(wrong, views, 'room')

    def test_multiview_reordering_fails_even_with_valid_ids(self):
        raw = fixture()
        second = copy.deepcopy(raw['views'][0])
        second.update(id='view_02', source_image='input:view_02')
        raw['views'].append(second)
        expected = copy.deepcopy(raw['views'])
        raw['views'].reverse()
        with self.assertRaisesRegex(ValueError, 'view order'):
            layout.validate_layout(raw, expected)

    def test_graph_missing_cycle_self_duplicate_and_reserved_id_fail(self):
        for case in ('missing', 'cycle', 'self', 'duplicate', 'reserved', 'path'):
            raw = fixture()
            if case == 'missing': raw['objects'][0]['support_id'] = 'absent'
            elif case == 'cycle': raw['objects'][1]['support_id'] = 'remote'
            elif case == 'self': raw['objects'][0]['support_id'] = 'remote'
            elif case == 'duplicate': raw['objects'][1]['id'] = 'remote'
            elif case == 'reserved': raw['objects'][1]['id'] = 'floor'
            else: raw['objects'][0]['id'] = '../remote'
            with self.subTest(case=case), self.assertRaises(ValueError):
                layout.validate_layout(raw)

    def test_floor_omission_and_floating_floor_declaration_fail(self):
        for omitted, clearance in [(['floor'], 0), ([], .01)]:
            raw = fixture()
            raw['architecture']['omit_surfaces'] = omitted
            raw['objects'][1]['clearance_m'] = clearance
            with self.assertRaises(ValueError):
                layout.validate_layout(raw)

    def test_empty_extra_nonfinite_and_bad_categories_rejected(self):
        for case in ('empty', 'extra', 'nan', 'category'):
            raw = fixture()
            if case == 'empty': raw['objects'] = []
            elif case == 'extra': raw['objects'][0]['asset_id'] = 'guessed'
            elif case == 'nan': raw['objects'][0]['target_dimensions_m'][0] = float('nan')
            else: raw['objects'][0]['category'] = 'remote control'
            with self.subTest(case=case), self.assertRaises(ValueError):
                layout.validate_layout(raw)

    def test_unknown_library_category_can_be_reported_as_gap(self):
        raw = fixture()
        raw['objects'][0]['category'] = 'rare_lab_instrument'
        self.assertIs(layout.validate_layout(raw), raw)

    def test_context_is_category_bounded_not_asset_inventory(self):
        small = layout.catalog_context(catalog_fixture(1))
        large = layout.catalog_context(catalog_fixture(10000))
        encoded = json.dumps(large)
        self.assertEqual(large['categories'][0]['count'], 10000)
        self.assertEqual(large['categories'][0]['dimension_min_m'], [1.5, .8, .75])
        self.assertLess(len(encoded), len(json.dumps(small)) + 20)
        for forbidden in ('secret_asset_', 'private/', 'not-sent-to-model', 'model_file'):
            self.assertNotIn(forbidden, encoded)

    def test_context_category_overflow_and_bad_scale_fail_explicitly(self):
        cat = catalog_fixture(2)
        cat['assets'][1]['category'] = 'chair'
        with self.assertRaisesRegex(ValueError, 'exceeds prompt limit'):
            layout.catalog_context(cat, max_categories=1)
        cat['assets'][1]['meters_per_unit'] = None
        with self.assertRaisesRegex(ValueError, 'metric dimensions'):
            layout.catalog_context(cat)
        self.assertEqual(len(layout.catalog_context({'assets': [{**cat['assets'][0], 'status': 'draft'},
            {**cat['assets'][0], 'status': 'approved'}]})['categories']), 1)

    def test_pinned_context_scans_once_preserves_limits_and_returns_independent_values(self):
        data = catalog_fixture(2)
        data['assets'][1]['category'] = 'chair'
        catalog = SimpleNamespace(assets={a['asset_id']: a for a in data['assets']},
            _batch_catalog_sha256='immutable-batch', _snapshot_file_hashes={},
            _snapshot_lock=threading.RLock())
        with patch.object(layout, '_catalog_context', wraps=layout._catalog_context) as summarize:
            with self.assertRaisesRegex(ValueError, 'exceeds prompt limit'):
                layout.catalog_context(catalog, max_categories=1)
            first = layout.catalog_context(catalog)
            first['categories'][0]['count'] = 999
            second = layout.catalog_context(catalog, max_categories=2)
            self.assertEqual(second['categories'][0]['count'], 1)
            self.assertEqual(summarize.call_count, 1)

    def test_unpinned_dictionary_context_tracks_mutations(self):
        catalog = catalog_fixture()
        self.assertEqual(layout.catalog_context(catalog)['categories'][0]['category'], 'table')
        catalog['assets'][0]['category'] = 'chair'
        self.assertEqual(layout.catalog_context(catalog)['categories'][0]['category'], 'chair')


class LibraryLayoutAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = FixtureServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()
        self.image = self.directory / 'photo.png'
        self.image.write_bytes(PNG)
        self.views = [{'id': 'view_01', 'source_image': str(self.image), 'width': 1, 'height': 1}]
        self.raw = fixture()
        self.output = self.directory / 'initial_bundle.json'
        self.catalog = response_catalog_fixture()
        self.model = {'provider': 'openai_chat', 'model': 'library-fixture',
                      'base_url': f'http://127.0.0.1:{self.server.server_port}/v1',
                      'api_key_env': '', 'max_retries': 0, 'max_output_tokens': 12288,
                      'reasoning_effort': 'low'}
        self.server.requests, self.server.responses = [], []

    def queue(self):
        self.server.responses.append((200, {}, chat(json.dumps(self.raw))))

    def analyze(self, **kwargs):
        return layout.analyze('room', self.views, self.output, self.catalog,
                              model_config=self.model, **kwargs)

    def test_one_request_saves_original_raw_layout_and_committed_provenance(self):
        self.queue()
        result = self.analyze()
        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual(read_json(self.output.with_suffix('.raw.json')), self.raw)
        self.assertEqual(read_json(self.directory / 'initial_layout.json'), self.raw)
        self.assertEqual(read_json(self.output), result)
        self.assertEqual(result['views'][0]['source_image'], str(self.image))
        prov = read_json(self.directory / 'analysis_provenance.json')
        self.assertEqual(prov['bundle_sha256'], file_sha256(self.output))
        self.assertEqual(prov['layout_sha256'], file_sha256(self.directory / 'initial_layout.json'))
        self.assertEqual(prov['reasoning_effort'], 'low')
        prompt = self.output.with_suffix('.prompt.txt').read_text()
        self.assertIn('LIBRARY CATEGORY HINTS', prompt)
        self.assertNotIn('secret_asset_', prompt)
        self.assertNotIn('/not-sent-to-model', prompt)

    def test_initial_analysis_requests_and_commits_camera_anchors_when_enabled(self):
        self.raw['camera_anchors'] = [{
            'view_id': 'view_01', 'object_id': 'table', 'corner': 'top_center',
            'image_xy': [.5, .5], 'confidence': .9,
        }]
        self.queue()
        self.analyze(camera_anchors=True)
        prompt = self.output.with_suffix('.prompt.txt').read_text()
        self.assertIn('CAMERA LANDMARKS', prompt)
        self.assertTrue(read_json(self.directory / 'analysis_provenance.json')['camera_anchors_requested'])

    def test_photo_geometry_does_not_block_first_api_request_or_repost(self):
        from photo_geometry import DEFAULTS
        report = {'status': 'needs_review', 'camera_priors': [], 'registered_views': []}
        geometry = (report, {'sha256': 'geometry-evidence'}, DEFAULTS)
        self.queue()
        first = self.analyze(photo_geometry=geometry)
        with patch.object(model_api, '_request', side_effect=AssertionError('No second POST')):
            self.assertEqual(first, self.analyze(photo_geometry=geometry))
        self.assertEqual(len(self.server.requests), 1)
        self.assertIn('geometry-evidence', self.output.with_suffix('.prompt.txt').read_text())

    def test_semantic_failure_preserves_response_and_resume_never_reposts(self):
        self.raw['objects'][0]['support_id'] = 'missing'
        self.queue()
        before = None
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, 'Unknown support_id'):
                self.analyze()
            self.assertEqual(len(self.server.requests), 1)
            self.assertFalse((self.directory / 'analysis_provenance.json').exists())
            current = {s: self.output.with_suffix(s).read_bytes()
                       for s in ('.raw.json', '.api.json', '.prompt.txt')}
            if before is not None: self.assertEqual(current, before)
            before = current

    def test_commit_interruption_recovers_transport_without_another_request(self):
        self.queue()
        write = layout.atomic_json
        def interrupt(path, data):
            if Path(path).name == 'analysis_provenance.json':
                raise OSError('synthetic interruption')
            return write(path, data)
        with patch.object(layout, 'atomic_json', side_effect=interrupt):
            with self.assertRaisesRegex(OSError, 'synthetic interruption'):
                self.analyze()
        before = {s: self.output.with_suffix(s).read_bytes()
                  for s in ('.raw.json', '.api.json', '.prompt.txt')}
        with patch.object(model_api, '_request', side_effect=AssertionError('No second POST')):
            self.analyze()
        self.assertEqual(len(self.server.requests), 1)
        for suffix, contents in before.items():
            self.assertEqual(self.output.with_suffix(suffix).read_bytes(), contents)
        prov = read_json(self.directory / 'analysis_provenance.json')
        self.assertEqual(prov['raw_model_response_cache']['method'], 'same_stage_completed_api_response')

    def test_changed_catalog_context_blocks_paid_replay(self):
        self.queue(); self.analyze()
        self.catalog['assets'][0]['dimensions_import_units'][0] = 2
        with patch.object(model_api, '_request', side_effect=AssertionError('No second POST')):
            with self.assertRaisesRegex(ValueError, 'cannot be safely reused'):
                self.analyze()

    def test_cross_batch_replay_verifies_original_transport_before_using_response(self):
        root = self.directory / 'cache'
        path = root / 'room'
        path.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'matching completed API response'):
            self.analyze(raw_cache=root)
        self.assertEqual(self.server.requests, [])
        self.queue()
        original = self.analyze()
        for suffix in ('.prompt.txt', '.raw.json', '.api.json'):
            target = self.output.with_suffix(suffix)
            target.rename(path / target.name)
        self.output.unlink()
        with patch.object(model_api, '_request', side_effect=AssertionError('No second POST')):
            self.assertEqual(self.analyze(raw_cache=root), original)
            source_raw = path / self.output.with_suffix('.raw.json').name
            source_raw.write_bytes(source_raw.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'cannot be safely reused'):
                self.analyze(raw_cache=root)
        self.assertEqual(len(self.server.requests), 1)

    def test_request_schema_admits_only_library_categories(self):
        self.queue()
        self.analyze()
        sent = self.server.requests[0]['body']['response_format']['json_schema']['schema']
        rule = sent['properties']['objects']['items']['properties']['category']
        self.assertEqual(rule['enum'], ['remote_control', 'table'])
        self.assertEqual(rule['enum'], [row['category'] for row in
                                        layout.catalog_context(self.catalog)['categories']])
        self.assertNotIn('enum', layout.SCHEMA['properties']['objects']['items']['properties']['category'])

    def test_response_with_category_outside_the_library_is_rejected(self):
        diagnostic = {'path': ['objects', 0, 'category'], 'constraint': 'enum'}
        self.raw['objects'][0]['category'] = 'rare_lab_instrument'
        self.queue()
        with self.assertRaises(model_api.ModelAPIError) as caught:
            self.analyze()
        self.assertEqual(caught.exception.code, 'schema_mismatch')
        self.assertEqual(caught.exception.schema_validation, diagnostic)
        self.assertEqual(read_json(self.output.with_suffix('.api.json'))['schema_validation'], diagnostic)
        self.assertFalse(self.output.exists())
        self.assertFalse((self.directory / 'analysis_provenance.json').exists())
        with patch.object(model_api, '_request', side_effect=AssertionError('No second POST')):
            with self.assertRaisesRegex(ValueError, 'cannot be safely resumed'):
                self.analyze()
        self.assertEqual(len(self.server.requests), 1)

    def test_selection_patch_schema_admits_only_library_categories(self):
        bundle = vision.normalize_response(layout.expand_response(self.raw), self.views, 'room')[0]
        report = {'asset_selection_failure': {'errors': [
            {'code': 'no_verified_support_surface', 'object_id': 'remote', 'support_id': 'table'}]}}
        catalog = SimpleNamespace(assets={a['asset_id']: a for a in self.catalog['assets']})
        updated = {**self.raw['objects'][0], 'xy': [.1, 3]}
        for name, update, accepted in (('kept', updated, True),
                                       ('relabeled', {**updated, 'category': 'rare_lab_instrument'}, False)):
            directory = self.directory / name
            self.server.responses.append((200, {}, chat(json.dumps(
                {'object_updates': [update], 'structure_updates': [], 'fixture_updates': [], 'reason': 'contact'}))))
            with self.subTest(update=name):
                if accepted:
                    _, revised = library_repair.repair(self.raw, bundle, directory, report, catalog,
                                                       self.model, phase='selection')
                    self.assertEqual(revised['objects'][0]['xy'], [.1, 3])
                else:
                    with self.assertRaises(model_api.ModelAPIError) as caught:
                        library_repair.repair(self.raw, bundle, directory, report, catalog,
                                              self.model, phase='selection')
                    self.assertEqual(caught.exception.schema_validation,
                                     {'path': ['object_updates', 0, 'category'], 'constraint': 'enum'})
                    self.assertEqual(sorted(p.name for p in directory.iterdir()),
                                     ['library_selection_response.api.json', 'library_selection_response.prompt.txt'])
                sent = self.server.requests[-1]['body']['response_format']['json_schema']['schema']
                rule = sent['properties']['object_updates']['items']['properties']
                self.assertEqual(rule['category']['enum'], ['remote_control', 'table'])
                self.assertEqual(rule['id']['enum'], ['remote', 'table'])


if __name__ == '__main__':
    unittest.main()
