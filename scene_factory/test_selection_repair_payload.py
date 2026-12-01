"""Selection repair sends the failure once, limited to what the patch may change."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from batch import atomic_json, file_sha256, read_json
import library_layout
import library_repair
from test_library_layout import fixture
import vision_multiview as vision


CONFIG = {'provider': 'openai_chat', 'model': 'fixture', 'base_url': 'http://127.0.0.1:1/v1', 'api_key_env': ''}
GEOMETRY = ({'status': 'unusable'}, {'sha256': '0' * 64},
            {'use_camera_priors': False, 'use_layout_evidence': False, 'min_registered_views': 3})
LIBRARY_CATEGORIES = ['can', 'desk', 'monitor', 'pallet', 'shelf', 'table', 'tray']


def data(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sent_payload(prompt):
    return json.JSONDecoder().raw_decode(prompt.split('\nDATA:\n', 1)[1])[0]


def item(identifier, category, support, xy, size):
    return {'id': identifier, 'category': category, 'xy': list(xy), 'target_dimensions_m': list(size),
            'rotation_z_deg': 0, 'support_id': support, 'clearance_m': 0 if support == 'floor' else .001}


def layout_fixture():
    """pallet > shelf > can_a > cap, a sibling can_b on the shelf, and an unrelated desk > monitor."""
    raw = fixture()
    raw['objects'] = [item('pallet', 'pallet', 'floor', (0, 3), (2, 2, .125)),
                      item('shelf', 'shelf', 'pallet', (0, 3), (2, 2, 1.5)),
                      item('can_a', 'can', 'shelf', (-.5, 3), (.1, .1, .25)),
                      item('can_b', 'can', 'shelf', (.5, 3), (.1, .1, .25)),
                      item('cap', 'cap', 'can_a', (-.5, 3), (.02, .02, .01)),
                      item('desk', 'desk', 'floor', (2, 4.5), (1.5, .8, .75)),
                      item('monitor', 'monitor', 'desk', (2, 4.5), (.5, .2, .25))]
    raw['retail_details'] = {'structures': [{'id': 'pillar', 'role': 'column', 'center_m': [-2, 3, 1.5],
                                             'size_m': [.4, .3, 3], 'rotation_z_deg': 0, 'color': [.8, .8, .8]}],
                             'fixtures': [], 'floor_tiles': []}
    return raw


def catalog_fixture():
    """Two placements of `can`; `tray` is named by an error but unused by the layout."""
    rows = [('pallet_0', 'pallet', 'floor', (2, 2, .125), []),
            ('shelf_0', 'shelf', 'floor', (2, 2, 1.5),
             [{'id': 'top', 'z': 1.5, 'polygon_xy': [[-1, -1], [1, -1], [1, 1], [-1, 1]]}]),
            ('can_floor', 'can', 'floor', (.1, .1, .25), []),
            ('can_table', 'can', 'tabletop', (.06, .06, .125), []),
            ('desk_0', 'desk', 'floor', (1.5, .8, .75), []),
            ('monitor_0', 'monitor', 'tabletop', (.5, .2, .25), []),
            ('tray_small', 'tray', 'floor', (.2, .1, .05), []),
            ('tray_large', 'tray', 'floor', (.4, .3, .1), []),
            ('unrelated', 'table', 'floor', (1.5, .8, .75), [])]
    return SimpleNamespace(assets={r[0]: {'asset_id': r[0], 'category': r[1], 'status': 'approved',
        'placement': r[2], 'dimensions_import_units': list(r[3]), 'meters_per_unit': 1,
        'support_surfaces': copy.deepcopy(r[4])} for r in rows})


def failure_fixture():
    """Measured records of six objects; `cap` has none because no asset fits it."""
    def record(category, support, asset, position, dimensions):
        return {'asset_id': asset, 'category': category, 'status': 'selected', 'support_id': support,
                'position_m': list(position), 'dimensions_m': list(dimensions), 'uniform_scale': 1.0}
    objects = {identifier: record(*values) for identifier, values in {
        'pallet': ('pallet', 'floor', 'pallet_0', (0, 3, 0), (2, 2, .125)),
        'shelf': ('shelf', 'pallet', 'shelf_0', (0, 3, .125), (2, 2, 1.5)),
        'can_a': ('can', 'shelf', 'can_floor', (-.5, 3, 1.625), (.1, .1, .25)),
        'can_b': ('can', 'shelf', 'can_floor', (.5, 3, 1.625), (.1, .1, .25)),
        'desk': ('desk', 'floor', 'desk_0', (2, 4.5, 0), (1.5, .8, .75)),
        'monitor': ('monitor', 'desk', 'monitor_0', (2, 4.5, .75), (.5, .2, .25))}.items()}
    return {'schema_version': 'library_selection_v1', 'status': 'blocked', 'catalog_sha256': 'f' * 64,
            'settling': {'moved_objects': 0}, 'objects': objects, 'errors': [
                {'code': 'asset_bounds_overlap', 'object_ids': ['can_a', 'can_b'], 'penetration_m': .04},
                {'code': 'no_verified_support_surface', 'object_id': 'can_b', 'support_id': 'shelf'},
                {'code': 'missing_compatible_asset', 'object_id': 'cap', 'category': 'tray'}]}


def report_fixture():
    return {'asset_selection_failure': failure_fixture()}


def generic_payload(raw, report, catalog, photo_geometry):
    """The phase-neutral payload repair() assembles for every phase, evidence files included."""
    context = library_layout.catalog_context(catalog)
    return {'phase': 'selection', 'image_pairs': [{'view_id': 'view_01', 'original_image_number': 1}],
            'layout': raw, 'assessment': {k: v for k, v in report.items() if k != 'revised_bundle'},
            'library_categories': library_layout.compact_category_context(context) if photo_geometry else context,
            'trusted_views': vision._model_views([{**raw['views'][0], 'source_image': '/not-sent/photo.png'}]),
            'asset_selection.json': copy.deepcopy(report['asset_selection_failure'])}


def narrow(photo_geometry=None, raw=None, report=None):
    raw, report, catalog = raw or layout_fixture(), report or report_fixture(), catalog_fixture()
    generic = generic_payload(raw, report, catalog, photo_geometry)
    payload = library_repair.selection_repair_payload(generic, raw, report, catalog, photo_geometry)
    return payload, generic


class SelectionRepairPayloadTests(unittest.TestCase):
    def test_selection_report_is_sent_once(self):
        payload, generic = narrow()
        self.assertNotIn('asset_selection.json', payload)
        self.assertEqual(data(generic).count('"asset_id":"shelf_0"'), 2)
        self.assertEqual(data(payload).count('"asset_id":"shelf_0"'), 1)
        self.assertEqual(sorted(payload['assessment']['asset_selection_failure']), ['errors', 'objects'])

    def test_only_named_objects_and_their_support_chain_are_sent(self):
        raw, report = layout_fixture(), report_fixture()
        payload = narrow(raw=raw, report=report)[0]['assessment']['asset_selection_failure']['objects']
        self.assertEqual(sorted(payload), ['can_a', 'can_b', 'pallet', 'shelf'])   # named cap has no record
        self.assertEqual(payload['shelf'], report['asset_selection_failure']['objects']['shelf'])
        _, editable, _ = library_repair.selection_patch_contract(raw, report)
        self.assertEqual(sorted(editable), ['can_a', 'can_b', 'cap', 'pallet', 'shelf'])
        # Nothing the patch may change loses its measured record.
        self.assertEqual(set(editable) & set(report['asset_selection_failure']['objects']), set(payload))

    def test_error_support_ids_and_descendants_bring_their_records(self):
        raw = layout_fixture()
        for error, expected in (({'code': 'asset_outside_room', 'object_id': 'desk'}, ['desk', 'monitor']),
                               ({'code': 'no_verified_support_surface', 'object_id': 'can_b', 'support_id': 'desk'},
                                ['can_a', 'can_b', 'desk', 'monitor', 'pallet', 'shelf'])):
            with self.subTest(error=error):
                report = {'asset_selection_failure': {**failure_fixture(), 'errors': [error]}}
                sent = narrow(raw=raw, report=report)[0]['assessment']['asset_selection_failure']['objects']
                self.assertEqual(sorted(sent), expected)   # monitor is only a descendant; desk only the error's support

    def test_every_error_is_sent_whole_and_other_assessments_are_kept(self):
        report = {**report_fixture(), 'blocking_preflight': {'blocking': ['bounds']}}
        payload = narrow(report=report)[0]['assessment']
        self.assertEqual(payload['asset_selection_failure']['errors'], report['asset_selection_failure']['errors'])
        self.assertEqual(payload['blocking_preflight'], {'blocking': ['bounds']})

    def test_category_rows_shrink_to_editable_objects_and_error_categories(self):
        context = library_layout.catalog_context(catalog_fixture())
        self.assertEqual([row['category'] for row in context['categories']], LIBRARY_CATEGORIES)
        for geometry in (object(), None):
            with self.subTest(compact=bool(geometry)):
                payload, generic = narrow(geometry)
                table = payload['library_categories']
                key = 0 if geometry else 'category'
                self.assertEqual(sorted(row[key] for row in table['categories']), ['can', 'pallet', 'shelf', 'tray'])
                self.assertEqual({k: v for k, v in table.items() if k != 'categories'},
                                 {k: v for k, v in generic['library_categories'].items() if k != 'categories'})
                self.assertEqual(table['categories'], [row for row in generic['library_categories']['categories']
                                                       if row[key] in ('can', 'pallet', 'shelf', 'tray')])

    def test_layout_neighbours_and_measured_evidence_stay_whole(self):
        payload, generic = narrow(object())
        for key in ('phase', 'image_pairs', 'trusted_views', 'layout'):
            self.assertEqual(payload[key], generic[key])
        self.assertEqual([row[0] for row in payload['measured_world_aabbs']['rows']],
                         ['pallet', 'shelf', 'can_a', 'can_b', 'desk', 'monitor'])   # unrelated ones too
        self.assertEqual(payload['measured_world_aabbs']['rows'][4], ['desk', [1.25, 4.1, 0], [2.75, 4.9, .75]])
        self.assertEqual(payload['fixed_structure_bounds'],
                         [{'id': 'pillar', 'center_m': [-2, 3, 1.5], 'size_m': [.4, .3, 3], 'rotation_z_deg': 0}])
        self.assertEqual(payload['measured_support_surfaces'], {'shelf': [{
            'surface_id': 'top', 'height_world_m': 1.625, 'polygon_world_xy_m': [[-1, 2], [1, 2], [1, 4], [-1, 4]]}]})
        self.assertEqual(payload['failed_category_measured_shapes'], {'tray': [
            {'placement': 'floor', 'dimensions_m': [.2, .1, .05]},
            {'placement': 'floor', 'dimensions_m': [.4, .3, .1]}]})

    def test_without_failures_no_neighbour_map_is_added(self):
        report = {'asset_selection_failure': {'errors': [], 'objects': failure_fixture()['objects']}}
        payload = narrow(object(), report=report)[0]
        self.assertNotIn('measured_world_aabbs', payload)
        self.assertNotIn('fixed_structure_bounds', payload)
        self.assertEqual((payload['failed_category_measured_shapes'], payload['measured_support_surfaces'], payload['library_categories']['categories']), ({}, {}, []))

    def test_inputs_and_other_evidence_are_left_alone(self):
        raw, report, catalog = layout_fixture(), report_fixture(), catalog_fixture()
        generic = generic_payload(raw, report, catalog, object())
        generic['candidate_feedback.json'] = {'issues': [{'severity': 'major'}]}
        before = copy.deepcopy((raw, report, generic, catalog.assets, library_layout.catalog_context(catalog)))
        payload = library_repair.selection_repair_payload(generic, raw, report, catalog, object())
        self.assertEqual((raw, report, generic, catalog.assets, library_layout.catalog_context(catalog)), before)
        self.assertEqual(payload['candidate_feedback.json'], {'issues': [{'severity': 'major'}]})


class Captured(Exception):
    def __init__(self, prompt):
        self.prompt = prompt


def stop(prompt, *args):
    raise Captured(prompt)


def scene(root):
    """One photo with its render and camera annotation, plus the failure saved as evidence."""
    image = root / 'photo.png'
    Image.new('RGB', (8, 6), (40, 120, 200)).save(image)
    Image.new('RGB', (8, 6), (90, 90, 90)).save(root / 'rgb_view_01.png')
    atomic_json(root / 'annotations_view_01.json', {'view_id': 'view_01', 'camera': {
        'position': [0, .5, 1.6], 'target': [0, 4, 1.2], 'lens_mm': 24, 'roll_degrees': 0}})
    atomic_json(root / 'asset_selection.json', failure_fixture())
    raw = layout_fixture()
    raw['views'][0].update(width=8, height=6)
    views = [{**raw['views'][0], 'source_image': str(image)}]
    bundle = vision.normalize_response(library_layout.expand_response(raw), views, 'room')[0]
    return raw, bundle, image


class RepairRequestTests(unittest.TestCase):
    def sent(self, phase, **options):
        """The DATA payload of the request repair() would send; the transport is stopped before anything is written."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); raw, bundle, image = scene(root)
            report = {'failure': 'bounds', **({'revised_bundle': bundle} if phase == 'visual' else {})}
            with patch.object(vision, '_analysis_request', side_effect=stop):
                with self.assertRaises(Captured) as caught:
                    library_repair.repair(raw, bundle, root, report, catalog_fixture(), CONFIG, phase=phase, **options)
            return sent_payload(caught.exception.prompt)

    def test_visual_and_technical_payloads_keep_their_previous_bytes(self):
        # sha256 of the DATA JSON from library_repair.py 9f7197e35159, before the selection payload was narrowed.
        for phase, options, expected in (
                ('visual', {}, '8603cc79c2cab0609ae5832f27720f360345347676905e499666ac140b91aaa9'),
                ('technical', {}, '83b1da8cbd74f419a817555376226cb6c6eb6eacf6eb19c2aa0d370e9e7bb549'),
                ('technical', {'photo_geometry': GEOMETRY},
                 '07631bc615a198f76b901a0909cabbf3ea044d011fc4bde06fa639feb811148d')):
            with self.subTest(phase=phase, options=sorted(options)):
                payload = self.sent(phase, **options)
                self.assertEqual(hashlib.sha256(data(payload).encode()).hexdigest(), expected)
                self.assertEqual(payload['asset_selection.json'], failure_fixture())
        self.assertEqual(sorted(self.sent('technical')), ['assessment', 'asset_selection.json', 'image_pairs',
                                                         'layout', 'library_categories', 'phase', 'trusted_views'])
        self.assertEqual(sorted(self.sent('visual')), ['assessment', 'asset_selection.json', 'image_pairs', 'layout',
                                                       'library_categories', 'phase', 'rendered_cameras_by_view',
                                                       'trusted_views'])

    def test_selection_request_is_narrowed_but_bound_to_the_same_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); raw, bundle, image = scene(root)
            report = report_fixture()
            answer = ({'object_updates': [{**raw['objects'][2], 'xy': [-.4, 3]}], 'structure_updates': [],
                       'fixture_updates': [], 'reason': 'clear the neighbouring can'}, {})
            with patch.object(vision, '_analysis_request', return_value=answer) as send:
                _, revised = library_repair.repair(raw, bundle, root, report, catalog_fixture(), CONFIG, phase='selection')
            prompt, images, schema = send.call_args.args[:3]
            payload = sent_payload(prompt)
            self.assertNotIn('asset_selection.json', payload)
            self.assertEqual(sorted(payload['assessment']['asset_selection_failure']['objects']),
                             ['can_a', 'can_b', 'pallet', 'shelf'])
            self.assertEqual(revised['objects'][2]['xy'], [-.4, 3])
            self.assertEqual(images, [{'source_image': str(image.resolve())}])
            self.assertEqual(schema, library_repair.selection_patch_contract(raw, report, LIBRARY_CATEGORIES)[0])
            provenance = read_json(root / 'library_selection_provenance.json')
            self.assertEqual(provenance['evidence_sha256'], {'asset_selection.json': file_sha256(root / 'asset_selection.json')})
            self.assertEqual(provenance['image_sha256'], {'view_01': file_sha256(image)})
            self.assertEqual(provenance['prompt_sha256'], hashlib.sha256(prompt.encode()).hexdigest())


if __name__ == '__main__':
    unittest.main()
