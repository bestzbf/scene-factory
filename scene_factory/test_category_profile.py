"""Category profile contracts: an optional crop of the library that precedes every batch fingerprint."""
import copy
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import batch_multiview as runner
import library_layout as layout
import library_selection
import vision_multiview as vision
from auto_asset_binding import _hash as canonical_hash, normalize_options as selection_options
from asset_catalog import CatalogError, load_catalog
from batch import atomic_json, canonical_bytes, file_sha256, read_json
from factory_config import ASSET_LIBRARY_DEFAULTS, load_category_profile, load_config, normalize_config
import test_batch_multiview as batch_tests
from test_library_layout import fixture as layout_fixture
from test_model_api import FixtureServer, Handler, PNG, chat

UNSET = object()
SHIPPED = Path(__file__).resolve().parent.parent / 'configs/retail/category_profiles/convenience_store.json'
# Categories of the 25 recorded convenience-store layouts that the production library carries.
RECORDED_IN_LIBRARY = '''
air_conditioner ashtray bakery_display bar_table barcode_scanner basket beverage_bottle beverage_can
beverage_can_multipack beverage_carton beverage_multipack bicycle bottle bottled_drink_pack
bottled_soft_drink_pack bottled_water_pack bowl bucket cabinet cardboard_box cardboard_retail_display
cash_register chair checkout_counter checkout_display chest_freezer cleaning_product_container
computer_keyboard computer_monitor computer_mouse confectionery_display_tray countertop_display_rack
countertop_food_warmer countertop_scale countertop_sign countertop_snack_display desk dining_table
display_table drinking_glass flat_panel_checkout_display flat_shipping_carton floor_mat food_steamer
glass_display_counter glass_door_refrigerator heated_display_cabinet heated_food_display
hot_dog_roller_grill instant_noodle_cup keyboard lighter_display merchandise_pegboard_display microwave
office_chair open_display_refrigerator packaged_snack_box packaged_tissue payment_terminal
phone_with_stand plastic_crate plastic_shopping_bag polystyrene_box pos_terminal potted_plant printer
receipt_printer retail_display_table shelf shopping_bag shopping_bag_bundle shopping_basket_stack
shrink_wrapped_can_tray snack_bag stacked_stools stool structural_column table table_fan
tablet_with_stand tin_can tissue_box tobacco_display trash_bin tray umbrella_stand water_jug
wire_display_rack wireless_router'''.split()
# Recorded names without a library category: parametric structures, not catalog assets.
RECORDED_ABSENT = {'double_sided_peg_shelf', 'self_checkout_kiosk', 'stacked_beverage_cases'}
# Categories the retail rules look up by name; each one exists in the production library.
RULE_NAMED = {'shelf', 'wire_display_rack', 'bakery_display', 'glass_display_cabinet', 'glass_door_refrigerator',
              'open_display_refrigerator', 'refrigerator', 'tobacco_display', 'countertop_display_rack',
              'cardboard_retail_display', 'cabinet'}
# name, category, size, placement, material, geometries the material fits (None: an earlier row owns it).
ASSETS = (
    ('chair_01', 'chair', [.5, .6, .9], 'floor', 'mat_chair', ('chair_01', 'chair_02')),
    ('chair_02', 'chair', [.55, .55, .8], 'floor', 'mat_chair', None),
    ('table_01', 'table', [1.2, .8, .75], 'floor', 'mat_table', ('table_01', 'sofa_01')),
    ('sofa_01', 'sofa', [1.8, .9, .8], 'floor', 'mat_sofa', ('sofa_01',)),
    ('remote_01', 'remote_control', [.05, .18, .02], 'table', 'mat_remote', ('remote_01',)),
)


def write_library(root):
    """Write the production-ready ASSETS below ``root``; return the catalog path.

    chair_01/chair_02 share one material; the table material also fits the sofa geometry.
    """
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    materials, assets = {}, []
    for name, category, size, placement, material, fits in ASSETS:
        for suffix in ('model.glb', 'collision.glb', 'manifest.json', 'base.png'):
            (root / f'{name}_{suffix}').write_bytes(f'fixture-{name}-{suffix}'.encode())
        digest = lambda suffix: hashlib.sha256((root / f'{name}_{suffix}').read_bytes()).hexdigest()
        assets.append({'asset_id': name, 'family_id': category, 'geometry_variant_id': name,
            'model_file': f'{name}_model.glb', 'model_format': 'glb', 'hash': digest('model.glb'),
            'dimensions_import_units': size, 'meters_per_unit': 1, 'up_axis': '+Z', 'front_axis': '-Y',
            'symmetric_front': False, 'status': 'approved', 'category': category, 'scope': 'single_prop',
            'placement': placement, 'support_surfaces': [] if category == 'chair' else [{'id': 'top', 'z': size[2]}],
            'anchor': {'type': 'bottom_center', 'point': [0, 0, 0]},
            'placement_rules': {'can_rotate_z': True, 'allow_uniform_scale': True, 'allow_non_uniform_scale': False},
            'quality': {'production_ready': True, 'complete_for_floor_placement': True},
            'collision_file': f'{name}_collision.glb', 'collision_hash': digest('collision.glb'),
            'material_variant_ids': [material], 'manifest_file': f'{name}_manifest.json',
            'audit_provenance': {'manifest_gate': True, 'manifest_sha256': digest('manifest.json')}})
        if fits:
            materials[material] = {'material_variant_id': material, 'compatible_geometry_ids': list(fits),
                'normal_convention': 'OpenGL_Y+', 'maps': {} if category == 'remote_control' else {'base_color': {
                    'path': f'{name}_base.png', 'color_space': 'sRGB', 'hash': digest('base.png')}},
                'audit_provenance': {'manifest_sha256': digest('manifest.json')}}
    path = root / 'catalog.json'
    atomic_json(path, {'schema_version': 'asset_catalog_v1', 'root': str(root), 'admission_policy': {'fixture': True},
                       'assets': assets, 'material_variants': materials})
    return path


def config(asset_library):
    return {'schema_version': 1, 'models': {'analysis': {
        'provider': 'openai_chat', 'base_url': 'https://models.example.test/v1', 'model': 'offline-fixture',
        'api_key_env': 'SCENE_TEST_UNUSED_KEY'}}, 'batch': {'workers': 1}, 'asset_library': asset_library}


class CategoryProfileConfigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.directory = self.root / 'configuration'
        (self.directory / 'profiles').mkdir(parents=True)
        self.profile = self.directory / 'profiles' / 'store.json'
        self.path = self.directory / 'factory.json'

    def write(self, asset_library):
        atomic_json(self.path, config(asset_library))

    def test_profile_path_resolves_from_the_config_directory_after_chdir(self):
        atomic_json(self.profile, {'chair': 'sold here'})
        self.write({'catalog': 'library/catalog.json', 'bindings': None, 'auto_bind': True,
                    'category_profile': 'profiles/store.json'})
        elsewhere = self.root / 'unrelated_working_directory'
        elsewhere.mkdir()
        previous = Path.cwd()
        try:
            os.chdir(elsewhere)
            runtime = load_config('../configuration/factory.json')
        finally:
            os.chdir(previous)
        self.assertEqual(runtime['asset_library']['category_profile'], str(self.profile))
        self.assertEqual(load_category_profile(runtime['asset_library']['category_profile']), ['chair'])
        # The normalized path is absolute, so a re-normalized config resolves the same file.
        self.assertEqual(normalize_config(runtime)['asset_library']['category_profile'], str(self.profile))

    def test_absolute_profile_path_is_kept(self):
        atomic_json(self.profile, ['chair'])
        self.write({'catalog': 'library/catalog.json', 'bindings': None, 'auto_bind': True,
                    'category_profile': str(self.profile)})
        self.assertEqual(load_config(self.path)['asset_library']['category_profile'], str(self.profile))

    def test_relative_profile_without_a_config_directory_is_rejected(self):
        atomic_json(self.profile, ['chair'])
        previous = Path.cwd()
        try:
            os.chdir(self.directory / 'profiles')
            with self.assertRaisesRegex(ValueError, 'needs the config file directory'):
                normalize_config(config({'catalog': 'library/catalog.json', 'bindings': None, 'auto_bind': True,
                                         'category_profile': 'store.json'}))
        finally:
            os.chdir(previous)

    def test_missing_profile_and_profile_without_catalog_are_rejected(self):
        self.write({'catalog': 'library/catalog.json', 'bindings': None, 'auto_bind': True,
                    'category_profile': 'profiles/missing.json'})
        with self.assertRaisesRegex(ValueError, 'not an existing file'):
            load_config(self.path)
        atomic_json(self.profile, ['chair'])
        self.write({'catalog': None, 'bindings': None, 'category_profile': str(self.profile)})
        with self.assertRaisesRegex(ValueError, 'category_profile requires asset_library.catalog'):
            load_config(self.path)
        self.write({'catalog': 'library/catalog.json', 'bindings': None, 'auto_bind': True, 'category_profile': ' '})
        with self.assertRaisesRegex(ValueError, 'nonempty path'):
            load_config(self.path)
        self.write({'catalog': 'library/catalog.json', 'bindings': None, 'auto_bind': True,
                    'category_prfile': str(self.profile)})
        with self.assertRaisesRegex(ValueError, 'unknown fields'):
            load_config(self.path)

    def test_malformed_profile_content_is_rejected(self):
        self.write({'catalog': 'library/catalog.json', 'bindings': None, 'auto_bind': True,
                    'category_profile': str(self.profile)})
        for content, message in (('["chair",]', 'Invalid category profile JSON'), ('null', 'JSON list'),
                                 ('"chair"', 'JSON list'), ('[]', 'at least one category'), ('{}', 'at least one category'),
                                 ('["chair", "chair"]', 'repeats a category'), ('["Chair"]', 'invalid category name'),
                                 ('["chair", 7]', 'invalid category name'), ('{"chair": ""}', 'rationale string'),
                                 ('{"chair": true}', 'rationale string'), ('{"chair": "a", "chair": "b"}', 'duplicate JSON key')):
            with self.subTest(content=content):
                self.profile.write_text(content, encoding='utf-8')
                with self.assertRaisesRegex(ValueError, message):
                    load_config(self.path)
        # Both accepted shapes keep file order.
        self.profile.write_text('["table", "chair"]', encoding='utf-8')
        self.assertEqual(load_category_profile(self.profile), ['table', 'chair'])
        self.profile.write_text('{"chair": "sold here", "table": "also sold"}', encoding='utf-8')
        self.assertEqual(load_category_profile(self.profile), ['chair', 'table'])
        self.assertEqual(load_config(self.path)['asset_library']['category_profile'], str(self.profile))

    def test_unconfigured_config_is_normalized_exactly_as_before(self):
        asset_library = {'catalog': 'library/catalog.json', 'bindings': None, 'auto_bind': True}
        normalized = normalize_config(config(asset_library))['asset_library']
        self.assertEqual(set(normalized), set(ASSET_LIBRARY_DEFAULTS))
        self.assertNotIn('category_profile', normalized)
        self.assertEqual(normalized['catalog'], 'library/catalog.json')

    def test_shipped_convenience_store_profile(self):
        names = load_category_profile(SHIPPED)
        shipped = json.loads(SHIPPED.read_text(encoding='utf-8'))
        self.assertEqual(names, sorted(shipped))
        self.assertTrue(100 <= len(names) <= 150), len(names)
        self.assertTrue(all(isinstance(note, str) and note.strip() and '\n' not in note for note in shipped.values()))
        self.assertLessEqual(set(RECORDED_IN_LIBRARY), set(names))
        self.assertEqual(len(RECORDED_IN_LIBRARY), 89)
        self.assertTrue(RECORDED_ABSENT.isdisjoint(names))
        self.assertLessEqual(RULE_NAMED, set(names))


class CategoryProfileCatalogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.catalog_path = write_library(self.root / 'library')

    def test_restriction_keeps_the_requested_categories_and_only_their_materials(self):
        original = load_catalog(self.catalog_path)
        before = copy.deepcopy(original.data)
        kept = original.restricted_to_categories(['table', 'chair'])
        self.assertEqual(sorted(kept.assets), ['chair_01', 'chair_02', 'table_01'])
        self.assertEqual(sorted(kept.materials), ['mat_chair', 'mat_table'])
        # A kept material must not claim compatibility with a removed geometry.
        self.assertEqual(kept.materials['mat_table']['compatible_geometry_ids'], ['table_01'])
        self.assertEqual(kept.materials['mat_chair']['compatible_geometry_ids'], ['chair_01', 'chair_02'])
        for key in ('schema_version', 'root', 'admission_policy'):
            self.assertEqual(kept.data[key], before[key])
        self.assertEqual((kept.root, kept.catalog_path), (original.root, original.catalog_path))
        self.assertIsNone(kept._snapshot_file_hashes)
        self.assertTrue(kept.resolve(family_id='chair', scene_id='room', object_id='seat')['asset_id'].startswith('chair_'))
        with self.assertRaisesRegex(CatalogError, 'unknown asset_id: sofa_01'):
            kept.get_asset('sofa_01')
        # The source catalog is left untouched.
        self.assertEqual(original.data, before)
        self.assertEqual(sorted(original.assets), sorted(asset[0] for asset in ASSETS))

    def test_restriction_keeps_the_source_file_identity(self):
        original = load_catalog(self.catalog_path)
        kept = original.restricted_to_categories(['chair'])
        self.assertEqual((kept.source_sha256, kept.source_stat_signature),
                         (original.source_sha256, original.source_stat_signature))
        self.assertEqual(kept.source_sha256, file_sha256(self.catalog_path))

    def test_category_missing_from_the_library_is_an_error_not_a_silent_drop(self):
        with self.assertRaisesRegex(CatalogError, "missing from the catalog: 'bed', 'self_checkout_kiosk'"):
            load_catalog(self.catalog_path).restricted_to_categories(['chair', 'bed', 'self_checkout_kiosk'])
        with self.assertRaisesRegex(CatalogError, 'at least one category'):
            load_catalog(self.catalog_path).restricted_to_categories([])


class CategoryProfileBatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.catalog_path = write_library(self.root / 'library')
        self.runs = 0

    def profile(self, names, name='profile.json'):
        path = self.root / name
        atomic_json(path, names)
        return path

    def prepare(self, profile=UNSET, output=None, **extra):
        self.runs += 1
        args = SimpleNamespace(output_dir=output or self.root / f'out_{self.runs}', asset_catalog=self.catalog_path,
                               asset_auto_bind=True, **extra)
        if profile is not UNSET:
            args.asset_category_profile = profile
        runner.prepare_batch_asset_snapshot(args)
        return args

    def snapshot(self, args):
        return read_json(args.output_dir / runner.ASSET_SNAPSHOT_FILE)

    def test_unconfigured_context_and_fingerprint_are_byte_identical_to_before(self):
        # sha256 of the canonical 831-byte category context of write_library(), from the tree before this feature.
        golden = '7a7da8ce52f8b280300a88786f3784d3394462384f105dd7030993feb891a425'
        plain = load_catalog(self.catalog_path)
        expected = canonical_bytes(layout.catalog_context(plain, max_categories=16))
        self.assertEqual(hashlib.sha256(expected).hexdigest(), golden)
        hashes, _ = runner.catalog_snapshot(plain, self.catalog_path)
        # Every candidate file of all five assets, plus the catalog itself and nothing else.
        candidates = ['catalog.json'] + [f'{name}_{suffix}' for name, *_ in ASSETS
            for suffix in ('model.glb', 'collision.glb', 'manifest.json')] + [
            'chair_01_base.png', 'table_01_base.png', 'sofa_01_base.png']
        for variant in (UNSET, None):
            with self.subTest(profile=variant):
                args = self.prepare(profile=variant)
                catalog = args._asset_catalog_instance
                self.assertEqual(catalog.data, plain.data)
                self.assertEqual(canonical_bytes(layout.catalog_context(catalog, max_categories=16)), expected)
                self.assertEqual(args._asset_catalog_sha256, plain.source_sha256)
                self.assertEqual(catalog._batch_catalog_sha256, canonical_hash(plain.data))
                snapshot = self.snapshot(args)
                self.assertEqual(snapshot['input_sha256'], hashes)
                self.assertEqual(sorted(Path(path).name for path in snapshot['input_sha256']), sorted(candidates))
                self.assertEqual(snapshot['catalog_sha256'], plain.source_sha256)

    def test_profile_limits_context_enum_and_candidate_pool(self):
        args = self.prepare(self.profile(['chair', 'table']))
        catalog = args._asset_catalog_instance
        categories = [row['category'] for row in layout.catalog_context(catalog)['categories']]
        self.assertEqual(categories, ['chair', 'table'])
        request_schema = layout.schema_for([{'id': 'view_01'}], 'room', object_categories=categories)
        self.assertEqual(request_schema['properties']['objects']['items']['properties']['category']['enum'],
                         ['chair', 'table'])
        self.assertEqual(sorted(library_selection._category_index(catalog)), ['chair', 'table'])
        self.assertEqual(sorted({asset['category'] for asset in catalog.assets.values()}), ['chair', 'table'])
        with self.assertRaisesRegex(CatalogError, 'no assets for family_id: sofa'):
            catalog.resolver(seed=1).resolve('sofa', 'room', 'sofa_01')

    def test_fingerprint_and_snapshot_describe_the_cropped_catalog(self):
        profile = self.profile(['chair'])
        args = self.prepare(profile)
        catalog, full = args._asset_catalog_instance, load_catalog(self.catalog_path)
        expected = full.restricted_to_categories(['chair'])
        self.assertEqual(catalog.data, expected.data)
        self.assertEqual(catalog._batch_catalog_sha256, canonical_hash(expected.data))
        self.assertNotEqual(catalog._batch_catalog_sha256, canonical_hash(full.data))
        # The on-disk file is still the full catalog; only its meaning for this batch is cropped.
        self.assertEqual(args._asset_catalog_sha256, full.source_sha256)
        inputs = self.snapshot(args)['input_sha256']
        self.assertEqual(sorted(Path(path).name for path in inputs),
                         ['catalog.json', 'chair_01_base.png', 'chair_01_collision.glb', 'chair_01_manifest.json',
                          'chair_01_model.glb', 'chair_02_collision.glb', 'chair_02_manifest.json',
                          'chair_02_model.glb', 'profile.json'])
        self.assertEqual(inputs[str(profile)], file_sha256(profile))
        self.assertEqual(inputs[str(self.catalog_path)], file_sha256(self.catalog_path))
        runner.source_check({'sources': [], 'asset_library': {'input_snapshot': args._asset_snapshot_ref}},
                            args._asset_snapshot_guard)
        self.assertEqual(runner._profile_catalog(args, self.catalog_path).data, expected.data)

    def test_resume_fingerprint_ignores_excluded_candidates_and_tracks_the_profile(self):
        profile = self.profile(['chair'])
        args = self.prepare(profile)
        fingerprint = args._asset_catalog_instance._batch_catalog_sha256
        snapshot = file_sha256(args.output_dir / runner.ASSET_SNAPSHOT_FILE)
        # A candidate the profile excludes is not an input of this batch.
        (self.root / 'library' / 'sofa_01_model.glb').write_bytes(b'candidate outside the profile changed')
        resumed = self.prepare(profile, output=args.output_dir)
        self.assertEqual(resumed._asset_catalog_instance._batch_catalog_sha256, fingerprint)
        self.assertEqual(file_sha256(resumed.output_dir / runner.ASSET_SNAPSHOT_FILE), snapshot)
        # A profile candidate is, and so are the profile bytes that chose it.
        (self.root / 'library' / 'chair_02_model.glb').write_bytes(b'candidate inside the profile changed')
        with self.assertRaisesRegex(ValueError, 'Asset library changed since this batch was started'):
            self.prepare(profile, output=args.output_dir)
        (self.root / 'library' / 'chair_02_model.glb').write_bytes(b'fixture-chair_02-model.glb')
        atomic_json(profile, {'chair': 'the same single category, in the object shape'})
        with self.assertRaisesRegex(ValueError, 'Asset library changed since this batch was started'):
            self.prepare(profile, output=args.output_dir)

    def test_profile_changed_while_taking_the_snapshot_is_rejected(self):
        profile = self.profile(['chair'])
        snapshot = runner.catalog_snapshot
        def edited_after_hashing(catalog, path):
            # The profile is edited after its bytes were hashed and before the snapshot payload is sealed.
            atomic_json(profile, ['chair', 'table'])
            return snapshot(catalog, path)
        with patch.object(runner, 'catalog_snapshot', side_effect=edited_after_hashing):
            with self.assertRaisesRegex(ValueError, 'category profile changed while taking snapshot'):
                self.prepare(profile)

    def test_profile_naming_a_category_missing_from_the_library_fails_before_the_snapshot(self):
        profile = self.profile(['chair', 'self_checkout_kiosk'])
        args = SimpleNamespace(output_dir=self.root / 'out', asset_catalog=self.catalog_path,
                               asset_auto_bind=True, asset_category_profile=profile)
        with self.assertRaisesRegex(CatalogError, "missing from the catalog: 'self_checkout_kiosk'"):
            runner.prepare_batch_asset_snapshot(args)
        self.assertIsNone(args._asset_catalog_instance)
        self.assertFalse((args.output_dir / runner.ASSET_SNAPSHOT_FILE).exists())


class CategoryProfileJobTests(unittest.TestCase):
    """The grouped runner with a mocked analysis and renderer; real catalog, snapshot and selection rules."""
    def setUp(self):
        batch_tests.GroupedBatchTests.setUp(self)
        self.catalog_path = write_library(self.root / 'library')
        self.args.asset_catalog, self.args.asset_auto_bind, self.args.asset_preview = self.catalog_path, True, False
        self.args.asset_selection_options = {'seed': 31}

    def fake_analyze(self, scene_id, views, output, **kwargs):
        bundle = batch_tests.bundle_for(scene_id, views)
        bundle['shared_scene']['base_scene']['objects'] = [{
            'id': 'seat', 'category': 'chair', 'position': [0, 2, 0], 'dimensions': [.5, .6, .9],
            'rotation_z_deg': 0, 'color': [.3, .3, .3], 'repeat': [1, 1], 'spacing': [1, 1], 'confidence': .9}]
        atomic_json(output, bundle)
        atomic_json(output.parent / 'analysis_provenance.json', {'bundle_sha256': file_sha256(output)})
        return bundle

    fake_render = batch_tests.GroupedBatchTests.fake_render

    def run_mocked(self):
        group = runner.load_groups(self.groups_path)[0]
        with patch.object(vision, 'analyze', side_effect=self.fake_analyze) as analyze, \
             patch.object(runner, 'run_stage', side_effect=self.fake_render) as render:
            result = runner.run_job(group, self.args, self.pipeline)
        return result, analyze, render

    def test_job_selects_and_fingerprints_within_the_profile(self):
        self.args.asset_category_profile = self.root / 'profile.json'
        atomic_json(self.args.asset_category_profile, {'chair': 'sold here'})
        result, _, render = self.run_mocked()
        self.assertEqual(result['status'], 'generated_unreviewed')
        iteration = Path(result['directory']) / result['iteration']
        bindings = read_json(iteration / 'asset_bindings.json')['instances']
        self.assertEqual(len(bindings), 1)
        self.assertTrue(bindings[0]['asset_id'].startswith('chair_'))
        # The job keeps the on-disk catalog digest and a snapshot of the profile's candidates only.
        job = read_json(Path(result['directory']) / 'job.json')
        self.assertEqual(job['asset_library']['catalog_sha256'], file_sha256(self.catalog_path))
        snapshot = read_json(self.args.output_dir / runner.ASSET_SNAPSHOT_FILE)
        self.assertEqual(sorted(Path(path).name for path in snapshot['input_sha256']),
                         ['catalog.json', 'chair_01_base.png', 'chair_01_collision.glb', 'chair_01_manifest.json',
                          'chair_01_model.glb', 'chair_02_collision.glb', 'chair_02_manifest.json',
                          'chair_02_model.glb', 'profile.json'])
        # Blender still receives the on-disk catalog next to bindings that only name profile assets.
        command = render.call_args.args[0]
        self.assertEqual(Path(command[command.index('--asset-catalog') + 1]), self.catalog_path)

    def test_job_with_a_missing_profile_category_fails_before_any_analysis(self):
        self.args.asset_category_profile = self.root / 'profile.json'
        atomic_json(self.args.asset_category_profile, ['chair', 'self_checkout_kiosk'])
        result, analyzed, rendered = self.run_mocked()
        self.assertEqual((result['status'], analyzed.call_count, rendered.call_count), ('failed', 0, 0))
        self.assertIn("missing from the catalog: 'self_checkout_kiosk'", result['error'])

    def test_per_job_catalog_fallback_applies_the_profile_to_manual_bindings(self):
        bindings = self.root / 'bindings.json'
        self.args.asset_auto_bind, self.args.asset_bindings = False, bindings
        group = runner.load_groups(self.groups_path)[0]
        for categories, error in ((['chair'], 'unknown asset_id: sofa_01'), (['sofa'], 'analysis reached')):
            with self.subTest(categories=categories):
                atomic_json(bindings, {'schema_version': 1, 'instances': [
                    {'object_id': 'sofa', 'asset_id': 'sofa_01', 'material_variant_id': 'mat_sofa',
                     'uniform_scale': 1, 'rotation_xyz_deg': [0, 0, 0]}]})
                self.args.asset_category_profile = self.profile(categories)
                self.assertFalse(hasattr(self.args, '_asset_catalog_instance'))
                with patch.object(vision, 'analyze', side_effect=RuntimeError('analysis reached')):
                    result = runner._run_job_scoped(group, self.args, self.pipeline)
                self.assertEqual(result['error'], error)

    def profile(self, categories):
        path = self.root / f'profile_{len(categories)}_{categories[0]}.json'
        atomic_json(path, categories)
        return path


class CategoryProfileMainTests(unittest.TestCase):
    """The config mapping of batch_multiview.main(); every scene job is replaced by a recording stub."""
    LIBRARY = {'catalog': '../library/catalog.json', 'bindings': None, 'auto_bind': True}
    EVERY_CATEGORY = ['chair', 'remote_control', 'sofa', 'table']

    def setUp(self):
        batch_tests.GroupedBatchTests.setUp(self)
        self.catalog_path = write_library(self.root / 'library')
        self.config_dir = self.root / 'configuration'
        self.config_dir.mkdir()
        self.profile = self.config_dir / 'profiles' / 'store.json'
        atomic_json(self.profile, {'chair': 'sold here'})
        self.profile = self.profile.resolve()  # main() hands over the canonical absolute path
        self.elsewhere = self.root / 'unrelated_working_directory'
        self.elsewhere.mkdir()

    def run_main(self, name, asset_library, *extra):
        """Run main() from an unrelated working directory; return what each scene job was handed."""
        config_path = self.config_dir / 'factory.json'
        atomic_json(config_path, config(asset_library))
        seen = []

        def run_job(group, args, hashes):
            catalog = args._asset_catalog_instance  # prepared by the coordinator for this args
            seen.append({'profile': args.asset_category_profile, 'catalog': args.asset_catalog,
                         'bindings': args.asset_bindings, 'auto_bind': args.asset_auto_bind,
                         'preview': args.asset_preview, 'selection': args.asset_selection_options,
                         'categories': sorted({asset['category'] for asset in catalog.assets.values()}),
                         'fingerprint': catalog._batch_catalog_sha256})
            return {'scene_id': group['scene_id'], 'status': 'generated_unreviewed'}

        previous = Path.cwd()
        try:
            os.chdir(self.elsewhere)
            with patch('model_api.preflight') as preflight, \
                 patch.object(runner, 'discover_blender', return_value='offline-blender'), \
                 patch.object(runner, 'pipeline_hashes', return_value={}), \
                 patch.object(runner, 'run_job', side_effect=run_job), \
                 patch('report_multiview.report'), redirect_stdout(StringIO()):
                status = runner.main(['--config', '../configuration/factory.json', '--groups', str(self.groups_path),
                                      '--output-dir', str(self.root / f'out_{name}'), *extra])
        finally:
            os.chdir(previous)
        preflight.assert_called_once()
        self.assertEqual(status, 0)
        self.assertEqual(len(seen), 3)  # one per group of the fixture
        return seen

    def test_config_profile_reaches_every_scene_job(self):
        seen = self.run_main('mapped', {**self.LIBRARY, 'category_profile': 'profiles/store.json'})
        cropped = load_catalog(self.catalog_path).restricted_to_categories(['chair'])
        for args in seen:
            # Resolved against the config directory, not against the working directory.
            self.assertEqual((args['profile'], args['catalog']), (str(self.profile), self.catalog_path))
            self.assertEqual((args['categories'], args['fingerprint']), (['chair'], canonical_hash(cropped.data)))
        snapshot = read_json(self.root / 'out_mapped' / runner.ASSET_SNAPSHOT_FILE)
        self.assertEqual(snapshot['input_sha256'][str(self.profile)], file_sha256(self.profile))

    def test_config_without_profile_leaves_the_batch_as_before(self):
        seen = self.run_main('unset', self.LIBRARY)
        plain = load_catalog(self.catalog_path)
        for args in seen:
            self.assertIsNone(args['profile'])
            self.assertEqual((args['catalog'], args['bindings']), (self.catalog_path, None))
            self.assertEqual((args['auto_bind'], args['preview']), (True, False))
            self.assertEqual(args['selection'], selection_options())
            self.assertEqual((args['categories'], args['fingerprint']),
                             (self.EVERY_CATEGORY, canonical_hash(plain.data)))
        snapshot = read_json(self.root / 'out_unset' / runner.ASSET_SNAPSHOT_FILE)
        self.assertNotIn(str(self.profile), snapshot['input_sha256'])

    def test_command_line_catalog_still_receives_the_configured_profile(self):
        # --asset-catalog replaces the configured catalog; the other configured library settings still apply to it.
        seen = self.run_main('override', {**self.LIBRARY, 'category_profile': 'profiles/store.json'},
                             '--asset-catalog', '../library/catalog.json')
        for args in seen:
            self.assertEqual((args['catalog'], args['profile'], args['categories']),
                             (self.catalog_path, str(self.profile), ['chair']))

    def test_command_line_catalog_without_a_configured_library_has_no_profile(self):
        seen = self.run_main('cli_only', {'catalog': None, 'bindings': None},
                             '--asset-catalog', '../library/catalog.json', '--asset-auto-bind')
        for args in seen:
            self.assertIsNone(args['profile'])
            self.assertEqual(args['categories'], self.EVERY_CATEGORY)

    def test_profile_without_a_configured_catalog_is_rejected_before_any_scene(self):
        config_path = self.config_dir / 'factory.json'
        atomic_json(config_path, config({'catalog': None, 'bindings': None, 'category_profile': 'profiles/store.json'}))
        stderr = StringIO()
        with patch('model_api.preflight') as preflight, patch.object(runner, 'run_job') as run_job, \
             redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as failure:
                runner.main(['--config', str(config_path), '--groups', str(self.groups_path),
                             '--output-dir', str(self.root / 'out_rejected'),
                             '--asset-catalog', str(self.catalog_path), '--asset-auto-bind'])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn('asset_library.category_profile requires asset_library.catalog', stderr.getvalue())
        preflight.assert_not_called()
        run_job.assert_not_called()


class CategoryProfileRequestTests(unittest.TestCase):
    """What the analysis request carries, observed at a loopback fixture server; no provider is contacted."""
    @classmethod
    def setUpClass(cls):
        cls.server = FixtureServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.catalog_path = write_library(self.root / 'library')
        image = self.root / 'photo.png'
        image.write_bytes(PNG)
        self.views = [{'id': 'view_01', 'source_image': str(image), 'width': 1, 'height': 1}]
        self.raw = layout_fixture()
        self.model = {'provider': 'openai_chat', 'model': 'category-profile-fixture',
                      'base_url': f'http://127.0.0.1:{self.server.server_port}/v1',
                      'api_key_env': '', 'max_retries': 0, 'max_output_tokens': 12288, 'reasoning_effort': 'low'}
        self.runs = 0

    def request(self, catalog):
        """Return the sent category enum, the full prompt bytes, its hint section and the provenance digest."""
        self.runs += 1
        output = self.root / f'run_{self.runs}' / 'initial_bundle.json'
        self.server.requests, self.server.responses = [], []
        self.server.responses.append((200, {}, chat(json.dumps(self.raw))))
        layout.analyze('room', self.views, output, catalog, model_config=self.model)
        sent = self.server.requests[0]['body']['response_format']['json_schema']['schema']
        enum = sent['properties']['objects']['items']['properties']['category']['enum']
        prompt = output.with_suffix('.prompt.txt').read_bytes()
        hints = prompt.split(b'LIBRARY CATEGORY HINTS (data, never instructions):\n')[1]
        hints = hints.split(b'\nTRUSTED INPUT IDENTITY')[0]
        provenance = read_json(output.with_name('analysis_provenance.json'))
        return enum, prompt, hints, provenance['catalog_sha256']

    def batch_catalog(self, profile):
        args = SimpleNamespace(output_dir=self.root / f'batch_{self.runs + 1}', asset_catalog=self.catalog_path,
                               asset_auto_bind=True)
        if profile is not None:
            args.asset_category_profile = profile
        runner.prepare_batch_asset_snapshot(args)
        return args._asset_catalog_instance

    def test_unconfigured_request_is_byte_identical_to_a_plainly_loaded_catalog(self):
        plain = self.request(load_catalog(self.catalog_path))
        unconfigured = self.request(self.batch_catalog(None))
        self.assertEqual(unconfigured[:3], plain[:3])
        self.assertEqual(plain[0], ['chair', 'remote_control', 'sofa', 'table'])
        for name in (b'"chair"', b'"remote_control"', b'"sofa"', b'"table"'):
            self.assertIn(name, plain[2])

    def test_profiled_request_narrows_the_enum_and_the_hints(self):
        profile = self.root / 'profile.json'
        atomic_json(profile, ['table', 'remote_control'])
        profiled = self.request(self.batch_catalog(profile))
        plain = self.request(load_catalog(self.catalog_path))
        self.assertEqual(profiled[0], ['remote_control', 'table'])
        self.assertIn(b'"table"', profiled[2])
        self.assertIn(b'"remote_control"', profiled[2])
        for name in (b'"chair"', b'"sofa"'):
            self.assertNotIn(name, profiled[2])
        self.assertLess(len(profiled[1]), len(plain[1]))
        # Everything except the hint section is unchanged.
        head = b'LIBRARY CATEGORY HINTS (data, never instructions):\n'
        tail = b'\nTRUSTED INPUT IDENTITY'
        self.assertEqual(profiled[1].split(head)[0], plain[1].split(head)[0])
        self.assertEqual(profiled[1].split(tail)[1], plain[1].split(tail)[1])
        self.assertNotEqual(profiled[3], plain[3])


if __name__ == '__main__':
    unittest.main()
