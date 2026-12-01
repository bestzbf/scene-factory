"""Production photo-stage integrity and safe all-view camera application."""
import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from batch import atomic_json, file_sha256, read_json
import batch_multiview as runner
import library_layout
from multiview_spec import validate
import photo_geometry as geometry
from photo_geometry_alignment import align
from photo_geometry_worker import _fit_line_vertical, summarize
import test_auto_asset_batch as asset_tests
from test_library_layout import fixture
import vision_multiview as vision


class PhotoGeometryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.options = {**geometry.DEFAULTS, 'enabled': True}
        self.runtime = {'implementation_sha256': {'solver': 'a'}, 'weights': {'superpoint': {'sha256': 'b'}}}
        self.views, self.originals = [], []
        self.output = self.root/'photo_geometry'
        for i in range(3):
            photo = self.root/f'photo-{i}.png'
            Image.new('RGB', (16,12), (i,0,0)).save(photo)
            self.originals.append({'path': str(photo), 'dimensions': [16,12], 'sha256': file_sha256(photo)})
            self.views.append({'id': f'view_{i+1:02d}', 'source_image': str(photo), 'width': 16, 'height': 12})

    def prepare(self, **kwargs):
        return geometry.prepare('shop', self.views, self.originals, self.output, self.options, self.runtime, **kwargs)

    def fake_solver(self, folder, *_):
        report = summarize([], {'name': {'view_id': 'view_01'}},
                           {'options': self.options, 'scene_id': 'shop'}, self.root)
        atomic_json(folder/geometry.EVIDENCE_FILE, report)
        (folder/'database.db').write_bytes(b'solver output')

    def test_resume_rejects_changed_photos_code_weights_and_parameters(self):
        with patch.object(geometry, '_run_solver', side_effect=self.fake_solver) as solve:
            report, ref, reused = self.prepare()
            self.assertFalse(reused)
            self.assertEqual(report['status'], 'needs_review')
            self.assertEqual(report['camera_priors'], [])
            self.assertEqual(self.prepare(require_cached=True), (report, ref, True))
            for values, key, changed in [(self.options, 'max_keypoints', 4096),
                                         (self.runtime['implementation_sha256'], 'solver', 'changed'),
                                         (self.runtime['weights']['superpoint'], 'sha256', 'changed')]:
                old = values[key]
                values[key] = changed
                with self.assertRaisesRegex(ValueError, 'evidence or inputs changed'):
                    self.prepare()
                values[key] = old
            Path(self.views[0]['source_image']).write_bytes(b'changed image')
            with self.assertRaisesRegex(ValueError, 'evidence or inputs changed'):
                self.prepare()
            solve.assert_called_once()

    def test_resume_rejects_tampered_report_or_missing_receipt(self):
        with patch.object(geometry, '_run_solver', side_effect=self.fake_solver) as solve:
            with self.assertRaisesRegex(ValueError, 'evidence is missing'):
                self.prepare(require_cached=True)
            self.prepare()
            (self.output/'database.db').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'evidence or inputs changed'):
                self.prepare()
            solve.assert_called_once()

    def test_small_group_records_unregistered_views_without_solver(self):
        self.options['min_registered_views'] = 4
        with patch.object(geometry, '_run_solver') as solve:
            report, _, cached = self.prepare()
        solve.assert_not_called()
        self.assertFalse(cached)
        self.assertEqual(report['reason'], 'too_few_input_views')
        self.assertEqual(report['unregistered_views'], [v['id'] for v in self.views])
        self.assertFalse(report['metric_scale_known'])

    def test_verified_cross_batch_import_rebinds_reference_paths_only(self):
        with patch.object(geometry, '_run_solver', side_effect=self.fake_solver) as solve:
            source, original_ref, _ = self.prepare()
            old_folder = self.output
            self.output = self.root/'copied_geometry'
            for v in self.views:
                old = Path(v['source_image']); new = old.with_suffix('.reference.png')
                new.write_bytes(old.read_bytes()); v['source_image'] = str(new)
            copied, copied_ref, _ = self.prepare(reuse_from=old_folder)
            self.assertEqual(copied, source)
            self.assertEqual(copied_ref['sha256'], original_ref['sha256'])
            self.assertNotEqual(copied_ref['input_sha256'], original_ref['input_sha256'])
            self.output = self.root/'bad_copy'
            self.options['max_edge'] = 1024
            with self.assertRaisesRegex(ValueError, 'does not match'):
                self.prepare(reuse_from=old_folder)
            solve.assert_called_once()


class PhotoAlignmentTests(unittest.TestCase):
    def setUp(self):
        raw = fixture()
        self.priors = []
        raw['views'] = []
        yaw = math.radians(30)
        rotate = np.array([[math.cos(yaw),-math.sin(yaw),0], [math.sin(yaw),math.cos(yaw),0], [0,0,1]])
        self.expected = []
        for i, (xyz, forward) in enumerate(zip([[-.1,-.5,0], [.02,0,.02], [.1,.5,-.03], [.3,.2,0]],
                                                [[0,1,0], [.85,.52,0], [.6,.8,0], [0,1,0]])):
            identifier = f'view_{i+1:02d}'
            d = rotate@np.asarray(forward)
            centre = (rotate@np.asarray(xyz))*2.5+[0,2,1.6]
            noise = np.asarray([.02 if i%2 else -.025,.035,-.01])
            self.expected.append(centre)
            raw['views'].append({'id': identifier, 'source_image': 'input:'+identifier, 'width': 1000, 'height': 600,
                'camera': {'position': (centre+noise).tolist(), 'target': (centre+noise+3*d).tolist(),
                           'lens_mm': 24, 'roll_degrees': 0}})
            if i < 3:
                self.priors.append({'view_id': identifier, 'center': xyz, 'forward': forward, 'roll_degrees': 2.,
                                    'lens_mm': 22., 'lens_usable_for_render': i != 2})
        self.bundle = library_layout.expand_response(raw)
        self.report = {'status': 'usable', 'camera_priors': self.priors,
            'registered_views': [p['view_id'] for p in self.priors], 'unregistered_views': ['view_04'],
            'relative_frame': {'up_usable_for_metric_alignment': True}}
        self.context = (self.report, {'sha256': 'receipt-evidence'}, geometry.DEFAULTS)

    def test_one_transform_changes_only_supported_cameras(self):
        before = copy.deepcopy(self.bundle)
        fitted, record = align(self.bundle, self.context)
        validate(fitted)
        self.assertEqual(record['status'], 'applied')
        self.assertEqual(record['applied_views'], self.report['registered_views'])
        self.assertEqual(record['changed_lens_views'], ['view_01','view_02'])
        self.assertEqual(self.bundle, before)
        self.assertEqual(fitted['views'][3], before['views'][3])
        self.assertEqual(fitted['shared_scene']['base_scene']['objects'], before['shared_scene']['base_scene']['objects'])
        for view, expected in zip(fitted['views'][:3], self.expected):
            self.assertLess(np.linalg.norm(view['camera']['position']-expected), .06)

    def test_conflicting_camera_does_not_move_any_camera(self):
        self.priors[0]['forward'] = [0,-1,0]
        fitted, record = align(self.bundle, self.context)
        self.assertIs(fitted, self.bundle)
        self.assertEqual(record['status'], 'rejected')
        self.assertLess(record['yaw_alignment']['coherence'], .85)
        self.assertEqual(record['applied_views'], [])

    def test_explicit_room_frame_preserves_relative_angles_and_rejects_exterior_change(self):
        override = {'photo_room_frame': {'apply': True, 'scale_m_per_baseline': 2.5,
                    'yaw_degrees': 30., 'translation_m': [0,2,1.6]}}
        bad_guess = self.bundle['views'][1]['camera']
        bad_guess['target'] = [0, 0, 1.6]
        fitted, record = align(self.bundle, self.context, override)
        self.assertEqual(record['status'], 'applied')
        self.assertEqual(record['applied_views'], self.report['registered_views'])
        for view, expected in zip(fitted['views'][:3], self.expected):
            np.testing.assert_allclose(view['camera']['position'], expected, atol=1e-6)
        override['photo_room_frame']['translation_m'][1] = .15
        _, record = align(self.bundle, self.context, override)
        self.assertEqual(record['reason'], 'camera_would_leave_room_or_change_entrance_side')

    def test_vertical_needs_supported_direction_across_views(self):
        angles = np.arange(28)*(.1+math.pi/28)
        normal = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
        rays = np.cross(normal, [0,0,1.])
        rows = [('image_'+str(i), np.roll(normal, i, axis=0), np.roll(rays, i, axis=0), np.ones(len(angles)))
                for i in range(4)]
        up, detail = _fit_line_vertical(rows, np.asarray([0.,0.,1.]), 166)
        self.assertTrue(detail['passed'])
        np.testing.assert_allclose(up, [0,0,1], atol=1e-7)
        self.assertIsNone(_fit_line_vertical(rows[:2], np.asarray([0.,0.,1.]), 166)[0])


class IntegratedPhotoStageTests(unittest.TestCase):
    def setUp(self):
        # Reuse the real catalog fixture without collecting all its test methods.
        self.save_catalog = lambda: atomic_json(self.catalog_path, self.library.data)
        asset_tests.AutomaticAssetBatchTests.setUp(self)

    def test_grouped_runner_sends_and_commits_evidence_before_shared_asset_render(self):
        self.args.max_repairs = 0
        self.args.no_review = True
        self.args.pipeline_options = {'scene_wire_format': 'library_layout_v1', 'repair_mode': 'library_layout',
                                      'photo_geometry': {**geometry.DEFAULTS, 'enabled': True}}
        self.args.model_configs = {role: None for role in ('analysis', 'review', 'repair')}
        group = runner.load_groups(self.groups_path)[0]
        source = self.root/'third.png'
        Image.new('RGB',(40,30),'#907080').save(source)
        group['images'].append(source)
        scene = self.args.output_dir/group['scene_id']

        def solve(folder, *_):
            inputs = read_json(folder/'inputs.json')
            pose = {'center': [0,0,0], 'forward': [0,1,0], 'roll_degrees': 0}
            priors = [{**pose, 'view_id': f'view_{i+1:02d}', 'center': [0,(i-1)*.5,0]}
                      for i in range(len(inputs['photos']))]
            atomic_json(folder/geometry.EVIDENCE_FILE, {'schema_version': 1, 'scene_id': inputs['scene_id'],
                'status': 'usable', 'metric_scale_known': False, 'camera_priors': priors,
                'registered_views': [p['view_id'] for p in priors], 'unregistered_views': [],
                'relative_frame': {'up_usable_for_metric_alignment': True}, 'plane_candidates': []})

        def analyze(prompt, views, request_schema, output, *_):
            evidence_path = scene/'photo_geometry'/geometry.EVIDENCE_FILE
            self.assertTrue(evidence_path.exists())
            self.assertIn(file_sha256(evidence_path),prompt)
            self.assertIn('PHOTO GEOMETRY',prompt)
            self.assertNotIn(str(evidence_path),prompt)
            self.assertIn('photo_room_frame', request_schema['required'])
            raw = fixture()
            raw['scene_id'] = group['scene_id']
            raw['photo_room_frame'] = {'apply': True, 'scale_m_per_baseline': 2., 'yaw_degrees': 0.,
                                       'translation_m': [0,2,1.6]}
            raw['objects'] = [{'id': 'chair', 'category': 'chair', 'xy': [.8,4.],
                'target_dimensions_m': [.5,.6,.9], 'rotation_z_deg': 0, 'support_id': 'floor', 'clearance_m': 0}]
            raw['views'] = [{**v, 'source_image': 'input:'+v['id'],
                'camera': {'position': [0, 1.+i, 1.6], 'target': [0, 3.+i, 1.6], 'roll_degrees': 0, 'lens_mm': 25.}}
                for i,v in enumerate(views)]
            raw['views'][1]['height'] += 3
            raw['views'][0],raw['views'][1] = raw['views'][1],raw['views'][0]
            return raw, {}

        with patch.object(geometry, 'runtime_identity', return_value={'mock': True}), \
             patch.object(geometry, '_run_solver', side_effect=solve) as solver, \
             patch.object(vision, '_analysis_request', side_effect=analyze) as vision_call, \
             patch.object(runner, 'run_stage', side_effect=lambda *a: asset_tests.AutomaticAssetBatchTests.fake_render(self, *a)) as render:
            result = runner.run_job(group, self.args, self.pipeline)
            self.assertEqual(result['status'], 'generated_unreviewed', result)
            self.assertEqual(result['photo_geometry_alignment']['status'],'applied')
            iteration = scene/result['iteration']
            self.assertIn('--asset-bindings', render.call_args.args[0])
            self.assertEqual([b['object_id'] for b in read_json(iteration/'asset_bindings.json')['instances']], ['chair'])
            self.assertFalse(read_json(iteration/'scene_bundle.json')['texture_sources'])
            provenance = read_json(scene/'analysis_provenance.json')
            self.assertEqual(result['photo_geometry'], provenance['photo_geometry'])
            self.assertIn('trusted_exif_oriented_dimensions', str(provenance['normalizations']['layout']))
            self.assertIn('trusted_view_order_by_id', str(provenance['normalizations']['layout']))
            self.assertTrue(runner.run_job(group, self.args, self.pipeline)['resumed'])
            (scene/'photo_geometry'/geometry.EVIDENCE_FILE).write_text('{}')
            self.assertEqual(runner.run_job(group, self.args, self.pipeline)['status'], 'failed')
            solver.assert_called_once(); vision_call.assert_called_once(); render.assert_called_once()
