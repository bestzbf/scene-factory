"""Offline handoff tests for the first Blender render and the later review."""
import copy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import automatic_repair
from batch import atomic_json, file_sha256, read_json
import batch_multiview as runner
import library_layout
import library_repair
import vision_multiview as vision
import test_auto_asset_batch as assets
import test_batch_multiview as fixtures
import test_library_layout as layouts


class BaseRenderPhaseTests(unittest.TestCase):
    def setUp(self):
        fixtures.GroupedBatchTests.setUp(self)
        self.group = runner.load_groups(self.groups_path)[0]
        self.folder = self.args.output_dir / self.group['scene_id']
        self.args.no_review = False
        self.enterContext(redirect_stdout(StringIO()))
        for target in ('model_api.call_model', 'local_codex.call_model', 'vision_multiview._analysis_request'):
            self.enterContext(patch(target, side_effect=AssertionError('Unexpected network request')))

    def run_phase(self, **options):
        args = copy.copy(self.args)
        for option, value in options.items():
            setattr(args, option, value)
        return runner.run_job(self.group, args, self.pipeline)

    def analyze(self):
        with patch.object(vision, 'analyze',
                          side_effect=lambda *a, **k: fixtures.GroupedBatchTests.fake_analyze(self, *a, **k)):
            self.assertEqual(self.run_phase(analysis_only=True)['status'], 'analysis_ready')

    def render(self, *args):
        fixtures.GroupedBatchTests.fake_render(self, *args)

    def review(self, bundle, directory, **kwargs):
        report = assets.AutomaticAssetBatchTests.review_report(self, bundle, score=60)
        atomic_json(directory/'review.json', report)
        return report

    def assert_marker(self, status, iteration='iteration_00'):
        self.assertEqual(read_json(self.folder/runner.BASE_RENDER_STATUS),
                         {'scene_id': self.group['scene_id'], 'status': status, 'iteration': iteration})
        self.assertFalse((self.folder/'result.json').exists())
        self.assertFalse((self.folder/'last_error.json').exists())

    def test_base_requires_analysis_and_does_not_commit_final_failure(self):
        with patch.object(vision, 'analyze') as analyze, patch.object(runner, 'run_stage') as render:
            result = self.run_phase(base_render_only=True)
        self.assertEqual((result['status'], result['failed_stage']), ('failed', 'analysis_checkpoint_validation'))
        self.assertEqual(read_json(self.folder/runner.BASE_RENDER_ERROR), result)
        self.assertFalse((self.folder/'last_error.json').exists())
        self.assertFalse((self.folder/'result.json').exists())
        analyze.assert_not_called()
        render.assert_not_called()

    def test_base_renders_once_and_later_review_reuses_verified_artifacts(self):
        self.analyze()
        before = file_sha256(self.folder/'job.json')
        with patch.object(runner, 'run_stage', side_effect=self.render) as render, \
             patch.object(vision, 'review', side_effect=self.review) as review:
            first = self.run_phase(base_render_only=True)
            self.assertEqual(first['status'], 'base_render_ready', first)
            self.assert_marker('base_render_ready')
            review.assert_not_called()
            second = self.run_phase(base_render_only=True)
            self.assertEqual(second['status'], 'base_render_ready', second)
            final = self.run_phase(require_analysis=True)
        self.assertEqual(file_sha256(self.folder/'job.json'), before)
        self.assertEqual(final['status'], 'needs_review', final)
        self.assertEqual(final['final_review_iteration'], 'iteration_00')
        self.assertNotIn(runner.BASE_RENDER_STATUS, final['artifacts'])
        render.assert_called_once()
        review.assert_called_once()

    def test_bad_render_seal_invalidates_base_marker_without_overwriting_final_receipts(self):
        self.analyze()
        with patch.object(runner, 'run_stage', side_effect=self.render):
            self.assertEqual(self.run_phase(base_render_only=True)['status'], 'base_render_ready')
        (self.folder/'iteration_00/rgb_view_01.png').write_bytes(b'changed')
        with patch.object(runner, 'run_stage') as render, patch.object(vision, 'review') as review:
            result = self.run_phase(base_render_only=True)
        self.assertEqual(result['status'], 'failed')
        self.assertIn('Artifact changed', result['error'])
        self.assertFalse((self.folder/runner.BASE_RENDER_STATUS).exists())
        self.assertFalse((self.folder/'last_error.json').exists())
        render.assert_not_called()
        review.assert_not_called()

    def test_blocking_preflight_defers_technical_repair_until_full_render(self):
        self.args.max_repairs = 1
        self.args.model_configs = {role: None for role in ('analysis', 'review', 'repair')}
        self.args.pipeline_options = {'repair_mode': 'typed'}
        self.analyze()

        def render_with_rejection(command, log, timeout):
            spec = Path(command[command.index('--spec') + 1])
            if spec.parent.name == 'iteration_00':
                atomic_json(spec.parent/'geometry_preflight.json', {'status': 'rejected',
                    'spec_sha256': file_sha256(spec), 'errors': ['synthetic blocking camera']})
                raise RuntimeError('Synthetic Blender preflight rejection')
            self.render(command, log, timeout)

        def technical_repair(bundle, directory, diagnostics, config, **kwargs):
            atomic_json(directory/'technical_repair_provenance.json', {'synthetic': True})
            revised = copy.deepcopy(bundle)
            revised['shared_scene']['render']['exposure'] += .25
            return revised

        with patch.object(runner, 'run_stage', side_effect=render_with_rejection) as render_call, \
             patch.object(vision, 'review', side_effect=self.review) as review, \
             patch.object(automatic_repair, 'technical_repair', side_effect=technical_repair) as repair:
            deferred = self.run_phase(base_render_only=True)
            self.assertEqual(deferred['stop_reason'], 'blocking_preflight')
            self.assert_marker('base_render_deferred')
            repair.assert_not_called()
            review.assert_not_called()
            final = self.run_phase(require_analysis=True)
        self.assertEqual((final['status'], final['iteration']), ('needs_review', 'iteration_01'), final)
        self.assertEqual(render_call.call_count, 2)
        repair.assert_called_once()
        review.assert_called_once()


class BaseRenderSelectionTests(unittest.TestCase):
    def save_catalog(self):
        assets.AutomaticAssetBatchTests.save_catalog(self)

    def test_defers_unplaceable_asset_then_resumes_standard_selection_repair(self):
        assets.AutomaticAssetBatchTests.setUp(self)
        self.group = runner.load_groups(self.groups_path)[0]
        self.folder = self.args.output_dir / self.group['scene_id']
        self.args.max_repairs = 1
        self.args.no_review = False
        self.args.pipeline_options = {'scene_wire_format': 'library_layout_v1', 'repair_mode': 'library_layout'}
        self.args.model_configs = {role: None for role in ('analysis', 'review', 'repair')}

        def analyze(scene_id, views, output, **kwargs):
            layout = layouts.fixture()
            layout['scene_id'] = scene_id
            layout['views'] = [{**view, 'source_image': 'input:'+view['id'],
                                'camera': copy.deepcopy(layout['views'][0]['camera'])} for view in views]
            layout['objects'] = [{'id': 'chair', 'category': 'chair', 'xy': [6, 2],
                'target_dimensions_m': [.5, .6, .9], 'rotation_z_deg': 0,
                'support_id': 'floor', 'clearance_m': 0}]
            bundle = vision.normalize_response(library_layout.expand_response(layout), views, scene_id)[0]
            atomic_json(output, bundle)
            atomic_json(output.parent/'initial_layout.json', layout)
            atomic_json(output.parent/'analysis_provenance.json', {'bundle_sha256': file_sha256(output),
                'layout_sha256': file_sha256(output.parent/'initial_layout.json')})
            return bundle

        def repair(layout, bundle, *args, **kwargs):
            self.assertEqual(kwargs['phase'], 'selection')
            repaired = copy.deepcopy(layout)
            repaired['objects'][0]['xy'][0] = 0
            return vision.normalize_response(library_layout.expand_response(repaired), bundle['views'],
                                             repaired['scene_id'])[0], repaired

        with redirect_stdout(StringIO()), patch.object(library_layout, 'analyze', side_effect=analyze) as analyze_call, \
             patch.object(runner, 'run_stage', side_effect=lambda *a: BaseRenderPhaseTests.render(self, *a)) as render, \
             patch.object(vision, 'review', side_effect=lambda *a, **k: BaseRenderPhaseTests.review(self, *a, **k)), \
             patch.object(library_repair, 'repair', side_effect=repair) as repair_call, \
             patch.object(vision, '_analysis_request', side_effect=AssertionError('Unexpected model request')):
            initial = BaseRenderPhaseTests.run_phase(self, analysis_only=True)
            self.assertEqual(initial['status'], 'analysis_ready', initial)
            deferred = BaseRenderPhaseTests.run_phase(self, base_render_only=True)
            self.assertEqual(deferred['stop_reason'], 'library_selection')
            BaseRenderPhaseTests.assert_marker(self, 'base_render_deferred')
            repair_call.assert_not_called()
            render.assert_not_called()
            final = BaseRenderPhaseTests.run_phase(self, require_analysis=True)
        self.assertEqual((final['status'], final['iteration']), ('needs_review', 'iteration_01'), final)
        analyze_call.assert_called_once()
        repair_call.assert_called_once()
        render.assert_called_once()
