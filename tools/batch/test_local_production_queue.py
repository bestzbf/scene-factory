import hashlib
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import run_local_production_queue as queue


ENGINE = r'''
import hashlib
import json
from pathlib import Path
import sys


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


args = sys.argv[1:]
manifest = Path(args[args.index('--groups') + 1])
folder = Path(args[args.index('--output-dir') + 1])
phase = next(arg for arg in args if arg in ('--analysis-only', '--base-render-only', '--require-analysis'))
rows = []
for row in json.loads(manifest.read_text())['scenes']:
    scene = folder / row['scene_id']
    scene.mkdir(parents=True, exist_ok=True)
    record = {'scene_id': row['scene_id']}
    if phase == '--analysis-only':
        for name in ('initial_bundle.json', 'initial_layout.json'):
            write(scene / name, {})
        sha = hashlib.sha256(b'{}').hexdigest()
        write(scene / 'analysis_provenance.json', {**record, 'bundle_sha256': sha, 'layout_sha256': sha})
        result = 'analysis_ready'
    elif phase == '--base-render-only':
        assert (scene / 'analysis_provenance.json').is_file()
        result = 'base_render_ready'
        write(scene / 'base_render_status.json', {**record, 'status': result})
    else:
        assert (scene / 'base_render_status.json').is_file()
        result = 'accepted'
    rows.append({**record, 'status': result})
write(folder / 'summary.json', {'run_state': 'completed', 'scenes': rows})
print(phase)
'''


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.engine = self.root / 'engine.py'
        self.engine.write_text(ENGINE)
        photos = [self.root / f'{name}.jpg' for name in ('first', 'second')]
        for photo in photos:
            photo.write_bytes(b'fixture')
        catalog = self.root / 'catalog.json'
        queue.write_json(catalog, {})
        source_hash = hashlib.sha256(b'fixture').hexdigest()
        self.plan = {
            'codex_bin': '/offline/test/codex', 'model': 'fixture-model',
            'catalog': str(catalog), 'catalog_sha256': queue.digest(catalog),
            'photos': {str(path): source_hash for path in photos},
            'concurrency': {phase: {'workers': 1, 'api_workers': 1, 'render_workers': 1}
                            for phase in queue.PHASES},
            'waves': [[{'scene_id': photo.stem, 'images': [str(photo)]}] for photo in photos],
        }
        self.plan_path = self.root / 'queue.json'
        queue.write_json(self.plan_path, self.plan)
        native = patch.object(queue, 'verify_prepared', return_value=[
            sys.executable, str(self.engine), '--groups', 'frozen.json', '--output-dir', 'unused'])
        native.start()
        self.addCleanup(native.stop)

    def test_runs_native_phases_in_order_and_skips_completed_work(self):
        available = {'account_sha256': 'account-one', 'available': True, 'next_reset_epoch': 0}
        with patch.object(queue, 'quota', return_value=available):
            self.assertEqual(queue.run(self.root, no_wait=True), 0)
        state = queue.read_json(self.root / 'state.json')
        self.assertEqual(queue.queue_status(self.plan, state)['phases'], {
            'analysis': {'analysis_ready': 2}, 'base_render': {'base_render_ready': 2}, 'review': {'accepted': 2},
        })
        with patch.object(queue, 'quota', side_effect=AssertionError('completed queue contacted Codex')):
            self.assertEqual(queue.run(self.root, no_wait=True), 0)

    def test_offline_render_continues_when_account_is_changed_and_can_resume(self):
        # Freeze one prepared scene at the boundary immediately after photo analysis.
        first_wave = self.root / 'waves/00001/batch/first'
        first_wave.mkdir(parents=True)
        queue.write_json(first_wave / 'analysis_provenance.json', {'scene_id': 'first'})
        state = queue.initial_state(self.plan, queue.digest(self.plan_path))
        state['waves'][0]['analysis']['first'] = 'analysis_ready'
        state['account_sha256'] = 'account-one'
        queue.write_json(self.root / 'state.json', state)
        wrong_account = {'account_sha256': 'account-two', 'available': True, 'next_reset_epoch': 0}
        with patch.object(queue, 'quota', return_value=wrong_account):
            self.assertEqual(queue.run(self.root, no_wait=True), 75)
        self.assertTrue((first_wave / 'base_render_status.json').is_file())
        state = queue.read_json(self.root / 'state.json')
        self.assertEqual(state['waves'][0]['base_render']['first'], 'base_render_ready')
        self.assertEqual(state['waves'][0]['review'], {})
        self.assertIn('Restore the ChatGPT account', state['reason'])
        right_account = {**wrong_account, 'account_sha256': 'account-one'}
        with patch.object(queue, 'quota', return_value=right_account):
            self.assertEqual(queue.run(self.root, no_wait=True), 0)
        log = self.root / 'waves/00001/base_render.log'
        self.assertEqual(log.read_text().count('--base-render-only'), 1)

    def test_only_unambiguous_quota_rejections_without_output_can_be_archived(self):
        batch = self.root / 'batch'
        scene = batch / 'fixture'
        scene.mkdir(parents=True)
        started_ns = time.time_ns()
        receipt = scene / 'initial_bundle.codex.json'
        queue.write_json(receipt, {'status': 'incomplete'})
        log = scene / 'initial_bundle.log'
        log.write_text('ordinary transport error\n')
        self.assertIsNone(queue.rejected_receipt(scene, started_ns))
        log.write_text('ERROR: usage_limit_reached\n')
        self.assertEqual(queue.rejected_receipt(scene, started_ns), receipt)
        raw = scene / 'initial_bundle.raw.json'
        queue.write_json(raw, {})
        self.assertIsNone(queue.rejected_receipt(scene, started_ns))
        raw.unlink()
        record = {'receipt': str(receipt.relative_to(batch)), 'sha256': queue.digest(receipt)}
        queue.prepare_retry(batch, record)
        queue.prepare_retry(batch, record)
        self.assertFalse(receipt.is_file())
        self.assertEqual(queue.digest(self.root / 'quota-rejections' / record['receipt']), record['sha256'])

    def test_recovers_quota_rejection_after_the_supervisor_stops(self):
        batch = self.root / 'waves/00001/batch'
        scene = batch / 'first'
        scene.mkdir(parents=True)
        started_ns = time.time_ns()
        receipt = scene / 'initial_bundle.codex.json'
        queue.write_json(receipt, {'status': 'incomplete'})
        (scene / 'initial_bundle.log').write_text('ERROR: usage_limit_reached\n')
        queue.write_json(batch / 'summary.json', {'run_state': 'completed',
                         'scenes': [{'scene_id': 'first', 'status': 'failed'}]})
        self.assertIsNone(queue.phase_outcomes(batch, 'analysis', ['first'], time.time_ns()))
        state = queue.initial_state(self.plan, queue.digest(self.plan_path))
        state['launches']['analysis'] = {'index': 0, 'ids': ['first'], 'started_ns': started_ns}
        state['account_sha256'] = 'account-one'
        queue.write_json(self.root / 'state.json', state)
        blocked = {'account_sha256': 'account-one', 'available': False, 'next_reset_epoch': 0}
        with patch.object(queue, 'quota', return_value=blocked):
            self.assertEqual(queue.run(self.root, no_wait=True), 75)
        state = queue.read_json(self.root / 'state.json')
        self.assertEqual(state['launches'], {})
        self.assertEqual(state['waves'][0]['analysis'], {})
        self.assertIn('analysis:first', state['quota_retries'])
        self.assertTrue(receipt.exists())


if __name__ == '__main__':
    unittest.main()
