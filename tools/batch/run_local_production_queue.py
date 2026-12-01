#!/usr/bin/env python3
"""Run independent photo analysis, offline Blender, and review lanes with local Codex."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[2]
PHASES = {
    'base_render': '--base-render-only',
    'review': '--require-analysis',
    'analysis': '--analysis-only',
}
TERMINAL = {
    'analysis': {'analysis_ready', 'failed'},
    'base_render': {'base_render_ready', 'base_render_deferred', 'failed'},
    'review': {'accepted', 'needs_review', 'generated_unreviewed', 'failed', 'review_failed'},
}
READY = TERMINAL['review'] - {'failed', 'review_failed'}
QUOTA_REJECTION = re.compile(
    r"(?im)^(?:error:\s*)?(?:you[’']ve hit your usage limit\b|"
    r"you have reached your codex usage limit\b)|"
    r"(?im:^error:.*(?:usage_limit_reached|codex_usage_limit_reached)\b)"
)
POLL_SECONDS = 60


class QueueError(RuntimeError):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as file:
        scratch = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
            os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def quota(executable):
    """Return a one-way account fingerprint and sanitized quota fields."""
    with subprocess.Popen([executable, 'app-server'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as child:
        buffer = bytearray()

        def call(method, identifier, params):
            request = {'method': method, 'params': params}
            if identifier is not None:
                request['id'] = identifier
            child.stdin.write(json.dumps(request).encode() + b'\n')
            child.stdin.flush()
            if identifier is None:
                return None
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                newline = buffer.find(b'\n')
                if newline >= 0:
                    raw = bytes(buffer[:newline])
                    del buffer[:newline + 1]
                    reply = json.loads(raw)
                    if reply.get('id') == identifier:
                        if not isinstance(reply.get('result'), dict):
                            raise QueueError('Codex account status is unavailable')
                        return reply['result']
                    continue
                ready, _, _ = select.select([child.stdout], [], [], max(0, deadline - time.monotonic()))
                if not ready:
                    break
                chunk = os.read(child.stdout.fileno(), 65536)
                if not chunk:
                    break
                buffer.extend(chunk)
            raise QueueError('Codex account status query timed out')

        try:
            call('initialize', 1, {'clientInfo': {'name': 'scene-factory-queue', 'version': '1'}})
            call('initialized', None, {})
            account = call('account/read', 2, {'refreshToken': False})
            limits = call('account/rateLimits/read', 3, {})
        except (OSError, ValueError, AttributeError) as exc:
            raise QueueError('Codex account status query failed') from exc
        finally:
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    login = account.get('account') or {}
    identity = limits.get('accountId')
    routing = account.get('workspaceRouting') or {}
    if (not isinstance(login, dict) or login.get('type') != 'chatgpt'
            or not isinstance(routing, dict) or not isinstance(identity, str) or not identity
            or routing.get('chatgptAccountId') != identity):
        raise QueueError('Codex must be signed in to a verifiable ChatGPT account')
    snapshot = limits.get('rateLimits') or {}
    ordinary = limits.get('ordinaryUsageAllowed')
    if type(ordinary) is not bool or not isinstance(snapshot, dict) or not snapshot.get('primary'):
        raise QueueError('This Codex CLI did not return ordinary usage and primary quota')
    windows = [window for key in ('primary', 'secondary') if (window := snapshot.get(key)) is not None]
    for window in windows:
        if not isinstance(window, dict):
            raise QueueError('Codex returned invalid quota limits')
        used, reset = window.get('usedPercent'), window.get('resetsAt')
        if (type(used) not in (int, float) or not 0 <= used <= 100
                or reset is not None and (type(reset) is not int or reset <= 0)):
            raise QueueError('Codex returned invalid quota limits')
    blocked = [window for window in windows if window['usedPercent'] >= 100]
    available = ordinary and not blocked
    reset_windows = [] if available else blocked or windows
    return {
        'account_sha256': hashlib.sha256(identity.encode()).hexdigest(),
        'available': available,
        'next_reset_epoch': max((window.get('resetsAt') or 0 for window in reset_windows), default=0),
    }


def initialize(args):
    root = args.out.resolve()
    supplied_codex = args.codex_bin or os.environ.get('CODEX_BIN') or 'codex'
    executable = shutil.which(supplied_codex)
    if not executable:
        raise QueueError('Codex CLI is unavailable')
    executable = str(Path(executable).absolute())
    version = subprocess.check_output([executable, '--version'], text=True, timeout=15).strip()
    sys.path.insert(0, str(REPO / 'scene_factory'))
    from batch_multiview import load_groups
    from factory_config import load_config
    config_path = args.config.resolve()
    config = load_config(config_path)
    if not config.get('local_codex') or not config.get('local_codex_model'):
        raise QueueError('The configuration must enable local_codex and set local_codex_model')
    if config['pipeline']['scene_wire_format'] != 'library_layout_v1':
        raise QueueError('The local production queue requires library_layout_v1')
    if config['batch']['no_review']:
        raise QueueError('Set batch.no_review to false to use the review lane')
    if config['batch'].get('shared_ledger_dir') is not None:
        raise QueueError('Set batch.shared_ledger_dir to null for a queue-managed workspace')
    groups = load_groups(args.groups)
    photos = {path: digest(path) for path in dict.fromkeys(path for group in groups for path in group['images'])}
    catalog = args.catalog.resolve()
    catalog_sha = digest(catalog)
    if config_path.is_relative_to(root) or catalog.is_relative_to(root) or any(path.is_relative_to(root) for path in photos):
        raise QueueError('Keep the output workspace separate from its inputs')
    root.mkdir(parents=True)
    runtime = root / 'prepared'
    command = [sys.executable, str(REPO / 'tools/batch/run_automatic_retail.py'),
               '--groups', str(args.groups.resolve()), '--catalog', str(catalog),
               '--out', str(runtime), '--config', str(config_path), '--effort', args.effort, '--prepare-only']
    subprocess.run(command, check=True)
    frozen_config_path = runtime / 'runtime/configs/factory.json'
    frozen_config = read_json(frozen_config_path)
    category_profile = frozen_config['asset_library'].get('category_profile')
    if category_profile:
        profile_copy = frozen_config_path.with_name('category_profile.json')
        shutil.copyfile(category_profile, profile_copy)
        frozen_config['asset_library']['category_profile'] = profile_copy.name
        write_json(frozen_config_path, frozen_config)
        manifest = runtime / 'runtime_manifest.json'
        hashes = read_json(manifest)
        for path in (frozen_config_path, profile_copy):
            hashes[str(path.relative_to(runtime))] = digest(path)
        write_json(manifest, hashes)
    frozen = read_json(runtime / 'groups.json')['scenes']
    if len(frozen) != len(groups) or any(
            row != {'scene_id': group['scene_id'], 'images': [str(path) for path in group['images']]}
            for row, group in zip(frozen, groups)):
        raise QueueError('The photo manifest changed during preparation')
    plan = {
        'schema_version': 1, 'codex_bin': executable, 'codex_version': version,
        'codex_sha256': digest(Path(executable)), 'python': sys.executable,
        'model': config['local_codex_model'], 'catalog': str(catalog), 'catalog_sha256': catalog_sha,
        'photos': {str(path): sha for path, sha in photos.items()},
        'concurrency': {
            'analysis': {'workers': args.analysis_workers, 'api_workers': args.analysis_api_workers,
                         'render_workers': 1},
            'base_render': {'workers': args.base_workers, 'api_workers': 1, 'render_workers': 1},
            'review': {'workers': args.review_workers, 'api_workers': 1, 'render_workers': 1},
        },
        'prepared': {name: digest(runtime / name) for name in ('command.json', 'runtime_manifest.json')},
        'waves': [frozen[start:start + args.wave_size] for start in range(0, len(frozen), args.wave_size)],
    }
    write_json(root / 'queue.json', plan)
    print(json.dumps({'status': 'initialized', 'workspace': str(root), 'scenes': len(groups),
                      'waves': len(plan['waves']), 'model': plan['model']}))


def verify_prepared(root, plan):
    if plan['schema_version'] != 1 or plan['python'] != sys.executable:
        raise QueueError('Use the Python executable that initialized this workspace')
    executable = Path(plan['codex_bin'])
    if digest(executable) != plan['codex_sha256']:
        raise QueueError('The frozen Codex executable or wrapper changed')
    version = subprocess.check_output([str(executable), '--version'], text=True, timeout=15).strip()
    if version != plan['codex_version']:
        raise QueueError('The frozen Codex CLI version changed')
    if digest(Path(plan['catalog'])) != plan['catalog_sha256']:
        raise QueueError('The external asset catalog changed')
    runtime = root / 'prepared'
    for name, sha in plan['prepared'].items():
        if digest(runtime / name) != sha:
            raise QueueError(f'Frozen production file changed: {name}')
    for path, sha in read_json(runtime / 'runtime_manifest.json').items():
        file = (runtime / path).resolve()
        if not file.is_relative_to(runtime) or digest(file) != sha:
            raise QueueError(f'Frozen production file changed: {path}')
    command = read_json(runtime / 'command.json')
    if command[:2] != [sys.executable, str(runtime / 'runtime/scene_factory/batch_multiview.py')]:
        raise QueueError('The frozen workspace has an unexpected entry point')
    return command


def queue_status(plan, state):
    result = {'status': state.get('status', 'initialized'), 'reason': state.get('reason'),
              'model': plan['model'], 'scenes': sum(map(len, plan['waves']))}
    result['phases'] = {
        phase: dict(Counter(value for outcomes in state['waves'] for value in outcomes[phase].values()))
        for phase in PHASES
    }
    result['active'] = state.get('active', {})
    result['next_reset_epoch'] = state.get('next_reset_epoch')
    return result


def initial_state(plan, plan_sha):
    return {'schema_version': 1, 'plan_sha256': plan_sha,
            'waves': [{phase: {} for phase in PHASES} for _ in plan['waves']],
            'launches': {}, 'quota_retries': {}, 'account_sha256': None}


def ready_wave(plan, state, phase):
    for index, rows in enumerate(plan['waves']):
        outcomes = state['waves'][index]
        pending = [row for row in rows if row['scene_id'] not in outcomes[phase]]
        if not pending:
            continue
        if phase == 'analysis':
            return index, pending
        if len(outcomes['analysis']) < len(rows):
            continue
        if phase == 'review' and len(outcomes['base_render']) < len(rows):
            continue
        skipped = {row['scene_id']: 'analysis_failed' for row in pending
                   if outcomes['analysis'][row['scene_id']] != 'analysis_ready'}
        outcomes[phase].update(skipped)
        pending = [row for row in pending if row['scene_id'] not in skipped]
        if pending:
            return index, pending
    return None


def phase_outcomes(folder, phase, ids, started_ns):
    summary_path = folder / 'summary.json'
    summary = (read_json(summary_path) if summary_path.is_file()
               and summary_path.stat().st_mtime_ns >= started_ns else None)
    if summary is None or summary['run_state'] != 'completed':
        return None
    outcomes = {row['scene_id']: row['status'] for row in summary['scenes'] if row['scene_id'] in ids}
    if set(outcomes) != set(ids) or set(outcomes.values()) - TERMINAL[phase]:
        raise QueueError('Native phase did not commit a terminal status for each scheduled scene')
    for scene_id, status in outcomes.items():
        if status == 'analysis_ready':
            scene = folder / scene_id
            provenance = read_json(scene / 'analysis_provenance.json')
            if provenance['scene_id'] != scene_id or any(
                    digest(scene / filename) != provenance[field] for filename, field in (
                        ('initial_bundle.json', 'bundle_sha256'), ('initial_layout.json', 'layout_sha256'))):
                raise QueueError(f'Native analysis checkpoint changed: {scene_id}')
        if status in {'base_render_ready', 'base_render_deferred'}:
            marker = read_json(folder / scene_id / 'base_render_status.json')
            if marker['scene_id'] != scene_id or marker['status'] != status:
                raise QueueError(f'Native base render checkpoint changed: {scene_id}')
    return outcomes


def rejected_receipt(scene, started_ns):
    found = []
    for receipt in scene.rglob('*.codex.json'):
        if receipt.stat().st_mtime_ns < started_ns or read_json(receipt).get('status') != 'incomplete':
            continue
        prefix = receipt.name.removesuffix('.codex.json')
        log = receipt.with_name(prefix + '.log')
        if receipt.with_name(prefix + '.raw.json').exists() or not log.is_file():
            continue
        if QUOTA_REJECTION.search(log.read_text(encoding='utf-8', errors='replace')):
            found.append(receipt)
    return found[0] if len(found) == 1 else None


def prepare_retry(folder, record):
    relative = Path(record['receipt'])
    if relative.is_absolute() or '..' in relative.parts:
        raise QueueError('Invalid quota-rejection receipt path')
    receipt = folder / relative
    archive = folder.parent / 'quota-rejections' / relative
    if archive.is_file() and digest(archive) == record['sha256']:
        return
    if archive.exists() or digest(receipt) != record['sha256']:
        raise QueueError('The checkpointed quota-rejection receipt changed')
    archive.parent.mkdir(parents=True, exist_ok=True)
    os.replace(receipt, archive)


def run(root, *, no_wait):
    plan_path = root / 'queue.json'
    state_path = root / 'state.json'
    plan = read_json(plan_path)
    plan_sha = digest(plan_path)
    state = read_json(state_path) if state_path.is_file() else initial_state(plan, plan_sha)
    if state['schema_version'] != 1 or state['plan_sha256'] != plan_sha:
        raise QueueError('The saved queue plan changed')
    command = verify_prepared(root, plan)
    active = {}
    env = {**os.environ, 'CODEX_BIN': plan['codex_bin']}
    last_quota = None
    quota_retry_at = 0
    quota_reason = None
    disk_pause = None

    def save(status='running', reason=None, reset=None):
        state.update(status=status, reason=reason, next_reset_epoch=reset,
                     active={phase: {'wave': index + 1, 'pid': child.pid, 'scenes': len(ids)}
                             for phase, (child, index, ids, _) in active.items()})
        write_json(state_path, state)

    def check_quota():
        nonlocal last_quota
        last_quota = None
        limits = quota(plan['codex_bin'])
        if state['account_sha256'] and limits['account_sha256'] != state['account_sha256']:
            raise QueueError('Restore the ChatGPT account bound to this workspace')
        if state['account_sha256'] is None:
            state['account_sha256'] = limits['account_sha256']
            save()
        last_quota = limits
        return limits

    def wave_dir(index):
        return root / 'waves' / f'{index + 1:05d}'

    def launch(phase, index, rows, lock_fd):
        if digest(Path(plan['catalog'])) != plan['catalog_sha256']:
            raise QueueError('The external asset catalog changed')
        directory = wave_dir(index)
        directory.mkdir(parents=True, exist_ok=True)
        batch = directory / 'batch'
        for photo in dict.fromkeys(photo for row in rows for photo in row['images']):
            if digest(Path(photo)) != plan['photos'][photo]:
                raise QueueError(f'Original photo changed: {photo}')
        ids = [row['scene_id'] for row in rows]
        for scene_id in ids:
            record = state['quota_retries'].get(f'{phase}:{scene_id}')
            if record:
                prepare_retry(batch, record)
        manifest = directory / f'{phase}.groups.json'
        write_json(manifest, {'schema_version': 1, 'scenes': rows})
        args = list(command)
        for flag, value in (('--groups', manifest), ('--output-dir', batch)):
            args[args.index(flag) + 1] = str(value)
        args.append(PHASES[phase])
        for name, limit in plan['concurrency'][phase].items():
            args.extend(('--' + name.replace('_', '-'), str(limit)))
        with (directory / f'{phase}.log').open('ab') as log:
            started_ns = time.time_ns()
            state['launches'][phase] = {'index': index, 'ids': ids, 'started_ns': started_ns}
            save()
            child = subprocess.Popen(args, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                     pass_fds=(lock_fd,))
        active[phase] = (child, index, ids, started_ns)
        save()

    def checkpoint(phase, index, ids, started_ns, *, recovering=False):
        nonlocal quota_retry_at, quota_reason
        batch = wave_dir(index) / 'batch'
        outcomes = phase_outcomes(batch, phase, ids, started_ns)
        if outcomes is None:
            if recovering:
                state['launches'].pop(phase)
                return
            raise QueueError(f'{phase} wave {index + 1} did not produce a current completed summary; see its log')
        if phase != 'base_render':
            failures = [scene for scene, value in outcomes.items() if value in {'failed', 'review_failed'}]
            candidates = {
                scene: receipt for scene in failures if f'{phase}:{scene}' not in state['quota_retries']
                and (receipt := rejected_receipt(batch / scene, started_ns)) is not None
            }
            if candidates:
                try:
                    limits = check_quota()
                    quota_reason = None
                except QueueError as exc:
                    limits = {}
                    quota_reason = str(exc)
                retry_after = max(int(time.time()) + POLL_SECONDS, limits.get('next_reset_epoch', 0))
                quota_retry_at = time.time() + POLL_SECONDS
                for scene, receipt in candidates.items():
                    state['quota_retries'][f'{phase}:{scene}'] = {
                        'receipt': str(receipt.relative_to(batch)), 'sha256': digest(receipt),
                        'next_reset_epoch': retry_after,
                    }
                    outcomes.pop(scene)
        state['waves'][index][phase].update(outcomes)
        state['launches'].pop(phase)
        save()

    with (root / '.queue.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise QueueError('The workspace already has an active queue') from None
        # Another owner may have recorded progress before this process acquired the lock.
        if state_path.is_file():
            state = read_json(state_path)
            if state['plan_sha256'] != plan_sha:
                raise QueueError('The saved queue plan changed')
        save()
        try:
            # A child holds the inherited queue lock until it exits. Reconcile its
            # summary with the original launch time before issuing any new command.
            for phase, launch_info in list(state['launches'].items()):
                checkpoint(phase, **launch_info, recovering=True)
            save()
            while True:
                for phase, (child, index, ids, started_ns) in list(active.items()):
                    code = child.poll()
                    if code is None:
                        continue
                    active.pop(phase)
                    if code == 75:
                        disk_pause = f'{phase} wave {index + 1} reached the native free-space limit'
                        continue
                    if code not in (0, 1):
                        raise QueueError(f'{phase} wave {index + 1} stopped with exit {code}; see its log')
                    checkpoint(phase, index, ids, started_ns)
                if disk_pause:
                    save('draining' if active else 'paused_disk_space', disk_pause)
                    if not active:
                        return 75
                    time.sleep(1)
                    continue
                waiting_for_quota = False
                next_reset = None
                for phase in PHASES:
                    if phase in active or (pending := ready_wave(plan, state, phase)) is None:
                        continue
                    index, rows = pending
                    # The native batch takes one lock for each output; phases can only overlap across waves.
                    if any(running_index == index for _, running_index, _, _ in active.values()):
                        continue
                    if phase != 'base_render':
                        deferred_until = max((state['quota_retries'].get(f"{phase}:{row['scene_id']}", {})
                                              .get('next_reset_epoch', 0) for row in rows), default=0)
                        now = time.time()
                        if now >= quota_retry_at:
                            try:
                                limits = check_quota()
                                quota_reason = None
                            except QueueError as exc:
                                quota_reason = str(exc)
                                limits = None
                                last_quota = None
                            if limits is None or not limits['available']:
                                quota_retry_at = now + POLL_SECONDS
                        if last_quota is None or not last_quota['available'] or now < deferred_until:
                            waiting_for_quota = True
                            next_reset = max(next_reset or 0, deferred_until,
                                             (last_quota or {}).get('next_reset_epoch', 0)) or None
                            continue
                    launch(phase, index, rows, lock.fileno())
                if active:
                    time.sleep(1)
                    continue
                if waiting_for_quota:
                    save('paused_quota', quota_reason or 'Waiting for ordinary Codex quota', next_reset)
                    if no_wait:
                        return 75
                    time.sleep(max(1, min(POLL_SECONDS, quota_retry_at - time.time() if next_reset is None
                                         else next_reset - time.time())))
                    continue
                summary = queue_status(plan, state)
                not_ready = summary['scenes'] - sum(summary['phases']['review'].get(status, 0) for status in READY)
                save('needs_recovery' if not_ready else 'completed')
                print(json.dumps(queue_status(plan, state), ensure_ascii=False))
                return 1 if not_ready else 0
        except (Exception, KeyboardInterrupt) as exc:
            for child, _, _, _ in active.values():
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
            for child, _, _, _ in active.values():
                child.wait()
            active.clear()
            save('interrupted' if isinstance(exc, KeyboardInterrupt) else 'paused', str(exc) or None)
            if isinstance(exc, KeyboardInterrupt):
                return 130
            raise


def bounded(minimum, maximum):
    def parse(text):
        value = int(text)
        if not minimum <= value <= maximum:
            raise argparse.ArgumentTypeError(f'expected {minimum} through {maximum}')
        return value
    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    init = commands.add_parser('init', help='Freeze the inputs and split into wave-sized photo manifests')
    init.add_argument('--groups', required=True, type=Path)
    init.add_argument('--catalog', required=True, type=Path)
    init.add_argument('--config', required=True, type=Path)
    init.add_argument('--codex-bin', help='Executable or stable wrapper (default CODEX_BIN or codex on PATH)')
    init.add_argument('--effort', choices=('low', 'medium', 'high'), default='medium')
    init.add_argument('--wave-size', type=bounded(1, 1000), default=8)
    init.add_argument('--analysis-workers', type=bounded(1, 12), default=5, help='Analysis scene workers (default 5)')
    init.add_argument('--analysis-api-workers', type=bounded(1, 32), default=4,
                      help='Concurrent model calls in the analysis lane (default 4)')
    init.add_argument('--base-workers', type=bounded(1, 12), default=2,
                      help='Base scene workers sharing one Blender slot (default 2)')
    init.add_argument('--review-workers', type=bounded(1, 12), default=4,
                      help='Scene workers sharing one review model and one repair Blender slot (default 4)')
    run_queue = commands.add_parser('run', help='Run or resume a frozen workspace')
    run_queue.add_argument('--no-wait', action='store_true', help='Exit after local work drains if Codex quota pauses')
    status = commands.add_parser('status', help='Read the workspace progress without starting tasks')
    for command in (init, run_queue, status):
        command.add_argument('--out', required=True, type=Path, help='Queue workspace outside the checkout')
    args = parser.parse_args()
    root = args.out.resolve()
    try:
        if root.is_relative_to(REPO):
            raise QueueError('Choose an output workspace outside the source checkout')
        if args.action == 'init':
            initialize(args)
        elif args.action == 'run':
            return run(root, no_wait=args.no_wait)
        else:
            plan_path = root / 'queue.json'
            plan = read_json(plan_path)
            state_path = root / 'state.json'
            state = read_json(state_path) if state_path.is_file() else initial_state(plan, digest(plan_path))
            print(json.dumps(queue_status(plan, state), ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError, QueueError, subprocess.SubprocessError) as exc:
        print(f'Production queue: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
