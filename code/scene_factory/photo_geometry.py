"""Receipt-bound photo measurements for the asset-library batch pipeline."""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time

from batch import atomic_json, canonical_bytes, file_sha256, read_json

DEFAULTS = {'enabled': False, 'max_edge': 1000, 'max_keypoints': 4500,
            'min_registered_views': 3, 'min_points3d': 100,
            'max_reprojection_error_px': 3.0, 'timeout_seconds': 600, 'threads': 4,
            'feature_device': 'cpu', 'use_camera_priors': True, 'use_layout_evidence': True}
WEIGHTS = ('superpoint_v1.pth', 'superpoint_lightglue_v0-1_arxiv.pth')
FILES = ('photo_geometry.py', 'photo_geometry_worker.py', 'photo_geometry_alignment.py')
EVIDENCE_FILE = 'photo_geometry.json'
RECEIPT_FILE = 'receipt.json'
SEED = 166
_solver_slot = threading.BoundedSemaphore(1)


def runtime_identity(options):
    """Resolve actual package and model weights without importing native runtimes."""
    try:
        packages = {key: metadata.version(key) for key in
                    ('pycolmap', 'torch', 'torchvision', 'lightglue', 'opencv-python', 'numpy', 'Pillow')}
        lightglue_source = metadata.distribution('lightglue').read_text('direct_url.json')
    except metadata.PackageNotFoundError as exc:
        raise ValueError('Photo geometry requires requirements-photo-geometry.txt: missing ' + exc.name) from None
    cache = Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache')
    torch_home = Path(os.environ.get('TORCH_HOME') or cache/'torch').expanduser()
    directory = Path(os.environ.get('SCENE_FACTORY_PHOTO_WEIGHTS_DIR') or torch_home/'hub'/'checkpoints')
    weights = {name: (directory/name).expanduser().resolve() for name in WEIGHTS}
    if any(not path.is_file() for path in weights.values()):
        raise ValueError('Photo geometry weights not found: ' + ', '.join(str(p) for p in weights.values() if not p.is_file()))
    return {'packages': packages, 'lightglue_source': lightglue_source,
            'python': platform.python_version(), 'platform': platform.platform(),
            'implementation_sha256': {name: file_sha256(Path(__file__).with_name(name)) for name in FILES},
            'weights': {name: {'path': str(path), 'sha256': file_sha256(path)} for name, path in weights.items()},
            'feature_device': options['feature_device']}


def identity(scene_id, views, original_sources, options, runtime):
    if len(views) != len(original_sources):
        raise ValueError('Photo geometry input count differs from photo group')
    photos = []
    for view, original in zip(views, original_sources):
        path = Path(view['source_image'])
        if [view['width'], view['height']] != original['dimensions']:
            raise ValueError('Normalized photo dimensions differ from the source')
        photos.append({'view_id': view['id'], 'reference': str(path.resolve()),
                       'reference_sha256': file_sha256(path), 'size': original['dimensions'],
                       'source': original['path'], 'source_sha256': original['sha256']})
    return {'schema_version': 1, 'scene_id': scene_id, 'photos': photos, 'options': options,
            'runtime': runtime, 'seed': SEED}


def _digest(payload):
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def _inventory(directory):
    return {str(path.relative_to(directory)): file_sha256(path)
            for path in sorted(directory.rglob('*')) if path.is_file() and path.name != RECEIPT_FILE}


def _reference(directory, receipt, report):
    return {'file': directory.name + '/' + EVIDENCE_FILE,
            'sha256': receipt['artifacts'][EVIDENCE_FILE], 'input_sha256': receipt['input_sha256'],
            'status': report['status']}


def _load_receipt(directory):
    receipt = read_json(directory/RECEIPT_FILE)
    inputs = read_json(directory/'inputs.json')
    if (directory.is_symlink() or any(path.is_symlink() for path in directory.rglob('*')) or
            receipt.get('input_sha256') != _digest(inputs) or receipt.get('artifacts') != _inventory(directory)):
        raise ValueError('Photo geometry evidence or inputs changed; use a new output directory')
    return inputs, receipt


def _transport_identity(inputs):
    return {**inputs, 'photos': [{k:v for k,v in photo.items() if k != 'reference'} for photo in inputs['photos']]}


def _import_stage(source, partial, inputs):
    source_inputs, receipt = _load_receipt(source)
    if _transport_identity(source_inputs) != _transport_identity(inputs):
        raise ValueError('Photo geometry cache does not match the current original photos or runtime')
    for name, digest in receipt['artifacts'].items():
        if name == 'inputs.json':
            continue  # Bind the copied evidence to the current reference paths.
        dest = partial/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/name, dest)
        if file_sha256(dest) != digest:
            raise ValueError('Photo geometry cache changed during import')


def _run_solver(directory, logfile, timeout, check_interrupted):
    worker = Path(__file__).with_name('photo_geometry_worker.py')
    logfile = Path(logfile)
    with logfile.open('ab') as log:
        log.write(b'\nPhoto geometry attempt\n')
        log.flush()
        with subprocess.Popen([sys.executable, str(worker), str(directory)], stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True) as process:
            deadline = time.monotonic() + timeout
            try:
                while process.poll() is None:
                    check_interrupted()
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f'Photo geometry exceeded {timeout}s; see {logfile.name}')
                    try:
                        process.wait(timeout=min(0.5, max(0.01, deadline-time.monotonic())))
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            if process.returncode:
                raise RuntimeError(f'Photo geometry worker exited {process.returncode}; see {logfile.name}')


def prepare(scene_id, views, original_sources, directory, options, runtime, *,
            check_interrupted=lambda: None, require_cached=False, reuse_from=None):
    """Commit compact evidence last, and validate all dependencies on resume.

    The caller holds the existing per-scene job lock. A transient solver failure
    leaves no committed evidence and never silently changes a model request.
    """
    directory = Path(directory)
    inputs = identity(scene_id, views, original_sources, options, runtime)
    input_digest = _digest(inputs)
    partial = directory.with_name('.' + directory.name + '.partial')
    if directory.is_symlink() or partial.is_symlink():
        raise ValueError('Photo geometry stage directories must not be symlinks')
    if directory.exists():
        recorded, receipt = _load_receipt(directory)
        if recorded != inputs:
            raise ValueError('Photo geometry evidence or inputs changed; use a new output directory')
        report = read_json(directory/EVIDENCE_FILE)
        return report, _reference(directory, receipt, report), True
    if require_cached:
        raise ValueError('Photo geometry evidence is missing for the existing analysis; use a new output directory')
    if partial.exists():
        shutil.rmtree(partial)
    check_interrupted()
    partial.mkdir()
    try:
        atomic_json(partial/'inputs.json', inputs)
        if reuse_from is not None and reuse_from.is_dir():
            _import_stage(reuse_from, partial, inputs)
        elif len(views) < options['min_registered_views']:
            atomic_json(partial/EVIDENCE_FILE, {
                'schema_version': 1, 'scene_id': scene_id, 'status': 'needs_review',
                'reason': 'too_few_input_views', 'metric_scale_known': False, 'components': [],
                'registered_views': [], 'unregistered_views': [v['id'] for v in views],
                'camera_priors': [], 'plane_candidates': []})
        else:
            while not _solver_slot.acquire(timeout=.2):
                check_interrupted()
            try:
                check_interrupted()
                _run_solver(partial, directory.with_suffix('.log'), options['timeout_seconds'], check_interrupted)
            finally:
                _solver_slot.release()
        check_interrupted()
        if (inputs != identity(scene_id, views, original_sources, options, runtime) or
                any(file_sha256(photo['source']) != photo['source_sha256'] for photo in inputs['photos'])):
            raise ValueError('Source image changed during photo geometry estimation')
        report = read_json(partial/EVIDENCE_FILE)
        if report.get('scene_id') != scene_id or report.get('status') not in ('usable', 'needs_review'):
            raise ValueError('Invalid photo geometry worker result')
        receipt = {'schema_version': 1, 'input_sha256': input_digest, 'artifacts': _inventory(partial)}
        atomic_json(partial/RECEIPT_FILE, receipt)
        partial.rename(directory)
    finally:
        if partial.exists():
            shutil.rmtree(partial)
    return report, _reference(directory, receipt, report), False


def check_analysis(folder, reference):
    if reference is None:
        return
    path = folder/reference['file']
    provenance = read_json(folder/'analysis_provenance.json')
    if not path.is_file() or file_sha256(path) != reference['sha256'] or provenance.get('photo_geometry') != reference:
        raise ValueError('Analysis does not match its committed photo geometry evidence')


def request_room_frame(context):
    if context is None or not context[2]['use_camera_priors']:
        return False
    report = context[0]
    rows = report['camera_priors']
    return (report['status'] == 'usable' and len(rows) >= context[2]['min_registered_views']
            and report.get('relative_frame', {}).get('up_usable_for_metric_alignment', False)
            and all({'center', 'forward', 'roll_degrees'} <= row.keys() for row in rows))


def prompt_section(context):
    """Expose bounded measurements, not local files or raw feature/point data."""
    if context is None:
        return ''
    report, ref, options = context
    keys = ('status', 'reason', 'registered_views', 'unregistered_views', 'components',
            'metric_scale_known', 'relative_frame', 'camera_priors', 'plane_candidates')
    summary = {key: report[key] for key in keys if key in report}
    if not options['use_layout_evidence']:
        summary.pop('plane_candidates', None)
    if not options['use_camera_priors']:
        summary.pop('relative_frame', None)
        summary.pop('camera_priors', None)
    summary['evidence_sha256'] = ref['sha256']
    instructions = '''
PHOTO GEOMETRY (measurements, not metric coordinates):
When camera_priors are present, they are one connected component of feature tracks.
Use its relative camera order, directions and effective lens_mm to reason about the
same physical storefront, fixture rows, cross-aisles and occlusions in the originals.
XYZ, when present, is an approximate Z-up frame with arbitrary origin, yaw and scale.
Align all registered camera centres and directions to the room jointly: choose one
positive scale s, yaw t about +Z, and translation T. For each centre use
X=T_x+s*(cos(t)*x-sin(t)*y), Y=T_y+s*(sin(t)*x+cos(t)*y), Z=T_z+s*z.
Rotate each forward vector by the same yaw and add it to its transformed centre
for the target. Do not use a separate scale or placement for each registered view.
If up_usable_for_metric_alignment is false, treat only relative order and
angular differences as hints; do not copy the approximate heights and roll.
Otherwise preserve measured roll where supplied and calculate position and target
from the same transform before placing fixtures. Set the room axes to make the
visible fixture rows and approach directions understandable. A photographer's
path can run across a storefront or alongside a fixture row while pointing
mostly perpendicular to the path; do not confuse travel with viewing direction.
Check where all camera centers and optical directions sit against the actual
approach, walkable floor, walls and fixture sides shown in the photos.
The lens_mm estimate fits a pinhole only over observed feature pixels, so allow
visual review to catch lens distortion or outliers. Unregistered views have no
measured position in this frame: estimate them from their own photos and visible
landmarks only. Other components have independent axes; do not merge them by
numbering. Plane candidates are unlabelled surface traces (possibly merchandise),
not wall coordinates, room bounds, or floor elevations. Use them only in concert
with repeated floor lines, ceiling edges and fixture evidence in the photos.
Use known-type asset dimensions only as a scale prior. No absolute scale was
measured. Record conflicts and uncertain views. The final scene is editable
architecture and library fixtures; never render the tracks or a photo backdrop.
'''
    if request_room_frame(context):
        instructions += '''The photo_room_frame field is the only way to place the measured cameras in the store.
Use one estimated scale_m_per_baseline, yaw_degrees, and translation_m for the whole component.
Set apply=true only if the transformed trajectory and view directions explain the storefront, aisles
and distinctive fixtures shown across the original photos. First calculate transformed centres and
aim directions, then place fixtures and walls relative to those cameras. In a registered view the
ordinary camera fields are for fallback only: infer the same side of the entrance as the photo and
do not separately optimize its orientation. The local program computes its actual pose. If no one
room frame explains the photographs, use apply=false and record why in assumptions.
'''
    return instructions + canonical_bytes(summary).decode() + '\n'
