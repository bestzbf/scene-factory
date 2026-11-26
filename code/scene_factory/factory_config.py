"""Strict, credential-free configuration for the batch factory."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re

if __package__:
    from . import _enable_legacy_imports
    _enable_legacy_imports()

from model_api import normalize_config as normalize_model
from model_api import public_config as public_model
from photo_geometry import DEFAULTS as PHOTO_GEOMETRY_DEFAULTS

BATCH_DEFAULTS = {'workers': 3, 'api_workers': 2, 'render_workers': 1, 'max_repairs': 0, 'no_review': True,
                  'vision_timeout': 900, 'render_timeout': 1800, 'min_free_disk_bytes': 0,
                  'shared_ledger_dir': None}
RENDER_DEFAULTS = {'max_edge': 1280, 'samples': 96, 'device': 'AUTO',
                   'appearance_policy': 'photo_reconstruction', 'tone_match': 'reference'}
PIPELINE_DEFAULTS = {'analysis_mode': 'monolithic', 'repair_mode': 'typed',
                     'validation_retries': 1, 'repair_stagnation_patience': 2, 'staged': {},
                     'scene_wire_format': 'canonical', 'retail_optimization': None,
                     'library_max_categories': 256, 'photo_retail_details': False,
                     'camera_anchors': False, 'photo_geometry': {}}
ASSET_LIBRARY_DEFAULTS = {'catalog': None, 'bindings': None, 'preview': False,
                          'auto_bind': False, 'selection': {}}


def _object(value, allowed, label):
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a JSON object')
    if set(value) - set(allowed):
        raise ValueError(f'{label} contains unknown fields; credentials belong in environment variables, not config')
    return value


def _integer(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{label} must be an integer between {low} and {high}')
    return value


def normalize_config(data, base_dir=None):
    """Return a normalized independent config; never inspect environment values.

    ``base_dir`` is the config file's directory; a relative category profile is resolved against it.
    """
    _object(data, ('schema_version', 'models', 'local_codex', 'local_codex_model', 'batch', 'render', 'pipeline', 'asset_library', 'budget', 'batch_budget'), 'config')
    if type(data.get('schema_version')) is not int or data['schema_version'] != 1:
        raise ValueError('config requires schema_version=1')
    local_codex = data.get('local_codex', False)
    if type(local_codex) is not bool:
        raise ValueError('local_codex must be true or false')
    cli_model = data.get('local_codex_model')
    if cli_model is not None and (not local_codex or not isinstance(cli_model, str)
                                  or not re.fullmatch(r'[\w][\w.-]{0,79}', cli_model, re.ASCII)):
        raise ValueError('local_codex_model requires local_codex=true and a model identifier')
    if local_codex:
        if data.get('models') not in (None, {}, {'analysis': None, 'review': None, 'repair': None}):
            raise ValueError('local_codex=true cannot be combined with API model configs')
        normalized_models = {'analysis': None, 'review': None, 'repair': None}
    else:
        models = _object(data.get('models'), ('analysis', 'review', 'repair'), 'models')
        if 'analysis' not in models:
            raise ValueError('models.analysis is required')
        normalized_models = {}
        for role, value in models.items():
            if not isinstance(value, dict) or not value.get('base_url'):
                raise ValueError(f'models.{role}.base_url must be explicitly configured with your provider URL')
            normalized_models[role] = normalize_model(value)
        normalized_models.setdefault('review', copy.deepcopy(normalized_models['analysis']))
        normalized_models.setdefault('repair', copy.deepcopy(normalized_models['review']))
    batch = {**BATCH_DEFAULTS, **_object(data.get('batch', {}), BATCH_DEFAULTS, 'batch')}
    for key, low, high in (('workers', 1, 8), ('api_workers', 1, 32), ('render_workers', 1, 8), ('max_repairs', 0, 5),
                           ('vision_timeout', 1, 7200), ('render_timeout', 1, 14400),
                           ('min_free_disk_bytes', 0, 10**15)):
        _integer(batch[key], f'batch.{key}', low, high)
    ledger_dir = batch['shared_ledger_dir']
    if ledger_dir is not None and (not isinstance(ledger_dir, str) or not ledger_dir.strip() or '\x00' in ledger_dir):
        raise ValueError('batch.shared_ledger_dir must be null or a nonempty path')
    if type(batch['no_review']) is not bool:
        raise ValueError('batch.no_review must be true or false')
    # With visual review disabled, max_repairs still budgets typed repairs for
    # blocking local preflight failures (for example, furniture outside the
    # room). The repaired scene remains generated_unreviewed and cannot enter
    # the accepted dataset without a later visual review.
    render = {**RENDER_DEFAULTS, **_object(data.get('render', {}), (*RENDER_DEFAULTS, 'blender'), 'render')}
    for key, low, high in (('max_edge', 64, 8192), ('samples', 1, 4096)):
        _integer(render[key], f'render.{key}', low, high)
    for key, allowed in (('device', ('AUTO', 'CPU')),
                         ('appearance_policy', ('photo_reconstruction', 'legacy')),
                         ('tone_match', ('reference', 'off'))):
        if render[key] not in allowed:
            raise ValueError(f'render.{key} must be one of: {", ".join(allowed)}')
    if 'blender' in render:
        if not isinstance(render['blender'], str) or not render['blender'].strip() or '\x00' in render['blender']:
            raise ValueError('render.blender must be a nonempty executable path or command')
    pipeline = {**PIPELINE_DEFAULTS, **_object(data.get('pipeline', {}), PIPELINE_DEFAULTS, 'pipeline')}
    if pipeline['analysis_mode'] not in ('monolithic', 'staged'):
        raise ValueError('pipeline.analysis_mode must be monolithic or staged')
    if pipeline['repair_mode'] not in ('typed', 'full_bundle', 'library_layout'):
        raise ValueError('pipeline.repair_mode must be typed, full_bundle or library_layout')
    if pipeline['repair_mode'] == 'library_layout' and pipeline['scene_wire_format'] != 'library_layout_v1':
        raise ValueError('library_layout repairs require library_layout_v1 analysis')
    profile = pipeline['retail_optimization']
    if profile is not None and (not isinstance(profile, str) or not profile.strip() or '\x00' in profile):
        raise ValueError('pipeline.retail_optimization must be null or a nonempty shared profile path')
    if pipeline['scene_wire_format'] not in ('canonical', 'typed_parts_v1', 'anchored_parts_v1', 'anchored_patterns_v1', 'library_layout_v1'):
        raise ValueError('pipeline.scene_wire_format must be canonical, typed_parts_v1, anchored_parts_v1, anchored_patterns_v1 or library_layout_v1')
    if pipeline['analysis_mode'] != 'monolithic' and pipeline['scene_wire_format'] != 'canonical':
        raise ValueError('pipeline.scene_wire_format=' + pipeline['scene_wire_format'] + ' requires monolithic analysis')
    _integer(pipeline['validation_retries'], 'pipeline.validation_retries', 0, 3)
    _integer(pipeline['library_max_categories'], 'pipeline.library_max_categories', 1, 2048)
    if type(pipeline['photo_retail_details']) is not bool:
        raise ValueError('pipeline.photo_retail_details must be boolean')
    if type(pipeline['camera_anchors']) is not bool:
        raise ValueError('pipeline.camera_anchors must be boolean')
    if pipeline['camera_anchors'] and pipeline['scene_wire_format'] != 'library_layout_v1':
        raise ValueError('pipeline.camera_anchors requires library_layout_v1')
    geometry = {**PHOTO_GEOMETRY_DEFAULTS, **_object(pipeline['photo_geometry'],
                 PHOTO_GEOMETRY_DEFAULTS, 'pipeline.photo_geometry')}
    for key in ('enabled', 'use_camera_priors', 'use_layout_evidence'):
        if type(geometry[key]) is not bool:
            raise ValueError(f'pipeline.photo_geometry.{key} must be boolean')
    for key, low, high in (('max_edge', 480, 2048), ('max_keypoints', 512, 8192),
                           ('min_registered_views', 3, 32), ('min_points3d', 50, 10000),
                           ('threads', 1, 8), ('timeout_seconds', 30, 3600)):
        _integer(geometry[key], f'pipeline.photo_geometry.{key}', low, high)
    px = geometry['max_reprojection_error_px']
    if type(px) not in (int, float) or not .1 <= px <= 5:
        raise ValueError('pipeline.photo_geometry.max_reprojection_error_px must be between 0.1 and 5')
    if geometry['feature_device'] not in ('cpu', 'mps'):
        raise ValueError('pipeline.photo_geometry.feature_device must be cpu or mps')
    if geometry['enabled'] and pipeline['scene_wire_format'] != 'library_layout_v1':
        raise ValueError('pipeline.photo_geometry requires library_layout_v1')
    if geometry['enabled'] and geometry['use_camera_priors'] and pipeline['camera_anchors']:
        raise ValueError('Choose photo geometry camera priors or camera_anchors, not both')
    pipeline['photo_geometry'] = geometry
    if pipeline['photo_retail_details'] and (pipeline['scene_wire_format'] != 'library_layout_v1' or not profile):
        raise ValueError('Photo retail detail requires library_layout_v1 and a shared retail profile')
    _integer(pipeline['repair_stagnation_patience'], 'pipeline.repair_stagnation_patience', 0, 5)
    from staged_analysis import normalize_options
    pipeline['staged'] = normalize_options(pipeline['staged'], timeout=batch['vision_timeout'])
    # Like render.blender, category_profile is absent from the result unless it is configured.
    asset_library = {**copy.deepcopy(ASSET_LIBRARY_DEFAULTS), **_object(data.get('asset_library', {}), (*ASSET_LIBRARY_DEFAULTS, 'category_profile'), 'asset_library')}
    for key in ('preview', 'auto_bind'):
        if type(asset_library[key]) is not bool:
            raise ValueError(f'asset_library.{key} must be true or false')
    if asset_library['auto_bind']:
        if asset_library['catalog'] is None or asset_library['bindings'] is not None:
            raise ValueError('asset_library.auto_bind requires catalog and forbids manual bindings')
    elif (asset_library['catalog'] is None) != (asset_library['bindings'] is None):
        raise ValueError('asset_library.catalog and asset_library.bindings must be supplied together')
    for key in ('catalog', 'bindings', 'category_profile'):
        value = asset_library.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip() or '\x00' in value):
            raise ValueError(f'asset_library.{key} must be a nonempty path')
    if asset_library.get('category_profile') is not None:
        if asset_library['catalog'] is None:
            raise ValueError('asset_library.category_profile requires asset_library.catalog')
        asset_library['category_profile'] = str(_category_profile_file(asset_library['category_profile'], base_dir))
        load_category_profile(asset_library['category_profile'])
    if pipeline['scene_wire_format'] in ('anchored_parts_v1', 'anchored_patterns_v1') and asset_library['catalog'] is not None:
        raise ValueError('pipeline.scene_wire_format=' + pipeline['scene_wire_format'] + ' currently supports built-in assets only; '
                         'external asset contact surfaces have not been verified')
    if pipeline['scene_wire_format'] == 'library_layout_v1':
        if not asset_library['catalog'] or not asset_library['auto_bind'] or asset_library['preview']:
            raise ValueError('library_layout_v1 requires a catalog, auto_bind=true and preview=false')
        if pipeline['repair_mode'] != 'library_layout' and (not batch['no_review'] or batch['max_repairs'] != 0):
            raise ValueError('library_layout_v1 currently requires no_review=true and max_repairs=0; canonical repairs cannot preserve library intent')
    if not isinstance(asset_library['selection'], dict):
        raise ValueError('asset_library.selection must be a JSON object')
    if asset_library['auto_bind']:
        from auto_asset_binding import normalize_options as normalize_selection
        asset_library['selection'] = normalize_selection(asset_library['selection'])
    elif asset_library['selection']:
        raise ValueError('asset_library.selection requires auto_bind=true')
    if asset_library['selection'].get('prefer_catalog_fixture_geometry') and (
            pipeline['scene_wire_format'] != 'library_layout_v1' or
            not pipeline['photo_retail_details'] or not profile):
        raise ValueError('selection.prefer_catalog_fixture_geometry requires library_layout_v1 and photo retail detail with a shared profile')
    result = {'schema_version': 1, 'models': normalized_models, 'local_codex': local_codex, 'batch': batch, 'render': render, 'pipeline': pipeline,
              'asset_library': asset_library}
    if cli_model is not None:
        result['local_codex_model'] = cli_model
    if 'budget' in data:
        from scene_budget import normalize_policy, BudgetError
        try:
            result['budget'] = normalize_policy(_object(data['budget'],
                ('max_requests', 'max_output_tokens', 'max_reported_tokens'), 'budget'))
        except BudgetError as exc:
            raise ValueError(str(exc)) from None
    if pipeline['scene_wire_format'] == 'library_layout_v1':
        if ((not local_codex and normalized_models['analysis']['max_retries'] != 0)
                or pipeline['validation_retries'] != 0
                or (pipeline['repair_mode'] != 'library_layout' and result.get('budget', {}).get('max_requests') != 1)):
            raise ValueError('library_layout_v1 requires max_retries=0, validation_retries=0 and budget.max_requests=1')
        if pipeline['repair_mode'] == 'library_layout':
            required = 1 + int(not batch['no_review']) + batch['max_repairs'] * (1 + int(not batch['no_review']))
            if result.get('budget', {}).get('max_requests', 0) < required:
                raise ValueError(f'Semantic library repair requires budget.max_requests >= {required}')
            if not local_codex and any(m['max_retries'] != 0 for m in normalized_models.values()):
                raise ValueError('Semantic library repair requires max_retries=0 for every model role')
        if asset_library['selection'].get('category_map'):
            raise ValueError('library_layout_v1 uses exact library categories; category_map must be empty')
    if 'batch_budget' in data:
        from batch_guard import normalize_policy, BatchBudgetError
        try:
            result['batch_budget'] = normalize_policy(data['batch_budget'])
        except BatchBudgetError as exc:
            raise ValueError(str(exc)) from None
    if local_codex:
        if pipeline['scene_wire_format'] != 'library_layout_v1' or pipeline['repair_mode'] != 'library_layout':
            raise ValueError('Configured local Codex production requires library_layout_v1 and library_layout repairs')
        if any(result.get('budget', {}).get(k) for k in ('max_output_tokens', 'max_reported_tokens')) or result.get('batch_budget'):
            raise ValueError('Local Codex supports per-scene request budgets only; API token/batch billing limits do not apply')
    return result


def public_config(config):
    result = normalize_config(config)
    result['models'] = {role: (public_model(value) if value is not None else None) for role, value in result['models'].items()}
    return result


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Config contains a duplicate JSON key')
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError('Config contains a non-finite number')


def load_config(path):
    path = Path(path).expanduser().resolve()
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('Config exceeds the 1 MiB size limit')
    try:
        data = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_no_duplicates,
                          parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid config JSON at line {exc.lineno}, column {exc.colno}') from None
    return normalize_config(data, path.parent)


def _category_profile_file(value, base_dir=None):
    file = Path(value).expanduser()
    if not file.is_absolute():
        if base_dir is None:
            raise ValueError('A relative asset_library.category_profile needs the config file directory; use load_config() or an absolute path')
        file = Path(base_dir).expanduser() / file
    file = file.resolve()
    if not file.is_file():
        raise ValueError(f'asset_library.category_profile is not an existing file: {file}')
    return file


def load_category_profile(path, base_dir=None):
    """Return the category names of a profile: a JSON list, or an object mapping each name to its rationale."""
    from library_layout import CATEGORY
    file = _category_profile_file(path, base_dir)
    if file.stat().st_size > 1024 * 1024:
        raise ValueError('Category profile exceeds the 1 MiB size limit')
    try:
        data = json.loads(file.read_text(encoding='utf-8'), object_pairs_hook=_no_duplicates,
                          parse_constant=_reject_constant)
    except OSError as exc:
        raise ValueError(f'asset_library.category_profile cannot be read: {file}') from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid category profile JSON at line {exc.lineno}, column {exc.colno}') from None
    if isinstance(data, dict):
        if any(not isinstance(note, str) or not note.strip() for note in data.values()):
            raise ValueError('asset_library.category_profile values must be a nonempty rationale string per category')
        names = list(data)
    elif isinstance(data, list):
        names = data
    else:
        raise ValueError('asset_library.category_profile must be a JSON list of category names or an object of category: rationale')
    for name in names:
        if not isinstance(name, str) or not CATEGORY.fullmatch(name):
            raise ValueError('asset_library.category_profile contains an invalid category name: ' + repr(name))
    if not names:
        raise ValueError('asset_library.category_profile must name at least one category')
    if len(set(names)) != len(names):
        raise ValueError('asset_library.category_profile repeats a category')
    return names
