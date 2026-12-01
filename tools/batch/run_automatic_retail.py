"""Freeze and run the configured retail pipeline for any photo groups.

Inputs are the photo manifest, catalog, shared configuration and optional landmark measurements.
No store-specific scene/profile/Blender override is accepted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import platform
import importlib.metadata

REPO = Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--groups',type=Path,required=True)
    p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,default=REPO/'configs/retail/codex_production_v1.json')
    p.add_argument('--effort',choices=['low','medium','high'],default='high')
    p.add_argument('--reuse-analysis-from',type=Path,
                   help='Reuse only verified original model responses from this batch; rebuild and review every scene')
    p.add_argument('--retail-landmarks', type=Path, help='Directory of photo-bound cross-view landmark surveys')
    p.add_argument('--photo-observations', type=Path,
                   help='Directory of source-photo-bound room-line and fixture measurements')
    p.add_argument('--prepare-only',action='store_true',
                   help='Freeze all inputs and write command.json; start that exact command when resources are available')
    a=p.parse_args();out=a.out.resolve();a.groups=a.groups.resolve();a.catalog=a.catalog.resolve()
    if out.exists():raise ValueError('Use a new output folder; resume with the saved command.json instead')
    sys.path.insert(0,str(REPO/'scene_factory'))
    from factory_config import load_config
    from production_retail import production_inputs
    from retail_refinement import read_config
    from batch_multiview import load_groups
    groups = load_groups(a.groups)
    c=load_config(a.config)
    profile=(a.config.resolve().parent/c['pipeline']['retail_optimization']).resolve()
    production_inputs(profile)
    retail=read_config(profile)
    out.mkdir(parents=True)
    runtime=out/'runtime'
    shutil.copytree(REPO/'scene_factory',runtime/'scene_factory',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    measurement_tool = runtime/'tools/batch/measure_photo_structure.py'
    measurement_tool.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO/'tools/batch/measure_photo_structure.py', measurement_tool)
    config_dir=runtime/'configs';config_dir.mkdir()
    shutil.copy2(retail['atlas'],config_dir/'packaging.png')
    retail.pop('_config_path',None);retail['atlas']='packaging.png'
    (config_dir/'retail.json').write_text(json.dumps(retail,ensure_ascii=False,indent=2))
    c['pipeline']['retail_optimization']='retail.json'
    c['asset_library']['catalog']=str(a.catalog)
    (config_dir/'factory.json').write_text(json.dumps(c,ensure_ascii=False,indent=2))
    (out/'groups.json').write_text(json.dumps({'schema_version': 1, 'scenes': [
        {'scene_id': group['scene_id'], 'images': [str(path) for path in group['images']]}
        for group in groups]}, ensure_ascii=False, indent=2)+'\n')
    command=[sys.executable,str(runtime/'scene_factory/batch_multiview.py'),
             '--config',str(config_dir/'factory.json'),'--groups',str(out/'groups.json'),
             '--output-dir',str(out/'batch'),'--effort',a.effort]
    if a.reuse_analysis_from:
        command += ['--reuse-analysis-from', str(a.reuse_analysis_from.resolve())]
    if a.retail_landmarks:
        survey_dir = a.retail_landmarks.resolve()
        frozen = out/'retail_landmarks'
        frozen.mkdir()
        for group in groups:
            name = group['scene_id'] + '.json'
            shutil.copy2(survey_dir/name, frozen/name)
        command += ['--retail-landmarks', str(frozen)]
    if a.photo_observations:
        survey_dir = a.photo_observations.resolve()
        photo_frozen = out/'photo_observations'
        photo_frozen.mkdir()
        for group in groups:
            name = group['scene_id'] + '.json'
            shutil.copy2(survey_dir/name, photo_frozen/name)
        command += ['--photo-observations', str(photo_frozen)]
    (out/'command.json').write_text(json.dumps(command,ensure_ascii=False,indent=2))
    paths=[p for p in runtime.rglob('*') if p.is_file()]+[out/'groups.json']
    if a.retail_landmarks:
        paths.extend(sorted(frozen.glob('*.json')))
    if a.photo_observations:
        paths.extend(sorted(photo_frozen.glob('*.json')))
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (out/'runtime_manifest.json').write_text(json.dumps(hashes,indent=2))
    software={'python':sys.version,'platform':platform.platform(),
              'packages':{name:importlib.metadata.version(name) for name in ('Pillow','numpy','scipy')}}
    (out/'software_manifest.json').write_text(json.dumps(software,indent=2))
    if a.prepare_only:
        print(json.dumps({'status':'prepared','directory':str(out),'command':str(out/'command.json')},ensure_ascii=False))
        return 0
    return subprocess.call(command)


if __name__=='__main__':raise SystemExit(main())
