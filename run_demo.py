"""Run the two stores from the packaged original photos."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from download_weights import WEIGHTS_DIR, sha256, verify_weights

BUNDLE = Path(__file__).resolve().parent
CODE = BUNDLE / "code"
CONFIG = CODE / "configs" / "retail" / "weidian_production_gpt62sol_v1.json"
CATALOG = BUNDLE / "assets" / "library" / "asset_catalog.json"
SHOPS = ("1874964173", "1843823547")


def main():
    parser = argparse.ArgumentParser(description="从原始照片自动重建店铺并渲染。")
    parser.add_argument("--shop", choices=("all", *SHOPS), default="all")
    parser.add_argument("--out", required=True, type=Path, help="新输出目录")
    parser.add_argument("--prepare-only", action="store_true", help="检查本地输入并冻结运行环境")
    args = parser.parse_args()

    out = args.out.expanduser().resolve()
    if out.exists():
        parser.error(f"请选择尚不存在的输出目录：{out}")
    groups_path = BUNDLE / ("groups.json" if args.shop == "all" else f"groups-{args.shop}.json")

    if not CATALOG.is_file():
        parser.error("缺少资产目录。请把资产包解压到本 Demo 根目录。")

    sys.path.insert(0, str(CODE / "scene_factory"))
    from batch import discover_blender
    from batch_multiview import load_groups
    from factory_config import load_config
    from model_api import ModelAPIError, preflight
    from photo_geometry import runtime_identity

    try:
        expected_hashes = json.loads((BUNDLE / "photo_hashes.json").read_text(encoding="utf-8"))
        for group in load_groups(groups_path):
            for photo in group["images"]:
                key = photo.relative_to(BUNDLE).as_posix()
                if sha256(photo) != expected_hashes.get(key):
                    raise ValueError(f"原始照片校验失败：{key}")
        verify_weights()
        os.environ["SCENE_FACTORY_PHOTO_WEIGHTS_DIR"] = str(WEIGHTS_DIR)
        os.environ["BLENDER_BIN"] = discover_blender()
        config = load_config(CONFIG)
        runtime_identity(config["pipeline"]["photo_geometry"])
        if not args.prepare_only:
            preflight(config["models"]["analysis"])
    except (ModelAPIError, OSError, ValueError) as exc:
        parser.error(str(exc))

    command = [
        sys.executable, str(CODE / "tools" / "batch" / "run_automatic_retail.py"),
        "--groups", str(groups_path), "--catalog", str(CATALOG),
        "--config", str(CONFIG), "--out", str(out),
    ]
    if args.prepare_only:
        command.append("--prepare-only")
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
