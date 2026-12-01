# 分阶段批量生产

适用于同一室内场景有一张或多张原始照片，且已有可供匹配的 GLB 资产目录。运行环境使用 Python 3.10 或更高版本、Blender 和已通过 ChatGPT 登录的 Codex CLI。分阶段队列使用生成普通额度窗口和账户身份的 Codex app-server 版本。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m pip install -r requirements-photo-geometry.txt
codex login status
export SCENE_FACTORY_PHOTO_WEIGHTS_DIR=/data/photo-geometry-weights
```

`local_codex_staged_v1.json` 启用了照片几何。权重目录放置 `superpoint_v1.pth` 和 `superpoint_lightglue_v0-1_arxiv.pth`。也可借用现有的 Torch hub checkpoints 目录。Blender 路径可用 `BLENDER_BIN` 或配置里的 `render.blender` 指定。

## 初始化并启动

准备 `groups.json`，每个场景使用唯一 ID 和同一空间的 1–32 张照片。资产库提供索引 `asset_catalog.json` 和索引引用的 GLB 文件。

```json
{
  "schema_version": 1,
  "scenes": [
    {
      "scene_id": "store-01",
      "images": ["/data/photo-input/store-01/view-01.jpg"]
    }
  ]
}
```

```sh
python tools/batch/run_local_production_queue.py init \
  --groups /data/photo-input/groups.json \
  --catalog /data/asset-library/asset_catalog.json \
  --config configs/retail/local_codex_staged_v1.json \
  --out /data/scene-queue
python tools/batch/run_local_production_queue.py run --out /data/scene-queue
python tools/batch/run_local_production_queue.py status --out /data/scene-queue
```

默认每批 8 家。首版分析有 4 路 Codex，首版工程使用 1 路 Blender，复核返修另用 1 路 Codex 和 1 路 Blender。初始化保存输入、程序快照和本机 Codex 标识，各阶段按波次在工作区内保存成果。

账户支持 Fast 时，可在初始化命令中加上 `--codex-bin "$PWD/tools/batch/codex_fast"`。该入口只对模型调用选用 Fast，账户额度消耗按所选服务级别计算。首次初始化和续跑都使用同一个 Codex 可执行文件以及同一登录账户。若底层 Codex 路径需要手动指定，设置 `SCENE_FACTORY_CODEX_BIN`，并在续跑时继续使用该设置。

## 产物与续跑

1. 首版分析从原始照片生成并校验 `initial_layout.json` 与 `initial_bundle.json`。
2. 首版渲染读取已校验的 JSON，进行资产选型与几何预检。可直接生成时写入 Blender 工程和机位图。遇到需要模型处理的选型或预检问题时，通过状态文件交给复核返修。
3. 复核检查实际渲染，按配置尝试返修。它会验证并复用已生成的首版工程及机位图。最终 `result.json` 记录选中的轮次和状态，`needs_review` 表示候选仍待视觉复核。

不同波次可分别处于分析、首版渲染和复核。同一波次的阶段依次写入同一份产物目录。工作区的 `waves/` 包含按编号保存的模块快照、阶段日志与 `batch/` 结果。普通账户额度暂停时，已取得有效 JSON 的首版本地渲染可以继续。再次运行同一个 `run --out` 命令即可续用已提交的分析和渲染。如需在额度等待时退出，可追加 `--no-wait`，并通过 `status` 查看进度。

已有手工调度器也可用 `tools/batch/run_automatic_retail.py` 的 `--prepare-only` 冻结一批，再用生成的 `command.json` 在同一输出目录依次执行 `--analysis-only`、`--base-render-only` 和 `--require-analysis`。各阶段共享同一份输入配置、CLI 标识和运行快照。独立波次可使用各自的输出目录并行执行。
