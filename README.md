# SceneFactory 双店照片重建 Demo

从两组店铺原始 JPG 自动生成可编辑的 Blender 场景和同机位渲染。照片分析、资产选取与摆放、构建和渲染由批处理完成。每次运行都用你自己的微店网关 Key 重新请求模型。

| 店铺 | 照片 | 可观察的布局 |
| --- | ---: | --- |
| `1874964173` | 5 张 | 通道、中央货架、收银台和玻璃盖冰柜 |
| `1843823547` | 4 张 | 入口、货架、陈列冷柜和收银区 |

**这个仓库的资产范围只覆盖这两组示例照片。** 包内提供两家示例需要的 96 个 GLB，另有资产校验记录和渲染用包装图集。模型从包内的 52 个类别选取可渲染物件，缺少兼容资产的物件可记录在布局的 `assumptions`。重建其他店铺需要补充相应资产或使用完整零售资产库。每次重新推理可能得到不同的相机和布局。

这 9 张示例照片来自微店监控背景帧数据集，已获公开发布许可，按原数据集说明仅供研究和学习使用。

## 获取 Demo

```bash
git clone --depth 1 --branch demo --single-branch https://github.com/bestzbf/scene-factory.git scene-factory-demo
cd scene-factory-demo
```

## 1. 安装依赖

在仓库根目录执行。准备 Python 3.12、Git 和 Blender 5.2 LTS。首次安装会从 PyPI 和 GitHub 下载 Python 依赖及两份相机几何权重。运行验证环境是 macOS arm64。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_weights.py
```

`download_weights.py` 从 LightGlue 的固定发布版本取得 SuperPoint 和 LightGlue 权重，校验 SHA-256 后保存到 `weights/`。[LightGlue 官方发布](https://github.com/cvg/LightGlue/releases/tag/v0.1_arxiv)

如果 Blender 装在自定义位置，把 `BLENDER_BIN` 指向可执行文件。脚本也会查找 PATH 中的 `blender` 和 macOS 的标准 Blender 安装目录。

```bash
export BLENDER_BIN="/Applications/Blender.app/Contents/MacOS/Blender"
```

## 2. 检查安装并配置 Key

先检查照片、权重、依赖与 Blender，并在新目录冻结这次运行的配置。预检无需 Key，也不消耗网关额度。

```bash
python run_demo.py --out runs/preflight --prepare-only
```

正式运行需要一个对微店网关 `https://ai.vdian.net/openai` 有权限的 Key。账号需能调用 `gpt-6.2-sol` 的图片输入和结构化输出。下列写法适用于 Bash 和 Zsh，终端输入时不会回显 Key。

```bash
printf '微店 API Key: '
IFS= read -rs WEIDIAN_AI_API_KEY
printf '\n'
export WEIDIAN_AI_API_KEY
```

## 3. 从原图重建

```bash
# 一次跑两家
python run_demo.py --out runs/both

# 单独运行
python run_demo.py --shop 1874964173 --out runs/1874964173
python run_demo.py --shop 1843823547 --out runs/1843823547
```

每条命令都要求一个新输出目录。程序读取 `photos/` 的原始 JPG，自动估计共视和相机线索，然后发起照片分析、必要的返修和复审请求。程序用仓库内的 GLB 资产新建场景，并根据照片证据添加灯具发光面、冰柜玻璃或金属地面。原照显示有商品时，程序检测 GLB 货架的整块层板、拼接层板和钢丝层板，在有底部支撑和上方净空的位置摆放通用商品，避开已有货物。每次运行都从包内原图和 GLB、下载的相机几何权重以及当前请求得到的模型响应重建。正式运行会消耗账号额度。

## 4. 查看结果

打开 `runs/both/batch/<店铺 ID>/result.json` 查看最终状态和选中的 `iteration`。在该迭代目录下查看这些文件。

- `scene.blend` 是可编辑的场景工程。
- `rgb_view_*.png` 是对应机位的渲染，顺序与 `groups.json` 的原图一致。
- `retail_refinement.json` 的 `fixtures` 列出铺货的货架和新增件数。对照照片查看商品的大致类型和位置，包装与摆放密度由程序估计。
- `geometry_preflight.json` 是几何检查结果，`review.json` 是自动视觉复审。状态为 `needs_review` 时仍可查看已成功生成的工程和渲染图。

## 发布前验证

在 macOS arm64 上用独立的 Git clone、Python 3.12 虚拟环境和 Blender 5.2.0 LTS 完成端到端验证。两家的原图分析都发起了新的 `gpt-6.2-sol` 请求。场景和渲染从包内照片、GLB 和公开下载的相机几何权重生成。

| 店铺 | 已验证的机位 | GLB 货架新增商品 | Blender 工程 | 批次状态 |
| --- | ---: | --- | --- | --- |
| `1874964173` | 5/5 | 10 组，145 件 | 可编辑，已重新打开 | `needs_review` |
| `1843823547` | 4/4 | 6 组，360 件 | 可编辑，已重新打开 | `needs_review` |

本次共生成 9 张可见画面，两个场景都通过几何预检。固定相机和布局做前后对照时，`1843823547` 原先漏检的 5 组 GLB 货架新增了 251 件通用商品。`1874964173` 在同样的对照中新增铺货覆盖了另外 4 组货架。重新调用模型会重新估计相机和布局，铺货数量也可能随请求变化。`needs_review` 表示成图仍待视觉审核，柜台外观、商品和细节可能与照片有差距。

## 常见问题

- 找不到 Blender 时，检查 `BLENDER_BIN` 或 Blender 的安装位置。
- 权重或照片校验失败时，重新下载权重或恢复仓库内的原始 JPG，保留原来的文件名和顺序。
- 网关返回鉴权错误时，检查 `WEIDIAN_AI_API_KEY` 以及该账号的模型权限。网关中断后，换一个输出目录可以从照片重新发起运行。
- 若 `result.json` 的失败阶段是 `automatic_asset_selection`，在对应迭代的 `asset_selection.json` 查看缺少兼容规格的物件或发生冲突的位置。
- 输出所在磁盘应保留至少 2 GB 可用空间。安装 Python 依赖也会占用额外空间。

本地环境、下载权重、`runs/` 运行结果和本地凭据文件由仓库的 `.gitignore` 排除。
