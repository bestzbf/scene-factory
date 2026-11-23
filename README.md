# SceneFactory 双店照片重建 Demo

从两组店铺原始 JPG 自动生成可编辑的 Blender 场景和同机位渲染。照片分析、资产选取与摆放、构建和渲染由批处理完成。每次运行都用你自己的微店网关 Key 重新请求模型。

| 店铺 | 照片 | 可观察的布局 |
| --- | ---: | --- |
| `1633400537` | 4 张 | 冷柜、立柱、后墙货架和收银区 |
| `1673177261` | 4 张 | 中央卧式冰柜、周边货架和入口 |

**这个仓库的资产范围只覆盖这两组示例照片。** 包内的 47 个 GLB 来自两家店原批次实际使用的资产，另有对应材质、资产校验记录和渲染用包装图集。模型从包内的 31 个类别选取可渲染物件，缺少兼容资产的物件可记录在布局的 `assumptions`。重建其他店铺需要补充相应资产或使用完整零售资产库。每次重新推理可能得到不同的相机和布局。

示例照片来自微店监控背景帧数据集，按原数据集说明仅供研究和学习使用。

## 获取 Demo

```bash
git clone --branch demo --single-branch https://github.com/bestzbf/scene-factory.git scene-factory-demo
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
python run_demo.py --shop 1633400537 --out runs/1633400537
python run_demo.py --shop 1673177261 --out runs/1673177261
```

每条命令都要求一个新输出目录。程序读取 `photos/` 的原始 JPG，自动估计共视和相机线索，然后发起照片分析、必要的返修和复审请求。程序从仓库内的 GLB 资产新建场景。运行输入只有当前仓库的数据、权重和当前 API 请求，仓库没有旧工程或历史模型响应。正式运行会消耗账号额度。

## 4. 查看结果

打开 `runs/both/batch/<店铺 ID>/result.json` 查看最终状态和选中的 `iteration`。在该迭代目录下查看这些文件。

- `scene.blend` 是可编辑的场景工程。
- `rgb_view_01.png` 到 `rgb_view_04.png` 是四个机位的渲染，顺序与 `groups.json` 的原图一致。
- `geometry_preflight.json` 是几何检查结果，`review.json` 是自动视觉复审。状态为 `needs_review` 时仍可查看已成功生成的工程和渲染图。

## 发布前验证

在 macOS arm64 上从新的 Git 检出路径安装依赖，并用 `gpt-6.2-sol` 从包内原图重新运行两家。每家都生成了一个新的可编辑 Blender 工程和四张对应机位的渲染，均通过几何预检。两家最终状态均为 `needs_review`，资产外观和商品材质仍与照片有差距。

## 常见问题

- 找不到 Blender 时，检查 `BLENDER_BIN` 或 Blender 的安装位置。
- 权重或照片校验失败时，重新下载权重或恢复仓库内的原始 JPG，保留原来的文件名和顺序。
- 网关返回鉴权错误时，检查 `WEIDIAN_AI_API_KEY` 以及该账号的模型权限。网关中断后，换一个输出目录可以从照片重新发起运行。
- 若 `result.json` 的失败阶段是 `automatic_asset_selection`，在对应迭代的 `asset_selection.json` 查看缺少兼容规格的物件或发生冲突的位置。
- 输出所在磁盘应保留至少 2 GB 可用空间。安装 Python 依赖也会占用额外空间。

用 Git 或 GitHub Desktop 提交本目录即可发布。最大的 GLB 约 22 MiB。仓库的 `.gitignore` 已排除本地环境、下载权重、`runs/` 运行结果和本地凭据文件。[GitHub 文件大小说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
