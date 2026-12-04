# 单张照片的 3D 点云与场景重建

[English](README.md) · **简体中文**

上传一张照片，用中文文字或语音指定物体，即可在浏览器里旋转查看彩色点云。也可以从可见轮廓估计完整物体，或把同一张照片里的多个物体组合成 3D 场景。点云可下载为 PLY，场景可下载为 GLB。

![苹果与梨的输入照片，以及相同视角下的重建对照](eval/fruit-comparison.jpg)

*苹果与梨。* 每一行从左到右依次为原照、旧版与新版。第一行从原相机视角看整景，下面两行分别从右侧观察苹果与梨，能看清苹果侧壁和逐渐收窄的梨颈。背面是根据这一张照片推定的。[输入照片](assets/examples/apple-and-pear.jpg)

| 咖啡桌原照 | 网页导出的场景 |
| --- | --- |
| ![桌上的咖啡杯、勺子与餐盘](assets/examples/coffee-and-spoon.jpg) | ![网页中勺子搭在前盘上，杯子在右侧，酥点放在后盘](assets/examples/coffee-scene.png) |

在场景里选中勺子，先对照原照看勺碗和细柄，再转动模型看凹面，最后切回整桌检查勺子搭在盘沿的位置。杯把和盘沿也能逐件检查。[勺子修复对照](eval/spoon-comparison.jpg) · [点心与后盘的摆位](eval/plated-food.jpg) · [杯盘修复对照](eval/tableware-repair.jpg)

在 7 张既有勺子照片上，终版轻量档的单目标入口通过 **6/7**，自动整景中的指定勺子通过 **7/7**。前一版分别为 **5/7**、**6/7**。每张图只检查一把指定勺子的形体。[前一版逐图分数](eval/spoon_checks.json) · [终版回归结果](eval/instance_controls.json)

## 相似物体与遮挡

点击示例 **交叠银勺**，切到 **单图生成 3D 场景**，点击 **从照片生成整场景**。在列表中分别选两把勺，原照上的圆圈标出对应的柄。点击 **放大物体** 可以单独旋转，切回全景可以看勺碗谁盖住谁。**木勺**、**前后两杯** 和自己上传的照片都走同一套流程。用文字选物体时，可以用柄的方向、颜色或前后位置指明目标。

![叠勺原照和在网页中分别选出的两把勺](eval/utensil-instances.jpg)

本地视觉模型放大手部、餐盘或餐具附近的区域，清点有独立可见证据的器物。Mask R-CNN 从不同裁图提取实例轮廓，SAM 2 细化外沿。每件单独建模，放回整景后再检查水槽或锅体有没有盖住照片里可见的勺。如果勺和叉的框相交，建模前会核对柄的归属，避免把叉柄接在勺碗上。下层勺碗被遮住的部分依据它露出的碗沿和相邻勺碗估计。模型预取命令会下载约 177 MiB 的检测器权重。 [检测器说明](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn_v2.html)

初修找回了原图中的木勺，也分开了原来那对银勺。首批留出图中的 5 张双勺照片，两档初修均通过 **0/5**。用这批照片排查漏检和深度顺序后，在同一批照片上复测，终版轻量档通过 **2/5**，主档通过 **4/5**。这组数字是回归结果。[首批样本与回归记录](eval/instance_checks.json)

下表在**同一批 10 张未参与本项目调试的 COCO val2017 照片**上比较两个版本。每张图选定两个同类物体，它们的标注框在图中有重叠。10 张里有 5 组双勺、1 组双叉、2 组双杯、1 组双瓶和 1 组双苹果。

| 配置 | 中文指令指定的单件资产（10 张） | 自动整景内指定两件均通过（10 张） | 双勺整景子集（10 张中的 5 张） |
| --- | ---: | ---: | ---: |
| 轻量档（8B） | 4/10 → 4/10 | 0/10 → 1/10 | 0/5 → 1/5 |
| 主档（27B） | 4/10 → 6/10 | 1/10 → 2/10 | 0/5 → 1/5 |

每格列出初修版和最终冻结版的通过数。单件资产由中文指令另行生成。自动整景要为两件指定物体各匹配一个不同网格，两件在原相机视角的可见轮廓 IoU 都须 ≥ 0.50，邻件误覆盖率都须 ≤ 0.25。误覆盖率以预测面积与邻件独有标注面积中的较小者为分母。导出失败也计入分母。这项测试衡量指定物体在原相机下的可见投影。

终版轻量档的自动整景通过 **V03**，主档通过 **V03 和 V08**。V03 两把勺的标注框有重叠，可见标注轮廓相隔 9 像素。V06 的两把叉单独投影均达标。组装后，主档其中一把叉的 IoU 从 **0.760 降到 0.330**。[逐图分数与门槛](eval/instance_followup.json) · [评分实现](eval/instance_checks.py)

![其他实拍照片的参考轮廓、初修整景、最终独立网格和整合后的可见表面](eval/instance-validation.jpg)

重跑上述案例时，可上传原照，并使用逐图记录里的指令和配置。[V03 双勺](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000088040.jpg) · [V06 双叉](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000017714.jpg) · [V10 苹果](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000537506.jpg)

[完整验收协议与复现命令](eval/acceptance.md#相似物体与遮挡的逐件验收) · [第一轮跨照片图册](eval/instance-pairs.jpg)

## 安装与启动

需要 Linux x86_64、Git、Python 3.12、uv、支持 CUDA 13.0 的 NVIDIA 显卡驱动，以及构建场景浏览器所用的 Node.js 和 npm。轻量档建议为环境和模型预留约 30 GiB。视觉语言模型首次下载约 17.53 GB 原始权重，加载时做 4 位量化。[安装 uv](https://docs.astral.sh/uv/getting-started/installation/) · [实测环境与排错](eval/reproduce.md)

在第一个终端安装轻量档，构建浏览器资源，下载模型并启动本地视觉语言服务。

```bash
git clone https://github.com/DYBMessi/2d-3d-cv.git
cd 2d-3d-cv
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
bash scripts/setup.sh gpu16
bash scripts/setup_world_viewer.sh
.venv/bin/python -m scripts.fetch_models gpu16
.venv/bin/python -m pipeline.serve_vlm --profile gpu16
```

在第二个终端进入同一仓库目录，启动网页。

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
.venv/bin/python app.py --profile gpu16
```

打开 **http://localhost:7860**。远程运行时可用 SSH 将 7860 端口转发到本机。点击**苹果与梨**载入照片和示例描述，再点击**生成点云**。

| 配置 | 视觉语言模型 | 单图深度 | Python 环境 |
| --- | --- | --- | --- |
| `gpu16` | Qwen3-VL-8B，4 位 NF4 | DA3 Small，相对尺度 | 两个进程均使用 `.venv` |
| `lab96` | Qwen3.6-27B，BF16 | DA3 Metric Large，估算米制尺度 | 上述安装、下载和启动命令改用 `lab96`。视觉语言服务使用 `.venv-vlm/bin/python` |

两档均使用 SAM 2.1 Tiny 分割目标，使用 Faster Whisper Small 转写语音。16 GB 预算测试在实验室 96 GB 卡上进行，视觉语言服务使用 `--gpu-fraction 0.115`，网页使用 `--depth-memory-gib 4`。这两个参数对应该测试环境，16 GB 实体卡仍待实测。

## 使用自己的照片

**定位并查看物体。** 上传 JPG、PNG，或点击示例。对于水果照片，可以输入“找黄色梨左边的红苹果”。也可以按住**按住说话**，松开后核对转写，手动修改再提交。三个标签页共用当前照片，换图会清空上一张的结果。[语音操作录屏](eval/voice_demo.mp4)

首次生成得到的是相机可见表面的点云。本地视觉语言模型定位目标，SAM 估计掩码，Depth Anything 3 估计深度并用于反投影。拖拽即可旋转，选**仅目标**可以看到下载的目标 PLY 中的点。若掩码混入背景，可展开**修正目标区域**，添加目标点、排除背景点或重画框。边缘因混入背景深度出现细长拖尾时，**仅目标 · 修正边缘**可导出修正后的 PLY。[边缘修正对照](eval/depth-edge-comparison.jpg)

**补全背面。** 点击**补全物体点云**，从正、侧、背三面检查。这个入口在估计的完整网格上采样，另存一份 PLY。完整苹果或梨按不同高度的轮廓宽度拟合果身和果肩，并从原照采样果皮颜色。杯子按轮廓拟合杯身，两侧分别寻找把手开孔。浅盘按盘沿拟合，剪刀等扁平工具保留可见外缘和孔洞，树干可辨时按各个高度的冠幅拟合树冠。其他形状可以启用 TripoSR 估计。

**检查图层和切片。** 切到**点云分层预览**，逐行填写最多三个目标描述，再点**从当前照片建场景**。六向正交视图可检查哪些方向有点，也能沿深度、高度或横向切片。可隐藏背景、聚焦某个物体、导出清理版 PLY，或保存并重开场景 ZIP。预览默认显示最多 12 万点，原始视图可调到 30 万点，下载的清理版保留全部清理后的点。[六向视图界面](eval/six-views-apple.png)

**上传手机原片。** 单文件上限为 64 MB。超过 2400 万、最多 6400 万像素时，长边自动缩到 4096 像素。程序读取 EXIF 方向，并在有记录时使用 35 mm 等效焦距。HEIC 原片可先导出为 JPEG。拍摄带把手的杯子时，尽量让杯口和把手内的开孔同时可见。

## 生成与重开整景

切到**单图生成 3D 场景**，点击**从照片生成整场景**。本地模型识别场景和主要物体，程序利用深度和掩码调整各物体的位置。在**查看物体**里选择一件，界面会显示对应的原照局部。点击**放大物体**，拖动检查侧面和底面，选**全部物体**返回整景。下载的 GLB 可以在**场景类型与文件导入**中重开。展开**场景表面点云**，可以只采样物体，也可连同环境一起导出 PLY。

- 想只重建在点云页选中的物体，点击**仅生成已选目标**，复用它的掩码和深度。
- 想逐件复核，选择**本地细化**并点击**仅分析照片，生成提示词**。模型每次对照整图检查两件物体的放大裁图，分别记录颜色、材质和可见形状。文字可复制，规划可下载为 JSON。照片和设置一致时，生成场景会复用已分析的规划。
- 墙地、开口和常见家具采用简化几何。两棵树重叠且树干可辨时，分别拟合树冠，并补出照片中被挡的部分。单张照片对远侧形状和真实尺寸提供的约束有限。[客厅照片](assets/holdout_followup/photos/M34-000000319935.jpg) · [客厅规划 JSON](assets/examples/room-plan.json) · [室内重建示例](eval/planned-world.jpg)

若要从照片裁图生成其他物体的网格和顶点颜色，可安装可选 TripoSR 权重（约 1.6 GiB），再重启网页。轻量档可使用 80 的网格分辨率，实验室另测过 128。多卡机器可为资产模型指定另一张可见的 CUDA 设备。

```bash
bash scripts/setup_asset_model.sh
.venv/bin/python app.py --profile gpu16 --asset-device cuda:0 --asset-resolution 80
```

场景规划默认使用本地模型。若在网页服务的环境中设置 `DEEPSEEK_API_KEY`，界面会增加 DeepSeek 选项。选中它后，系统会将照片和补充说明发给该 API。也可通过命令行回放仓库内的客厅规划。

```bash
.venv/bin/python -m scripts.reconstruct_world assets/holdout_followup/photos/M34-000000319935.jpg \
  --plan assets/examples/room-plan.json --profile gpu16 --output .runs/room
```

## 多视角重建

想让背面也得到实际观测，可围绕同一个静止场景拍摄，确保相邻视角有重叠，按拍摄顺序传入 2–24 张照片。输出包括融合点云、场景 ZIP、相机参数与各视角的重叠记录。

```bash
export HF_HOME="$PWD/.cache/huggingface"
.venv/bin/python -m scripts.fuse_scene --profile lab96 --output .runs/reconstructed \
  /path/to/scene/view01.jpg /path/to/scene/view02.jpg
```

- 默认使用相对尺度。显存较小时可用 `--profile gpu16 --resolution 336 --memory-gib 12 --dense`。加密模式保留更多视角内采样点，体素边长减半，最终点云上限为 100 万点。
- 已知相机参数时，通过 `--cameras` 传入含 `intrinsics` 和世界到相机的 `extrinsics` 的 NPZ。对已标定的米制输入，可用 `--depth-backbone large --meters-per-unit 1 --dense --surface-method depth-grid` 同时生成 `surface.glb` 和 `surface.ply`。实测主档分辨率 756，轻量档配 `--memory-gib 14` 时为 630。DA3 Large 1.1 权重约 1.64 GB。`--tsdf` 与 `--stereo-refine --surface-method tsdf-patches` 可复现早期融合方案。[标定、实测与判分](eval/acceptance.md#重建质量整改复验)
- 已有配准的 RGB-D 帧和实测位姿时，可通过 `.venv/bin/python -m scripts.fuse_rgbd --help` 查看传参方式。此路径融合实测深度，并用其他视角检查表面的一致性。[RGB-D 示例与复现命令](eval/acceptance.md#实测深度路径)

## 评测与代码

在苹果与梨示例上，以原相机视角比较网格投影和参考轮廓。轻量档苹果的交并比（IoU）从 0.8535 升到 0.9265，梨从 0.7922 升到 0.9277。示例中的两种水果均通过形体验收。在另外 4 张用于诊断的实拍图中，近摄水果可能让分割模型选中白色背景。修正单色背景分割并核对含糊的水果名称后，轻量档两个入口均从 1/4 提高到 4/4。另测一只被咬过的苹果，两个入口都识别了咬痕，改用照片生成的网格。

在另行留出的 3 张完整水果照片上，两个入口均从 0/3 提高到 2/3。单独摆放的苹果和有深色斑点的梨通过，手托梨的位置与照片偏差较大。另测饭盒里的切片苹果，两个入口都识别为切片，但投影轮廓均未达标。[水果实测记录](eval/fruit_checks.json)

另用 4 个转台实物的正面照片建模，对照约 180° 处实拍的背面轮廓。平均 IoU 从 0.799 升到 0.814，其中 3 个改善、1 个下降。[背面视角实测](eval/fruit_orbit.json)

杯盘上传测试每张图只评一个指定物体。分别从目标补全入口和自动整景中取出对应网格，单独投影，核对轮廓及类别对应的形体特征，例如杯把的贯通孔数。

| 杯盘与对照物实拍集 | 轻量档目标补全 | 轻量档整景内目标 | 主档目标补全 | 主档整景内目标 |
| --- | ---: | ---: | ---: | ---: |
| 8 张诊断图 | 8/8 | 8/8 | 7/8 | 6/8 |
| 4 张独立留出图 | 3/4 | 2/4 | 3/4 | 1/4 |

在留出的杯盘照片中，透明杯的杯口可能在整景中被封住，严重遮挡的长方盘可能碎裂或遗漏。[上传逐图结果](eval/tableware_uploads.json)

**可见表面点云。** 固定 20 张回归照片上，优化后轻量档完整通过 **19/20**，主档 **18/20**。第二批 50 张独立常规照片，两档均定位正确 **48/50**。完整通过还要求掩码精确率、覆盖率达标，且旋转后可辨识。轻量档完整通过 **37/50**，主档 **39/50**，均低于 **46/50** 的验收门槛。[评测协议](eval/holdout.md) · [逐图结果](eval/optimization/followup.csv)

**单图室内整景。** 在 6 张独立照片上，逐件网格版的原视角布局通过数为轻量档 **5/6**、主档 **4/6**。两档网页漫游和重开 GLB 均通过 **6/6**，侧后方完整结构均通过 **0/6**。[室内整景逐图结果](eval/world_shapes.csv) · [验收协议](eval/acceptance.md#triposr-物体形体补全复测)

**已标定的多视角重建。** 原参考视角参与了分辨率选择，彩照网格在 6 个场景与档位组合上回归通过 **6/6**。同三个场景换用 9 张新增参考图后，通过 **1/6**。对实测 RGB-D 融合，用彩照点云作基线时通过 **6/6**，用同输入的 RGB-D 点云作基线时通过 **1/3**。[纯彩照结果](eval/surface_repair_checks.json) · [RGB-D 结果](eval/rgbd_quality_checks.json) · [公开技术报告 PDF](report.pdf) · [公开技术报告 Word](report.docx)

`app.py` 是网页入口，`pipeline/` 保存推理和几何代码，`configs/` 保存两档模型配置，`assets/` 保存示例和素材来源，`eval/` 保存评测脚本、分数与对照图。代码采用 MIT 许可。水果原照由 Yves Geissbühler 拍摄，咖啡原照来自 www.Pixel.la Free Stock Photos，两张照片均为 CC0，文中并列展示其重建渲染。[代码许可](LICENSE) · [示例图片来源](assets/examples/SOURCES.md) · [第三方说明](NOTICE.md)
