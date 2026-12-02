# 单图 3D 点云与场景重建

上传单张照片，用中文文字或语音指定目标，旋转、切片并下载彩色点云。也可生成由独立物体组成的 3D 场景，浏览并导出 GLB。

## 安装与启动

需要 Linux x86_64、Git、[uv](https://docs.astral.sh/uv/getting-started/installation/)、Python 3.12 及支持 CUDA 13.0 的 NVIDIA 驱动。轻量档建议预留 30 GiB，用于依赖和模型。可选的 TripoSR 权重约 1.6 GiB。

在项目根目录安装、预取模型并启动本地视觉语言服务。

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
bash scripts/setup.sh gpu16
.venv/bin/python -m scripts.fetch_models gpu16
.venv/bin/python -m pipeline.serve_vlm --profile gpu16
```

在第二个终端进入同一目录，使用同一 GPU 和模型缓存启动界面。

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
.venv/bin/python app.py --profile gpu16
```

| 配置 | 模型与尺度 | 启动差异 |
| --- | --- | --- |
| `gpu16` | Qwen3-VL-8B NF4 + DA3 Small，相对尺度 | 两个进程使用 `.venv` |
| `lab96` | Qwen3.6-27B BF16 + DA3 Metric Large，估算米制尺度 | 安装和启动命令中的 `gpu16` 改为 `lab96`，VLM 使用 `.venv-vlm/bin/python` |

两档使用 SAM 2.1 Tiny 和 Faster Whisper Small。轻量档在实验室 96 GB 卡上以 16 GB 预算测试，实测用 VLM 参数 `--gpu-fraction 0.115` 与应用参数 `--depth-memory-gib 4`。16 GB 实体卡仍待复测。首次下载轻量 VLM 的原权重约 17.53 GB，加载时做 4 位量化。 [安装排错与实测条件](eval/reproduce.md)

## 使用

打开 `http://localhost:7860`，点击「苹果与梨」即可载入照片和描述，再点击「生成点云」并拖动旋转。也可上传自己的照片。三个标签共用当前照片，切换标签会保留结果，更换照片会清空上一张的结果。按住说话、松开后可以编辑转写，再用同一按钮提交。远程运行可先用 SSH 将端口转发到本机。 [样例照片](assets/examples/apple-and-pear.jpg) · [语音录屏](eval/voice_demo.mp4)

上传自己拍的照片时，优先使用 JPG 或 PNG。手机原片在 2400 万至 6400 万像素之间时，程序自动把长边缩至 4096 像素，按 EXIF 方向还原横竖构图，保留等效焦距供相机估计使用。单文件上限为 64 MB。iPhone 的 HEIC 原片可先导出为 JPEG。提取杯子时，拍到杯口和杯把开孔能给补全提供更多依据。

- 默认用「自动取景」，先过滤少量极远的目标点，再在适合的小目标上收拢周围背景。切到「仅目标」可旋转查看原色目标，看到的点与下载的 PLY 一致。也可切回「场景」检查它和背景的相对位置。侧面有零散拖尾时，可选「仅目标 · 修正边缘」并下载带独立文件名的修正版 PLY。修正保留目标像素和原色，只调整有背景深度泄漏迹象的边缘。 [同角度对照](eval/depth-edge-comparison.jpg)
- 目标不完整时展开「修正目标区域」，在掩码图上添加目标点、排除背景点，或点两角重画框。修正后可重新下载目标。
- 提示澄清时补充颜色、相对方位或参照物。透明杯、细辐条及遮挡表面仍可能出现破碎和拖尾。输出来自一张照片的可见表面。

### 生成物体的全表面点云

生成目标点云后，点击「补全物体点云」，再用「正面」「侧面」「背面」检查。补全复用选中的掩码，在估计网格表面采样。杯子按轮廓拟合杯口、内腔和杯底，两侧分别检查开孔，可生成单把、双把或无把的杯子。圆盘按盘沿拟合，方形浅盘在外沿清楚时保留拐角。剪刀等薄工具按可见外缘和孔洞建模，树干与冠幅清楚的树按轮廓拟合。其余物体可使用 TripoSR 估计完整网格。切回「仅目标」可检查来自照片的可见点，也可下载单独的补全 PLY。 [咖啡杯与盘修复前后](eval/tableware-repair.jpg) · [苹果正侧背对照](eval/surface-cloud-comparison.jpg)

## 构建 3D 场景

### 单图网格与漫游

安装主项目后，在含 Node.js 和 npm 的环境构建浏览器资源，再启动 `app.py`。

```bash
bash scripts/setup_world_viewer.sh
```

上传照片后切到「单图生成 3D 场景」，点击「从照片生成整场景」。默认使用项目启动的本地视觉模型识别场景类型和主要物体。可选填画外信息。在「场景类型与文件导入」中可以指定类型、导入同一张照片的规划 JSON 或重开 GLB。服务端配置 `DEEPSEEK_API_KEY` 后，网页会额外提供 DeepSeek 规划选项，选中时才发送照片和补充说明。

想先看详细提示词，可以选择「本地细化」并点击「仅分析照片，生成提示词」。模型先定位整图，再看编号局部图，提示词包含主体方位、投影框、可见颜色、材质和形状。分类冲突进入待确认项。文字支持复制，结构化场景规划可下载为 JSON。同一会话中，照片、补充说明、场景类型、规划方式和导入文件相同时，随后生成的网格复用刚分析的规划，省去第二次模型调用。TripoSR 仍以分割后的照片为输入，文字用于描述场景和人工复核。

```bash
.venv/bin/python -m scripts.reconstruct_world assets/holdout_followup/photos/M34-000000319935.jpg \
  --plan assets/examples/room-plan.json --profile gpu16 --output .runs/room
```

本地用 DA3 和 SAM 2.1 校准摆位。墙地、开口和常见家具使用几何模板，树等物体从可见轮廓、颜色与深度构建网格，侧后结构由单图估算。要单独查看某个物体，先在「目标点云」标签中用描述提取目标，再点击「仅生成已选目标」，复用当前掩码和深度。GLB 支持浏览、下载和重开。展开「场景表面点云」，可从当前网格采样仅物体或物体与环境，预览并导出 PLY。采样继承场景中的尺寸、位置和单图形状估计。室内、桌面和部分物体已做流程验证，复杂形体和户外还需独立验收。 [客厅照片](assets/holdout_followup/photos/M34-000000319935.jpg) · [客厅规划 JSON](assets/examples/room-plan.json) · [验收记录](eval/acceptance.md#场景规划与网格回放)

安装可选的图生 3D 模型后，网页会提供「照片生成资产 · TripoSR」。Qwen 多模态模型或 DeepSeek 负责整景识别与布局建议，SAM 2.1 裁出各物体，TripoSR 由裁图生成网格和顶点颜色，DA3 校准摆位与相对尺度。环境中的天空和地面仍使用简化模型。TripoSR 无法生成某个物体时，优先用可用的几何模板或照片轮廓恢复该物体，并在场景说明中标注。

照片中两棵树重叠且树干可辨时，TripoSR 模式先用后树自己的可见树冠估算被挡轮廓，再生成独立网格。生成后沿原相机的重叠视线核对先后顺序。用「查看物体」可单独查看一棵树，选回「全部物体」恢复原场景。「左移」和「右移」可查看透视变化。

树干和树冠可辨时，两种网格模式都按原照的逐层冠幅生成圆冠或锥冠，并约束前后厚度。正面使用照片颜色，TripoSR 模式用模型颜色辅助补全侧后纹理。单独查看树时，可用「左侧」「右侧」「背面」检查形状。

```bash
bash scripts/setup_asset_model.sh
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python app.py --profile gpu16 --asset-device cuda:0 --asset-resolution 80
```

多卡可选另一个 CUDA 设备承担资产生成。实验室使用 128 网格分辨率，轻量配置可降到 80。网页的 DeepSeek 选项从服务进程读取 `DEEPSEEK_API_KEY`，密钥可以在终端用 `read -rs DEEPSEEK_API_KEY` 输入，再执行 `export DEEPSEEK_API_KEY` 和启动命令。

### 点云分层预览

先上传苹果和梨照片并生成红苹果点云。切到「点云分层预览」，填入「选择红苹果右边的黄色梨」，点击「从当前照片建场景」。已提取的目标自动加入，最多可提取 3 个物体。也能直接上传照片并逐行填写物体描述，用一次深度推理建立所有图层。

右侧可旋转、缩放、隐藏背景或聚焦一个物体，切换原始点云和清理版。预览默认最多 12 万点，导入高密度 PLY 时可切到「原始点云」并选 30 万。下载的清理版 PLY 保留全部清理后的点，场景 ZIP 保存所有原色图层和坐标信息，可以重新导入。也能直接导入含 XYZ 的顶点型 PLY，颜色可选。 [样例照片](assets/examples/apple-and-pear.jpg) · [场景验收](eval/acceptance.md#3d-场景扩展)

「六向正交视图」按同一尺度渲染前、后、左、右、俯、仰六个方向。可选深度、高度或横向，每个轴均分六个不重叠的切片，二维视图和可旋转预览同步更新。照片遮挡处没有采样，导入 PLY 时视向按文件的 XYZ 坐标解释。

### 多视角实验

对同一静止场景拍摄 2–24 张相互重叠的照片，按拍摄顺序传入。想覆盖背面就需要绕拍，并保持相邻画面有重叠。顶部和底部需要相应高度的观测。主档首次运行会下载 DA3-Base 的固定版本。输出路径包含点云、可导入网页的场景包、配准数据以及每个视角的有效重叠记录。

```bash
export HF_HOME="$PWD/.cache/huggingface"
.venv/bin/python -m scripts.fuse_scene --profile lab96 --output .runs/reconstructed \
  /path/to/scene/view01.jpg /path/to/scene/view02.jpg
```

轻量档可用 `--profile gpu16 --resolution 336 --memory-gib 12 --dense`。加密模式将每视角采样上限提到 16 万，并将融合体素边长减半，最终输出上限仍为 100 万点。TUM 盆栽留出背面的逐像素深度吻合率由 0.70% 提升到 3.83%，同等 ±2 像素范围下由 13.90% 提升到 38.09%。默认使用相对尺度。已有标定时，可用 `--cameras` 导入与图像顺序对应的 NPZ，键为 `intrinsics` 和世界到相机的 `extrinsics`。独立测得米制比例后，可用 `--meters-per-unit` 指定换算系数。 [加密融合记录](eval/acceptance.md#加密融合与可见深度校准)

已知米制内参和位姿时，使用 `--depth-backbone large --meters-per-unit 1 --dense --surface-method depth-grid` 生成带跨视角支持的网格。主档分辨率为 756，16 GB 预算可用 `--profile gpu16 --memory-gib 14`（分辨率 630）。首次加载会下载约 1.64 GB 的 DA3 Large 1.1 权重。原六组彩照回归全部过线；同三场景新增的参考视角通过 1/6，跨视角精度仍有波动。 [复现命令与验收](eval/acceptance.md#重建质量整改复验)

`--tsdf` 可复现初版连续表面实验。显存更小的条件下，可使用原模型配 `--stereo-refine --surface-method tsdf-patches`，重叠彩照可为局部表面提供额外几何约束。 [低占用方案对照结果](eval/surface_repair_checks.json)

有传感器提供的已配准深度时，可用 `python -m scripts.fuse_rgbd --help` 查看传入方式。该路径用实测深度定位表面，再用其他视角剔除与自由空间矛盾的部分。在同一批留出图上，全部 6 组超过原 DA3 加密点云基线门槛。与同输入 RGB-D 点云比较，通过 1/3。 [实测深度命令与判分](eval/acceptance.md#实测深度路径) · [逐帧结果](eval/rgbd_quality_checks.json)

网格产物是 `surface.glb` 和表面采样 `surface.ply`。在「单图生成 3D 场景」展开「场景类型与文件导入」，打开不超过 64 MB 的 GLB，可侧移、旋转、重新下载。在「场景表面点云」选「物体与环境」可另存 PLY。

## 评测、代码与许可

用自己的照片时，想检查某只杯子、盘子或其他物体，可以先在「目标点云」中用方位和外观指定它，必要时修正目标区域，然后补全并旋转查看。两档模型在 4 张新实拍图上都成功补全了 3 个指定目标。让系统自动生成整景时，轻量档正确还原其中 2 个，主档还原 1 个；透明杯的杯腔和严重遮挡的长方盘是本轮的具体失败例。 [两档逐图验收与复测方法](eval/acceptance.md#新照片上传与形状验收)

冻结点云集的第二批常规图中，主档完整通过 39/50，轻量档 37/50。当前场景功能已完成开发样本回归，完整场景的独立复验仍待完成。 [验收记录](eval/acceptance.md) · [独立样本与判分](eval/holdout.md) · [当前场景数据](eval/current_scene_checks.json) · [实验报告 PDF](report.pdf) · [实验报告 Word](report.docx)

`app.py` 是入口，`pipeline/` 保存推理模块，`configs/` 保存两档模型和显存参数，`assets/` 保存样例和许可，`eval/` 保存评分、逐图结果及关键证据。代码采用 MIT。 [项目许可](LICENSE) · [上游、模型及图片](NOTICE.md)
