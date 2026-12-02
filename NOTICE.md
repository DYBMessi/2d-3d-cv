# 第三方来源与许可证

[MIT](LICENSE) 适用于仓库自有代码和文档。下列依赖和素材分别遵循原有许可。

| 项目 | 用途与许可 |
| --- | --- |
| Apollo-Spatial-VLM | 参考架构及官方基线验证，提交 `2724c76fd4e4ee54b794d4b5d5034fce0167d05c`。运行记录中的 Apollo 服务来自上游独立检出。 [上游仓库](https://github.com/mraad/Apollo-Spatial-VLM/tree/2724c76fd4e4ee54b794d4b5d5034fce0167d05c) |
| Depth Anything 3 | 深度推理及原始 Sydney Opera House 示例图，历史截图包含该照片。DA3 源码使用 Apache 2.0。 [固定源码及许可](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/41736238f5bced4debf3f2a12375d2466874866d) · [官方原图](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/41736238f5bced4debf3f2a12375d2466874866d/assets/examples/SOH/000.png) · [Metric Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE) · [Small](https://huggingface.co/depth-anything/DA3-SMALL) |
| DA3 Large 1.1 | 多视角彩照重建，模型权重采用 Apache 2.0。 [固定版本](https://huggingface.co/depth-anything/DA3-LARGE-1.1/tree/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c) |
| Qwen | 视觉语言模型，Apache 2.0。 [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) · [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| Torchvision Mask R-CNN | 用 COCO_V1 公开权重复核不同餐具的可见掩码。Torchvision 源码使用 BSD-3-Clause，COCO 照片沿用各自拍摄者的许可。权重由安装脚本从 PyTorch 下载。 [官方模型卡](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn_v2.html) · [源码许可](https://github.com/pytorch/vision/blob/main/LICENSE) · [COCO 使用条款](https://cocodataset.org/#termsofuse) |
| SAM 2.1 | 目标掩码。SAM 2 代码及检查点采用 Apache 2.0。 [代码和许可](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) · [Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) |
| TripoSR | 可选的图生 3D 资产模型，代码和权重采用 MIT。 [固定源码](https://github.com/VAST-AI-Research/TripoSR/tree/107cefdc244c39106fa830359024f6a2f1c78871) · [模型和许可](https://huggingface.co/stabilityai/TripoSR) |
| Faster Whisper | 中文转写，库和 Small 模型使用 MIT。 [代码及许可](https://github.com/SYSTRAN/faster-whisper) · [Small 模型](https://huggingface.co/Systran/faster-whisper-small) |
| Gradio | 界面与点云预览，Apache 2.0。 [项目与许可](https://github.com/gradio-app/gradio) |
| Three.js | GLB 漫游和环绕查看，MIT。 [许可证](https://github.com/mrdoob/three.js/blob/r181/LICENSE) |

- 苹果、咖啡和茶杯样例来自 Wikimedia Commons。相应截图保留这些图片的署名和许可，其中含茶杯的衍生图片按 CC BY-SA 2.0 提供。 [逐素材来源](assets/examples/SOURCES.md)
- 历史鲁棒性与两批独立测试目录中随仓库提供的 COCO 照片采用 CC BY 2.0。相关测试截图和报告对照图裁切或添加了预览和标注，原照作者和链接按用例编号查询。 [历史样本来源](assets/robustness/SOURCES.md) · [首批独立来源](assets/holdout/README.md) · [二次独立来源](assets/holdout_followup/README.md)
- 勺子修复对照使用 Pixel.la 的 CC0 咖啡桌照片及本项目的网页输出。其他勺子照片来自 COCO，各图编号、许可、轮廓与评分见记录。 [勺子照片清单](eval/spoon_checks.json)
- 杯盘跨照片上传实验使用其他 COCO 照片。原作许可随照片而异，清单逐张给出作者原页、许可和文件摘要。公开材料仅保留这些索引、判分与数值图表。 [上传复测记录](eval/tableware_uploads.json)
- 苹果和梨的转台背面轮廓实验采用华盛顿大学 RGB-D Object Dataset（Kevin Lai、Liefeng Bo、Xiaofeng Ren、Dieter Fox，ICRA 2011）。原数据供非商业研究和教育使用。仓库提供帧号、校验和、数值和复测代码。 [数据集与引用说明](https://rgbd-dataset.cs.washington.edu/dataset.html) · [反向轮廓实测](eval/fruit_orbit.json)
- 水果网页对照图使用 Yves Geissbühler 的 CC0 苹果与梨照片和本项目的网页截图。其他水果测试图的来源按样本记录，仓库保留复测所需的索引、标注和分数。 [水果逐图清单](eval/fruit_checks.json)
- 录屏和测试样本的中文语音由 Piper 合成。发音文本和录音路径见 [录音复测说明](eval/reproduce.md)。

- 交叠银勺由 Dale Gillard 拍摄，木勺由 tatiana.duiker 拍摄，两张原照采用 CC BY 2.0。前后两杯由 kawaiikiri 拍摄，采用 CC BY-SA 2.0。叠勺逐件放大图包含原照裁图与网页渲染。 [原图与许可](assets/examples/SOURCES.md) · [逐件放大图](eval/utensil-instances.jpg)
- 遮挡实验对照图引用 jules:stonesoup 的《green curry of broccoli soup-2》和 CarbonNYC [in SF!] 的《Clinging Cross》，均采用 CC BY 2.0。图中附有缩略图、参考轮廓和同相机网格投影。 [第一张原照](https://www.flickr.com/photos/stone-soup/6682660963/) · [第二张原照](https://www.flickr.com/photos/carbonnyc/3429681669/) · [许可](https://creativecommons.org/licenses/by/2.0/) · [图册](eval/instance-pairs.jpg)
- 本轮两批遮挡实验的可见轮廓取自 COCO Consortium 的实例标注，按 CC BY 4.0 提供。实验中将多边形转换为像素掩码用于计分，并将它们绘制在对照图中。 [官方使用条款](https://cocodataset.org/dataset/termsofuse.htm) · [许可](https://creativecommons.org/licenses/by/4.0/)
