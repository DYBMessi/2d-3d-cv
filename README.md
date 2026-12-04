# Single-Photo 3D Reconstruction

**English** · [简体中文](README.zh-CN.md)

Upload a photo, name an object in Chinese, and rotate its colored point cloud in the browser. The app can also estimate a whole object from its visible outline or assemble the objects in the photo into a 3D scene. Download point clouds as PLY and scenes as GLB.

![Apple and pear input photograph and reconstructions from matching viewpoints](eval/fruit-comparison.jpg)

*Apple and pear.* Read across each row from photograph to previous and updated reconstruction. The top row shows the full scene from the original viewpoint. The other rows isolate the apple and the pear from the right, so you can inspect the apple’s flank and the pear’s narrowing neck. The far side is estimated from the single photograph. [Input photo](assets/examples/apple-and-pear.jpg)

| Coffee-table photograph | Scene exported by the app |
| --- | --- |
| ![A mug, spoon and plates on a table](assets/examples/coffee-and-spoon.jpg) | ![Browser render showing the spoon on the front plate, the mug and the pastry on the rear plate](assets/examples/coffee-scene.png) |

Select the spoon in the scene to compare its bowl and handle with the original photo crop. Rotate the spoon to inspect the hollow, then switch back to the full table to see where it rests. The same control lets you inspect the mug handle or a plate rim. [Spoon comparison](eval/spoon-comparison.jpg) · [Pastry and plate placement](eval/plated-food.jpg) · [Cup and plate comparison](eval/tableware-repair.jpg)

On seven existing spoon photos, the final lightweight regression passed the specified spoon in **6/7** selected-object runs and **7/7** automatically generated scenes. The preceding release passed **5/7** and **6/7**, respectively. These shape checks score one designated spoon per photo. [Earlier per-photo scores](eval/spoon_checks.json) · [Final regression scores](eval/instance_controls.json)

## Similar objects and occlusion

Choose **交叠银勺** (stacked spoons), open **单图生成 3D 场景**, and click **从照片生成整场景**. Select a spoon in the object list. A marker in the photo identifies its handle. **放大物体** shows that mesh on its own; switch back to the full scene to check which bowl covers the other. Try **木勺** (wooden spoon), **前后两杯** (overlapping cups), or upload a photo and describe the object by color, handle direction or position.

![The original stacked spoons and the two meshes selected separately in the browser](eval/utensil-instances.jpg)

A crop around a hand or dish helps the local model count utensils. Mask R-CNN proposes visible instances at several scales, and SAM 2 refines their outlines. The program fits each mesh separately and checks whether a modeled sink or pan hides metal that is visible in the photo. If a single spoon and a fork share a bounding box, the system checks which handle each model found before adding a second spoon. The covered part of the lower spoon is inferred from its visible rim and the neighboring bowl. Model setup downloads the detector (177 MiB). [Torchvision model card](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn_v2.html)

The first revision recovered the original wooden spoon and separated the original stacked pair. In the first held-out batch, both profiles passed **0/5** spoon-pair scenes. After using those photos to diagnose missed objects and depth-order errors, the final revision passed **2/5** with the lightweight profile and **4/5** with the lab profile on the same five photos. Those are regression results. [First batch and regressions](eval/instance_checks.json)

The table below compares both revisions on the **same 10 COCO val2017 photos held out from project development**. Each photo has two designated objects of the same class, with overlapping reference boxes. Five of the ten are spoon pairs. The other five comprise a fork pair, two cup pairs, a bottle pair, and an apple pair.

| Profile | Prompt-selected asset (10 photos) | Both designated objects in the automatic scene (10 photos) | Spoon-pair subset (5 of 10 photos) |
| --- | ---: | ---: | ---: |
| Lightweight (8B) | 4/10 → 4/10 | 0/10 → 1/10 | 0/5 → 1/5 |
| Lab (27B) | 4/10 → 6/10 | 1/10 → 2/10 | 0/5 → 1/5 |

Each cell shows passes from the initial repair → frozen final reconstruction build. The selected-asset workflow is a separate run guided by a Chinese prompt. The automatic-scene workflow requires two distinct meshes matched one-to-one to the two designated instances. Both must reach visible silhouette IoU ≥ 0.50 from the input camera and neighbor leakage ≤ 0.25. The leakage rate uses the smaller of the predicted area and the neighbor-only reference area as its denominator. Failed exports count in the totals. This test scores projected visible geometry for the designated instances.

In the final revision, the lightweight profile passed **V03** in the automatic scene, and the lab profile passed **V03 and V08**. The V03 spoons have overlapping reference boxes and a 9-pixel gap between their visible masks. The V06 forks both passed when projected separately. After assembly, one lab-profile fork dropped from **0.760 to 0.330** IoU. [Scores and thresholds](eval/instance_followup.json) · [Scoring implementation](eval/instance_checks.py)

![Visible reference, previous scene, final isolated meshes and final assembled scene on other photographs](eval/instance-validation.jpg)

To rerun the examples, upload the original photographs and use the prompts and profiles in the evaluation records. [V03 spoons](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000088040.jpg) · [V06 forks](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000017714.jpg) · [V10 apples](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000537506.jpg)

[Full protocol and reproduction commands](eval/acceptance.md#相似物体与遮挡的逐件验收) · [Earlier cross-photo contact sheet](eval/instance-pairs.jpg)

## Run locally

You need Linux x86_64, Git, Python 3.12, uv, an NVIDIA GPU with a CUDA 13.0-compatible driver, and Node.js with npm for the scene viewer. Allow about 30 GiB for the lightweight environment and models. Its vision-language model downloads about 17.53 GB of original weights and loads them in 4-bit precision. [Install uv](https://docs.astral.sh/uv/getting-started/installation/) · [Tested environment](eval/reproduce.md)

In the first terminal, install the lightweight profile, build the viewer, fetch the models, and start the local vision-language server.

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

In a second terminal, run the app from the same repository directory.

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/.cache/huggingface"
.venv/bin/python app.py --profile gpu16
```

Open **http://localhost:7860**. For a remote workstation, forward port 7860 over SSH. The interface and speech input are in Chinese. Click **苹果与梨** (Apple and pear) to load the first photo and its prompt, then **生成点云** (Generate point cloud).

| Profile | Vision-language model | Single-image depth | Python environment |
| --- | --- | --- | --- |
| `gpu16` | Qwen3-VL-8B, 4-bit NF4 | DA3 Small, relative scale | Both processes use `.venv` |
| `lab96` | Qwen3.6-27B, BF16 | DA3 Metric Large, estimated metric scale | Use `lab96` in the setup, fetch and launch commands. Start the vision-language server with `.venv-vlm/bin/python` |

Both profiles use SAM 2.1 Tiny for masks and Faster Whisper Small for speech. The 16 GB budget test ran on a 96 GB GPU with `--gpu-fraction 0.115` on the vision-language server and `--depth-memory-gib 4` on the app. Those settings describe that test machine. A physical 16 GB GPU has yet to be tested.

## Work with a photo

**Select and inspect an object.** Upload a JPG or PNG, or choose an example. For the fruit photo, try `找黄色梨左边的红苹果` (“find the red apple to the left of the yellow pear”). You can also hold **按住说话**, release, edit the transcription, and submit it. All three tabs share the current photo. Changing it clears the previous results. [Voice demo](eval/voice_demo.mp4)

The initial cloud comes from the visible surface. A local vision-language model locates the target, SAM estimates its mask, and Depth Anything 3 supplies the depth for back-projection. Drag to rotate. Choose **仅目标** (Target only) to view the points exported in the target PLY. If background pixels have slipped into the mask, open **修正目标区域** to add foreground points, exclude background points, or redraw the box. For a thin trail caused by background depth leaking across an edge, **仅目标 · 修正边缘** exports an edge-corrected PLY. [Edge correction example](eval/depth-edge-comparison.jpg)

**Estimate the hidden surface.** Click **补全物体点云** (Complete object point cloud), then use the front, side, and back views. This produces a second PLY sampled over an estimated mesh. For a whole apple or pear, the app measures the outline at successive heights to fit the two flanks and the shoulder, then samples peel color from the photo. For cups, the fit uses the body outline and looks for handle openings on each side. Shallow plates use their rims, flat tools use their outlines and holes, and trees with a visible trunk use the width of the crown at different heights. The optional TripoSR model handles other shapes.

**Inspect layers.** Open **点云分层预览**, enter up to three object descriptions on separate lines, and click **从当前照片建场景**. Use the six orthographic views to inspect point coverage, or slice the cloud by depth, height, or horizontal position. You can hide the background, focus a layer, export a cleaned PLY, and reopen a scene ZIP. The preview shows up to 120,000 points by default. The raw view can display up to 300,000, and the cleaned download keeps all retained points. [Six-view workspace](eval/six-views-apple.png)

**Use a phone photo.** The upload limit is 64 MB. Images above 24 and up to 64 megapixels are scaled to a longest side of 4096 pixels. The app reads EXIF orientation and uses the 35 mm equivalent focal length when available. Export HEIC photos as JPEG before uploading. For a handled cup, a view that shows the mouth and the opening inside the handle gives the fit more evidence.

## Build and reopen a scene

Open **单图生成 3D 场景** and click **从照片生成整场景**. The local planner identifies the scene and its main objects. Depth and masks guide their placement. Under **查看物体**, select an object to see its photo crop beside the controls. Click **放大物体** for a close view and drag to inspect the sides and underside. Select **全部物体** to restore the scene. Download the GLB and reopen it under **场景类型与文件导入**. The **场景表面点云** panel samples the object meshes, with or without the environment, and exports them as PLY.

- To reconstruct just the object you selected in the point-cloud tab, click **仅生成已选目标**. The app reuses its mask and depth.
- To inspect the plan first, choose **本地细化** (Detailed local planning) and click **仅分析照片，生成提示词**. The model reviews two enlarged object crops at a time against the full photograph and records each object’s color, material and visible shape. Copy the description or download the plan JSON. Building the scene reuses that plan while the photo and settings match.
- The mesh builder uses simplified walls, floors, openings and common furniture. For overlapping trees with visible trunks, it fits each crown separately and estimates the part hidden in the photograph. A single photo leaves the far side and exact dimensions uncertain. [Living-room photo](assets/holdout_followup/photos/M34-000000319935.jpg) · [Saved room plan](assets/examples/room-plan.json) · [Room reconstruction example](eval/planned-world.jpg)

To enable TripoSR for image-based mesh and vertex color estimation, install its optional weights (about 1.6 GiB), then restart the app. The 80-cell grid fits the lightweight setup. The lab tests also used 128. You can assign the model to another visible CUDA device.

```bash
bash scripts/setup_asset_model.sh
.venv/bin/python app.py --profile gpu16 --asset-device cuda:0 --asset-resolution 80
```

Scene planning defaults to the local model. Setting `DEEPSEEK_API_KEY` in the app server environment adds a DeepSeek planning option. Selecting it sends the photo and your notes to that API. To replay the included room plan from the command line, run

```bash
.venv/bin/python -m scripts.reconstruct_world assets/holdout_followup/photos/M34-000000319935.jpg \
  --plan assets/examples/room-plan.json --profile gpu16 --output .runs/room
```

## Multi-view reconstruction

For a measured view of the far side, photograph the same stationary scene from overlapping positions around it. Pass 2–24 photos in capture order. The output includes a fused point cloud, a scene ZIP, camera data, and per-view overlap records.

```bash
export HF_HOME="$PWD/.cache/huggingface"
.venv/bin/python -m scripts.fuse_scene --profile lab96 --output .runs/reconstructed \
  /path/to/scene/view01.jpg /path/to/scene/view02.jpg
```

- The default uses relative scale. For a smaller GPU budget, try `--profile gpu16 --resolution 336 --memory-gib 12 --dense`. Dense mode retains more samples per view and halves the voxel size. The final cloud is capped at one million points.
- With known cameras, pass an NPZ containing `intrinsics` and world-to-camera `extrinsics` via `--cameras`. For calibrated views in meters, `--depth-backbone large --meters-per-unit 1 --dense --surface-method depth-grid` produces both `surface.glb` and `surface.ply`. The tested resolutions were 756 for `lab96` and 630 for `gpu16` with `--memory-gib 14`. DA3 Large 1.1 adds about 1.64 GB of weights. `--tsdf` and `--stereo-refine --surface-method tsdf-patches` reproduce earlier fusion methods. [Calibration and scoring](eval/acceptance.md#重建质量整改复验)
- For registered RGB-D frames and measured poses, use `.venv/bin/python -m scripts.fuse_rgbd --help`. This path fuses measured depths and checks consistency across views. [RGB-D example and reproduction steps](eval/acceptance.md#实测深度路径)

## Evaluation and code

On the apple-and-pear example in the lightweight profile, overlap between the reconstructed outline and the reference silhouette in the original view rose from 0.8535 to 0.9265 for the apple and from 0.7922 to 0.9277 for the pear (intersection over union, IoU). Both fruits passed the shape checks on this example. On four development photos, a close-up could make the segmenter select the white background. After recovering a single contrasting foreground and checking ambiguous fruit labels, both lightweight workflows improved from 1/4 to 4/4 on those photos. On a separate bitten apple, both lightweight workflows recognized the damage and used the photo-based mesh.

On three new whole-fruit photos held out of development, each workflow went from 0/3 to 2/3. The separate apple and the mottled pear passed. The pear held in a hand was placed too far from its image position. Both workflows identified the apple slices in a separate lunchbox photo, but their projected outline missed the threshold. [Fruit measurements](eval/fruit_checks.json)

Four additional turntable objects had real photographs from the opposite side. Mean silhouette IoU against the view about 180° away rose from 0.799 to 0.814. Three outlines improved and one declined. [Opposite-view measurements](eval/fruit_orbit.json)

The tableware upload benchmark scores one designated object per photo. It projects the mesh in isolation for both the target-completion workflow and the mesh selected from an automatically generated scene. It checks the projected outline and object-specific geometry, such as the number of handle openings on a cup.

| Tableware and control photos | Lightweight target | Lightweight scene | Lab target | Lab scene |
| --- | ---: | ---: | ---: | ---: |
| 8 development photos | 8/8 | 8/8 | 7/8 | 6/8 |
| 4 held-out photos | 3/4 | 2/4 | 3/4 | 1/4 |

On the held-out tableware photos, the transparent glass could acquire a sealed top in the scene, and a heavily occluded rectangular plate could fragment or disappear. [Upload results per photo](eval/tableware_uploads.json)

**Visible-surface point clouds.** On the fixed 20-photo regression set, the optimized lightweight and lab profiles reached **19/20** and **18/20** full passes. In the second independent set of 50 routine photos, both profiles located the target on **48/50**. Full passes also required a mask of sufficient precision and coverage and recognizable geometry after rotation. The lightweight and lab profiles reached **37/50** and **39/50**, below the **46/50** acceptance threshold. [Protocol](eval/holdout.md) · [Per-photo scores](eval/optimization/followup.csv)

**Single-photo indoor scenes.** On six independent photos, the object-mesh version passed the source-view layout check on **5/6** (lightweight) and **4/6** (lab). Both profiles passed browser navigation and GLB reopening on **6/6** and far-side geometry on **0/6**. [Indoor scene scores](eval/world_shapes.csv) · [Protocol](eval/acceptance.md#triposr-物体形体补全复测)

**Calibrated multi-view scenes.** The RGB mesh passed **6/6** scene/profile combinations on the original reference views used for resolution selection, and **1/6** on nine additional reference views of the same three scenes. Measured RGB-D fusion passed **6/6** against the RGB point-cloud baseline and **1/3** against point clouds built from the same RGB-D inputs. [RGB results](eval/surface_repair_checks.json) · [RGB-D results](eval/rgbd_quality_checks.json) · [Public technical report (PDF)](report.pdf) · [Public technical report (Word)](report.docx)

`app.py` starts the web app. `pipeline/` contains the inference and geometry code, `configs/` the two model profiles, `assets/` the examples and image credits, and `eval/` the scripts, scores and comparisons. The code is MIT-licensed. The fruit photograph by Yves Geissbühler and the coffee photograph by www.Pixel.la Free Stock Photos are CC0. The gallery includes renderings generated from those photographs. [Code license](LICENSE) · [Photo credits](assets/examples/SOURCES.md) · [Third-party notices](NOTICE.md)
