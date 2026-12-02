# 实验证据的历史档案

`805 → 73` 是 `eval/` 内 Git 跟踪的文件数。整理前有大量逐轮截图和日志。图片、参考掩码和指令清单仍在当前仓库，汇总分数和逐图 CSV 保留在 `eval/`。

下文的 Git 历史和 `.runs/` 用于实验室复查。候选发布包提供当前代码、许可素材、逐图结果、报告和关键图例。当前树冠、遮挡和六视图回归数据见 [场景检查记录](current_scene_checks.json)。

| 集合 | 独立照片 | 用例 | 素材与清单 |
| --- | ---: | ---: | --- |
| 旧开发与回归 | 30 | 30 | [图与掩码](../assets/robustness/) · [清单](cases.csv) |
| 第一批独立集 | 80 | 90 | [图与掩码](../assets/holdout/) · [清单](holdout.csv) |
| 第二批独立集 | 55 | 55 | [图与掩码](../assets/holdout_followup/) · [清单](holdout_followup.csv) |
| 合计 | **165** | **175** | 第一批有 10 张图各用两条指令 |

根目录保留评测脚本、标签、逐图 CSV、当前验收和少量关键证据。第三阶段及第一次第四阶段的全量截图、临时导出及逐轮日志，可按原路径从 Git 提交 `8aaf478` 查看。

```bash
git show 8aaf478:eval/acceptance.md
git show 8aaf478:eval/stage3_run.md
git show 8aaf478:eval/reproduce.md
```

`.runs/archive/before-optimization/manifest.csv` 记录原路径、长度和 SHA-256。清单中与 Git 提交 `8aaf478` 完全相同的文件可按原路径用 `git show 8aaf478:<文件路径>` 取回；该提交之外的材料仍可在本地档案中查找。

优化轮的原始记录保存在 `.runs/archive/optimized-4de5560/runs/`，文件清单见同级档案的 `evidence-manifest.csv`。逐图 CSV 中的 `screenshot`、`rotated_screenshot` 和 `preview` 相对于 `runs/`。历史深度对照的 PLY 路径相对于 `.runs/archive/legacy-runtime/`。两次干净环境复现分别对应 `61a3c26` 和 `4de5560`，安装与运行日志仍在该档案中。 [优化轮结果](optimization/summary.md)

3D 场景扩展的场景 ZIP、逐次浏览器记录和两视角融合输出在 `.runs/archive/scene-demo/`。`manifest.csv` 记录原始证据的大小与校验和。 [场景验收](acceptance.md#3d-场景扩展)

## 单图整场景

原始证据保存在本项目的 `.runs/archive/world-demo/`，以 `manifest.csv` 核对路径、文件大小和 SHA-256。两档的 `final-lab96/`、`final-gpu16/` 各含 9 张照片逐例截图、浏览器计时和导出的带纹理 GLB。代表样例为 `final-lab96/M34/world.glb`。

原始回归记录包括 `turn_check.jsonl`、`regression.jsonl`、`coffee-retry.jsonl`、`voice.csv` 和 `recover-final.log`。干净环境的安装与执行保存在 `clean-*.log`，评测冻结清单保存在 `candidate.sha256`。 [验收摘要](acceptance.md#单图整场景网格)

## 物体形体补全

原始记录保存在 `.runs/archive/world-shapes/`。两档的 `final-*/` 包含 18 个 GLB、截图、对象统计及浏览器计时，`judgements.json` 记录图像复核，`candidate.sha256` 记录评测冻结版本。旧相机源码与构建产物在 `frozen-viewer/`。`orbit/` 和 `orbit-comparison.jpg` 保存同一 GLB 的相机补测，`NA01-label.jpg`、`M35-label.jpg` 保存参考轮廓核查。 [结果表](world_shapes.csv) · [图例](world-shapes.jpg)

## 场景规划回放

`.runs/archive/world-plan/` 保存本轮规划、网格、浏览器截图和原始记录，`manifest.csv` 记录文件长度及 SHA-256。`cleanup.json` 记录删除的 15 处旧代码、参考克隆、重复权重或临时运行目录。旧缓存和克隆的迁移路径仅用于查阅历史。 [本轮验收](acceptance.md#场景规划与网格回放)

## 跨照片版本整理

本轮从实验室运行目录删除已由固定结果取代的深度调参缓存、早期网格导出、杯子倾角试算和中间浏览器截图，共 463 个文件、1.67 GiB。原始评测照片、掩码、冻结清单、最终分数、模型权重和网页依赖仍可用于复查。12 张新增照片按公开 ID 和 SHA-256 获取，仓库保存复测脚本、逐图结果及两张对照图。 [逐图结果](tableware_uploads.json) · [上传验收](acceptance.md#新照片上传与形状验收)
