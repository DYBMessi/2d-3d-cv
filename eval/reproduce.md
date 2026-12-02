# 安装与复现

按 [README](../README.md) 选择模型并启动两个进程。实测设备为 Ubuntu 24.04、Python 3.12、RTX PRO 6000 Blackwell Server Edition（97,887 MiB）和 NVIDIA 驱动 580.178.04。当前两档模型固定到配置文件的检查点版本。

实验室历史复现从空模型缓存开始，依赖使用本地 wheelhouse。下载与安装并行，至首次旋转 25 分 51 秒整，三图运行完成约 26 分 04 秒。默认 PyTorch CDN 下载曾超时。测试记录中的冷启动用时依赖实验室带宽和依赖缓存。 [计时锚点](reproduction/cold/timing.csv) · [完整历史命令和日志](archive.md)

## 浏览器冒烟

在运行中的默认应用旁另行安装 Playwright 和 Chromium，然后执行文本、语音与几何测试。

```bash
.venv/bin/python -m eval.check_geometry
uv pip install --python .venv/bin/python playwright
.venv/bin/python -m playwright install chromium
.venv/bin/python -m eval.browser_check --max-display-s 15 --output .runs/browser
.venv/bin/python -m eval.voice_check --output .runs/voice.csv
```

语音测试使用 `eval/voice_samples/` 的五条普通话 WAV 作为 Chromium 虚拟麦克风输入。外部客户端从远程访问时使用本机 SSH 转发后的 localhost 页面。

## 下载与缓存

已有 CUDA wheelhouse 时，安装前设置 `VISUAL_DEMO_CUDA_WHEELS=/path/to/wheels`。同目录含普通 Python 依赖时，也可设置 `UV_FIND_LINKS=/path/to/wheels`。连接 Hugging Face 的代理对 Xet 支持不稳时，可以设置 `HF_HUB_DISABLE_XET=1`。分片续传命令按固定版本和 SHA-256 校验大文件。补齐后再次运行 README 的模型预取检查。

```bash
.venv/bin/python scripts/prefetch_qwen.py Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --workers 48 --use-hf-proxy
```

## 优化版干净克隆

被测应用代码提交 `4de5560`。新环境安装耗时 35.465 秒，依赖来自实验室 wheelhouse。使用已有的固定模型缓存，启动 VLM 到完成三图复测共 59.767 秒。苹果、咖啡杯和玻璃茶杯分别在 3.262、3.608 和 3.499 秒显示可旋转点云，整卡峰值 8,918 MiB。 [安装](optimization/clean_setup.log) · [浏览器](reproduction/final-clean/browser.log) · [显存](reproduction/final-clean/gpu-trace.csv) · [旋转截图](screenshots/apple-rotated.png)

独立同学按 README 操作的验收待记录。历史 25 分 51 秒测量覆盖空模型缓存，本轮新克隆测量复用了相同模型检查点。
