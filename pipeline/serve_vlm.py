"""Launch the profile's inference server."""

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlparse

from .config import PROFILES, load_profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, default="lab96")
    parser.add_argument("--gpu-fraction", type=float, help="Override the VLM share for a capped test.")
    parser.add_argument("--eager", action=argparse.BooleanOptionalAction, default=True,
                        help="Run vLLM without CUDA graph compilation.")
    args = parser.parse_args()
    profile = load_profile(args.profile)
    url = urlparse(profile.vlm_url)
    fraction = profile.vlm_gpu_fraction if args.gpu_fraction is None else args.gpu_fraction
    if not 0 < fraction <= 1:
        parser.error("--gpu-fraction must be between 0 and 1.")
    if profile.vlm_quantization == "bitsandbytes":
        from .serve_quantized import serve_quantized

        serve_quantized(profile, fraction, url.hostname, url.port)
        return
    media_limit = {
        "image": {"count": 1, "width": profile.vlm_image_side, "height": profile.vlm_image_side},
        "video": 0,
    }
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", profile.vlm_model,
        "--served-model-name", profile.vlm_model,
        "--host", url.hostname,
        "--port", str(url.port),
        "--dtype", profile.vlm_dtype,
        "--max-model-len", str(profile.vlm_context),
        "--max-num-seqs", "1",
        "--gpu-memory-utilization", str(fraction),
        "--limit-mm-per-prompt", json.dumps(media_limit),
        "--mm-processor-cache-gb", "0",
    ]
    if profile.vlm_quantization:
        command.extend(("--quantization", profile.vlm_quantization))
    if profile.vlm_revision:
        command.extend(("--revision", profile.vlm_revision, "--tokenizer-revision", profile.vlm_revision))
    if args.eager:
        command.append("--enforce-eager")
    os.environ["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), os.environ.get("PATH", "")))
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
