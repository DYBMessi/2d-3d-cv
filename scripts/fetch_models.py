"""Prefetch the model snapshots used by an application profile."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from huggingface_hub import snapshot_download

from pipeline.config import PROFILES, load_profile
from pipeline.segmentation import SAM2_MODEL, SAM2_REVISION
from pipeline.voice import MODEL_ID, MODEL_REVISION


def fetch(spec):
    repo, revision, patterns = spec
    start = perf_counter()
    snapshot_download(repo, revision=revision, allow_patterns=patterns,
                      ignore_patterns=(".gitattributes", "*.md", "LICENSE*"))
    print(f"{repo} {revision} ready in {perf_counter() - start:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", choices=PROFILES, default="gpu16")
    args = parser.parse_args()
    profile = load_profile(args.profile)
    models = (
        (profile.vlm_model, profile.vlm_revision, None),
        (profile.depth_model, profile.depth_revision, None),
        (SAM2_MODEL, SAM2_REVISION, "sam2.1_hiera_tiny.pt"),
        (MODEL_ID, MODEL_REVISION, None),
    )
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        list(pool.map(fetch, models))


if __name__ == "__main__":
    main()
