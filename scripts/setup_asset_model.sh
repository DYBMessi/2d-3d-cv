#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

source_dir=.upstream/triposr
revision=107cefdc244c39106fa830359024f6a2f1c78871
if [[ ! -d "$source_dir/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/VAST-AI-Research/TripoSR.git "$source_dir"
fi
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" || ! -f "$source_dir/tsr/system.py" ]]; then
    git -C "$source_dir" sparse-checkout set tsr
    git -C "$source_dir" checkout --detach "$revision"
fi

uv pip install --python .venv/bin/python scikit-image
.venv/bin/python - "$source_dir" <<'PY'
from pathlib import Path
import sys

base = Path(sys.argv[1]) / "tsr"
path = base / "models/isosurface.py"
code = path.read_text()
if "from torchmcubes import marching_cubes" in code:
    code = code.replace("from torchmcubes import marching_cubes", "from skimage.measure import marching_cubes")
    start = code.index("        try:\n")
    end = code.index("        v_pos = v_pos /", start)
    code = code[:start] + (
        "        vertices, faces, _, _ = self.mc_func(level.detach().float().cpu().numpy(), 0.0)\n"
        "        v_pos = torch.from_numpy(vertices.copy())\n"
        "        t_pos_idx = torch.from_numpy(faces.copy()).long()\n"
    ) + code[end:]
    path.write_text(code)
path = base / "utils.py"
code = path.read_text()
if "\nimport rembg\n" in code:
    path.write_text(code.replace("\nimport rembg\n", "\n").replace(
        "    if do_remove:\n        image = rembg.remove", "    if do_remove:\n        import rembg\n\n        image = rembg.remove"))
path = base / "models/tokenizers/image.py"
code = path.read_text()
if 'revision="f205d5d8e640a89a2b8ef0369670dfc37cc07fc2"' not in code:
    path.write_text(code.replace('filename="config.json",', 'filename="config.json",\n'
                                 '                    revision="f205d5d8e640a89a2b8ef0369670dfc37cc07fc2",'))
PY

export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
.venv/bin/hf download stabilityai/TripoSR config.yaml model.ckpt --revision 5b521936b01fbe1890f6f9baed0254ab6351c04a
.venv/bin/hf download facebook/dino-vitb16 config.json --revision f205d5d8e640a89a2b8ef0369670dfc37cc07fc2
