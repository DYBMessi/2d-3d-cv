"""Generate a colored 3D mesh from a masked photo with TripoSR."""
import logging
from pathlib import Path
import sys

from huggingface_hub import try_to_load_from_cache
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from scipy.spatial import cKDTree
import torch
import trimesh

from .world_assets import paint


NAME = "TripoSR"
_REPO = "stabilityai/TripoSR"
_REVISION = "5b521936b01fbe1890f6f9baed0254ab6351c04a"
_SOURCE = Path(__file__).resolve().parents[1] / ".upstream/triposr"
LOG = logging.getLogger(__name__)
_VIT_KEYS = {"encoder.layer.": "layers.", "attention.attention.query": "attention.q_proj",
             "attention.attention.key": "attention.k_proj", "attention.attention.value": "attention.v_proj",
             "attention.output.dense": "attention.o_proj", "intermediate.dense": "mlp.fc1",
             "output.dense": "mlp.fc2"}


class AssetGenerationError(RuntimeError):
    """The model could not produce a usable mesh."""


def _prune_isolated_fragments(mesh: trimesh.Trimesh) -> int:
    """Remove compact, tiny triangle islands with a clear gap to all other faces."""
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    areas = np.bincount(labels, weights=mesh.area_faces)
    if len(areas) <= 1:
        return 0
    main = areas.argmax()
    if areas[main] <= 0:
        return 0

    triangles = mesh.triangles
    face_min = triangles.min(axis=1)
    face_max = triangles.max(axis=1)
    piece_min = np.full((len(areas), 3), np.inf)
    piece_max = np.full((len(areas), 3), -np.inf)
    np.minimum.at(piece_min, labels, face_min)
    np.maximum.at(piece_max, labels, face_max)
    diameters = np.linalg.norm(piece_max - piece_min, axis=1)
    span = diameters[main]
    # The extent check preserves slender detached geometry with little area.
    candidates = np.flatnonzero((areas <= .001 * areas[main]) & (diameters <= .04 * span))
    if not len(candidates):
        return 0

    face_centers = (face_min + face_max) / 2
    radius = .5 * np.linalg.norm(face_max - face_min, axis=1).max()
    index = cKDTree(face_centers)
    gap = .02 * span
    detached = []
    for candidate in candidates:
        low, high = piece_min[candidate], piece_max[candidate]
        center = (low + high) / 2
        nearby = np.asarray(index.query_ball_point(center, .5 * diameters[candidate] + radius + gap), dtype=np.intp)
        nearby = nearby[labels[nearby] != candidate]
        # AABB distance is a lower bound on surface distance. Uncertain fragments stay.
        bounds_gap = np.maximum(0, np.maximum(low - face_max[nearby], face_min[nearby] - high))
        if np.all(np.linalg.norm(bounds_gap, axis=1) > gap):
            detached.append(candidate)
    if detached:
        mesh.update_faces(~np.isin(labels, detached))
        mesh.remove_unreferenced_vertices()
    return len(detached)


class AssetGenerator:
    def __init__(self, device: str, resolution: int):
        self.device = torch.device(device)
        self.resolution = resolution
        self.model = None
        self.checkpoint = try_to_load_from_cache(_REPO, "model.ckpt", revision=_REVISION)

    @property
    def available(self) -> bool:
        return (_SOURCE / "tsr/system.py").is_file() and isinstance(self.checkpoint, str)

    def _load(self) -> None:
        if self.model is not None:
            return
        if not self.available:
            raise AssetGenerationError("未安装 TripoSR 源码或权重。")
        if str(_SOURCE) not in sys.path:
            sys.path.insert(0, str(_SOURCE))
        from tsr.system import TSR

        config = OmegaConf.load(Path(self.checkpoint).with_name("config.yaml"))
        OmegaConf.resolve(config)
        model = TSR(config)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if hasattr(model.image_tokenizer.model, "layers"):
            # TripoSR embeds a pre-Transformers-5 ViT checkpoint inside its own state dict.
            for key in tuple(state):
                if key.startswith("image_tokenizer.model.encoder.layer."):
                    renamed = key
                    for before, after in _VIT_KEYS.items():
                        renamed = renamed.replace(before, after)
                    state[renamed] = state.pop(key)
        model.load_state_dict(state)
        model.renderer.set_chunk_size(8192)
        self.model = model.eval().to(self.device)

    @torch.inference_mode()
    def generate(self, rgb: np.ndarray, mask: np.ndarray) -> trimesh.Trimesh:
        rows, cols = np.nonzero(mask)
        if len(rows) < 24:
            raise AssetGenerationError("可见目标区域太小。")
        bounds = np.s_[rows.min():rows.max()+1, cols.min():cols.max()+1]
        pixels = np.where(mask[bounds][..., None], rgb[bounds], 128).astype(np.uint8)
        crop = Image.fromarray(pixels)
        crop.thumbnail((425, 425), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (512, 512), (128, 128, 128))
        canvas.paste(crop, ((512-crop.width)//2, (512-crop.height)//2))
        try:
            self._load()
            latent = self.model([canvas], str(self.device))
            mesh, = self.model.extract_mesh(latent, True, resolution=self.resolution)
        except torch.cuda.OutOfMemoryError:
            LOG.warning("TripoSR exceeded GPU memory on %s", self.device)
            raise AssetGenerationError("图生 3D 显存不足，请选择快速预览。") from None
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            LOG.warning("TripoSR mesh generation failed: %s", error)
            raise AssetGenerationError("图生 3D 模型未生成有效网格。") from error
        if len(mesh.faces) < 24 or not np.isfinite(mesh.vertices).all():
            raise AssetGenerationError("图生 3D 模型未生成有效网格。")
        removed = _prune_isolated_fragments(mesh)
        if len(mesh.faces) < 24:
            raise AssetGenerationError("图生 3D 模型未生成有效网格。")
        if removed:
            LOG.info("TripoSR removed %d isolated tiny mesh fragments", removed)
        # The model's canonical view looks from +X with +Z up. Align it with the scene camera.
        mesh.vertices = mesh.vertices[:, [1, 2, 0]]
        return paint(mesh, mesh.visual.vertex_colors[:, :3].copy(), vertices=True)
