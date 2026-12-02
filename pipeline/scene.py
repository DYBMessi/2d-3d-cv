"""Original-color scene layers and a portable, versioned PLY scene bundle."""
from dataclasses import dataclass, field, replace
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import numpy as np
from plyfile import PlyData, PlyParseError
from scipy.spatial import cKDTree

from .depth import DepthMap
from .pointcloud import PLY_VERTEX_DTYPE, backproject, ply_header, write_ply


MAX_POINTS = 1_000_000
VIEW_POINTS = 120_000
MAX_FILE_BYTES = 20 * 1024**2
UNIT_FACTORS = {"relative": 1.0, "m": 1.0, "cm": 0.01, "mm": 0.001}
CAMERA_AXES = "x-right, y-up, z-toward-camera"
CAMERA_TO_VIEW = np.array([1, -1, -1], dtype=np.float32)
DEFAULT_RGB = (186, 197, 210)


@dataclass(frozen=True, eq=False)
class Layer:
    name: str
    xyz: np.ndarray
    rgb: np.ndarray
    transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    pixels: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class Scene:
    layers: tuple[Layer, ...]
    units: str = "relative"
    axes: str = "as-uploaded"
    scale_source: str = "relative"


def photo_scene(frame: DepthMap, objects: list[tuple[str, np.ndarray]], *, estimated_metric: bool) -> Scene:
    if frame.valid.sum() > MAX_POINTS:
        raise ValueError("场景超过 100 万点，请调低深度分辨率。")
    occupied = np.zeros_like(frame.valid)
    layers = []
    # Earlier masks have precedence, including a user-corrected mask if present.
    for name, mask in objects:
        valid = mask & frame.valid
        if not valid.any():
            raise ValueError(f"「{name}」没有独立的有效点，请换一个目标或修正掩码。")
        region = valid & ~occupied
        if region.sum() < 0.25 * valid.sum():
            raise ValueError(f"「{name}」与已有物体高度重叠，请换一个物体或指明方位。")
        xyz, color = backproject(frame, region)
        layers.append(Layer(name, xyz * CAMERA_TO_VIEW, color, pixels=np.flatnonzero(region)))
        occupied |= region
    background = frame.valid & ~occupied
    if background.any():
        xyz, color = backproject(frame, background)
        layers.insert(0, Layer("背景", xyz * CAMERA_TO_VIEW, color, pixels=np.flatnonzero(background)))
    if not layers:
        raise ValueError("照片中没有有效的深度点。")
    units, source = ("m", "monocular-estimate") if estimated_metric else ("relative", "monocular")
    return Scene(tuple(layers), units, CAMERA_AXES, source)


def _read_vertices(stream) -> tuple[np.ndarray, np.ndarray]:
    start = stream.tell()
    count = None
    for _ in range(100):
        line = stream.readline(4096).strip()
        if line == b"end_header":
            break
        if line.startswith(b"element "):
            parts = line.split()
            if len(parts) != 3 or parts[1] != b"vertex" or not parts[2].isdigit() or count is not None:
                raise ValueError("请上传只包含顶点的点云 PLY。")
            count = int(parts[2])
            if not 1 <= count <= MAX_POINTS:
                raise ValueError("PLY 的顶点数须在 1 到 100 万之间。")
        if line.startswith(b"property list"):
            raise ValueError("点云 PLY 的顶点属性须为标量。")
    else:
        raise ValueError("PLY 文件头不完整。")
    if count is None:
        raise ValueError("PLY 中没有顶点。")
    header_size = stream.tell() - start
    stream.seek(start)
    header = stream.read(header_size)
    try:
        if header == ply_header(count):
            payload = stream.read()
            if len(payload) != count * PLY_VERTEX_DTYPE.itemsize:
                raise ValueError("PLY 顶点数与文件长度不符。")
            data = np.frombuffer(payload, dtype=PLY_VERTEX_DTYPE)
        else:
            stream.seek(start)
            if header.splitlines()[1:2] == [b"format ascii 1.0"]:
                wrapper = TextIOWrapper(stream, encoding="ascii")
                try:
                    data = PlyData.read(wrapper)["vertex"].data
                finally:
                    wrapper.detach()
            else:
                data = PlyData.read(stream, mmap="r")["vertex"].data
    except (PlyParseError, OverflowError, IndexError) as error:
        raise ValueError("无法读取 PLY 顶点。") from error
    names = data.dtype.names or ()
    if not all(axis in names for axis in ("x", "y", "z")):
        raise ValueError("PLY 须包含 x、y、z 坐标。")
    coords = np.column_stack([data[axis] for axis in ("x", "y", "z")])
    if not np.isfinite(coords).all() or np.max(np.abs(coords)) > 1e12:
        raise ValueError("PLY 含有无效或超范围的坐标。")
    if all(channel in names for channel in ("red", "green", "blue")):
        rgb = np.column_stack([data[channel] for channel in ("red", "green", "blue")])
        if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255:
            raise ValueError("PLY 的 RGB 颜色无效。")
        if rgb.dtype.kind == "f" and rgb.max() <= 1:
            rgb = rgb * 255
        rgb = np.rint(rgb).astype(np.uint8)
    else:
        rgb = np.full((len(coords), 3), DEFAULT_RGB, dtype=np.uint8)
    return coords.astype(np.float32), rgb


def read_scene(path: Path) -> Scene:
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("请上传 20 MiB 以内的点云或场景包。")
    if path.suffix.lower() == ".ply":
        with path.open("rb") as file:
            xyz, rgb = _read_vertices(file)
        return Scene((Layer("导入点云", xyz, rgb),))
    if path.suffix.lower() != ".zip":
        raise ValueError("请上传 PLY 点云或场景 ZIP。")
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > 5 or sum(entry.file_size for entry in entries) > MAX_FILE_BYTES:
                raise ValueError("场景包最多包含 4 个图层，解压后须在 20 MiB 以内。")
            manifest = json.loads(archive.read("scene.json"))
            if manifest["version"] != 1 or manifest["units"] not in UNIT_FACTORS:
                raise ValueError("场景包版本或坐标单位无效。")
            layers = []
            for index, item in enumerate(manifest["layers"], start=1):
                name, matrix = item["name"], np.asarray(item["transform"], dtype=float)
                if not isinstance(name, str) or not name.strip() or len(name) > 80:
                    raise ValueError("场景图层名称无效。")
                if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                        or not np.allclose(matrix[3], [0, 0, 0, 1])
                        or abs(np.linalg.det(matrix[:3, :3])) < 1e-12):
                    raise ValueError("场景图层的坐标变换无效。")
                xyz, rgb = _read_vertices(BytesIO(archive.read(f"layer-{index}.ply")))
                world = xyz @ matrix[:3, :3].T + matrix[:3, 3]
                if not np.isfinite(world).all() or np.max(np.abs(world)) > 1e12:
                    raise ValueError("场景图层变换后的坐标超出范围。")
                layers.append(Layer(name, xyz, rgb, matrix))
            if not 1 <= len(layers) <= 4 or sum(len(layer.xyz) for layer in layers) > MAX_POINTS:
                raise ValueError("场景总顶点数须在 1 到 100 万之间。")
            axes = manifest["axes"]
            scale_source = manifest["scale_source"]
            if not isinstance(axes, str) or not isinstance(scale_source, str):
                raise ValueError("场景的坐标方向或尺度来源无效。")
            return Scene(tuple(layers), manifest["units"], axes, scale_source)
    except (BadZipFile, KeyError, TypeError, RuntimeError) as error:
        raise ValueError("无法读取场景包，请检查 ZIP 和 scene.json。") from error


def _subset(layer: Layer, indices: np.ndarray) -> Layer:
    pixels = None if layer.pixels is None else layer.pixels[indices]
    return replace(layer, xyz=layer.xyz[indices], rgb=layer.rgb[indices], pixels=pixels)


def clean_scene(scene: Scene) -> Scene:
    layers = []
    for layer in scene.layers:
        xyz = layer.xyz
        if len(xyz) < 64:
            layers.append(layer)
            continue
        low, high = np.quantile(xyz, (0.02, 0.98), axis=0)
        step = max(np.linalg.norm(high - low) / 450, 1e-8)
        _, indices = np.unique(np.floor((xyz.astype(np.float64) - low) / step), axis=0, return_index=True)
        indices.sort()
        # Keep densely sampled fine structures when voxel reduction is too aggressive.
        if len(indices) < 0.80 * len(xyz):
            indices = np.arange(len(xyz))
        nearest = cKDTree(xyz[indices]).query(xyz[indices], k=2)[0][:, 1]
        spacing = max(float(np.quantile(nearest, 0.75)), step)
        far = nearest > spacing * 9
        if 0 < far.mean() <= 0.035:
            indices = indices[~far]
        layers.append(_subset(layer, indices))
    return replace(scene, layers=tuple(layers))


def combine(scene: Scene, indices: list[int] | None = None, limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    layers = scene.layers if indices is None else [scene.layers[index] for index in indices]
    total = sum(len(layer.xyz) for layer in layers)
    remaining = total if limit is None else min(total, limit)
    positions, colors = [], []
    for index, layer in enumerate(layers):
        count = len(layer.xyz)
        later_layers = len(layers) - index - 1
        if total > remaining:
            keep = min(count, remaining - later_layers, max(1, remaining * count // total))
            sample = np.linspace(0, count - 1, keep, dtype=int)
            xyz, rgb = layer.xyz[sample], layer.rgb[sample]
        else:
            xyz, rgb = layer.xyz, layer.rgb
        transformed = xyz @ layer.transform[:3, :3].T + layer.transform[:3, 3]
        positions.append(transformed * UNIT_FACTORS[scene.units])
        colors.append(rgb)
        total -= count
        remaining -= len(xyz)
    return np.concatenate(positions), np.concatenate(colors)


def write_scene_bundle(scene: Scene, directory: Path) -> Path:
    path = directory / "scene.zip"
    manifest = {
        "version": 1, "units": scene.units, "axes": scene.axes, "scale_source": scene.scale_source,
        "layers": [{"name": layer.name, "transform": layer.transform.tolist()} for layer in scene.layers],
    }
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for index, layer in enumerate(scene.layers, start=1):
            ply = directory / f"layer-{index}.ply"
            write_ply(ply, layer.xyz, layer.rgb)
            archive.write(ply, ply.name)
            ply.unlink()
        archive.writestr("scene.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return path
