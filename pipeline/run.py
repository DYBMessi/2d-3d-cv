from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Profile
from .depth import DepthEstimator, DepthMap
from .pointcloud import PointCloud, build_cloud, export_cloud, target_region
from .scene import Scene, photo_scene
from .segmentation import SAM2Masker, isolated_subject_mask
from .vlm import Target, locate, instance_selection_prompt, instance_seeds


@dataclass(frozen=True)
class Result:
    image: Image.Image
    scene_path: Path
    target_path: Path
    target: Target
    scene_points: int
    target_points: int
    timing: dict[str, float]
    target_mask: np.ndarray
    region_method: str
    depth_frame: DepthMap
    cloud: PointCloud


def read_image(path: str | Path) -> tuple[Image.Image, float | None]:
    try:
        with Image.open(path) as source:
            pixels = source.width * source.height
            if pixels > 64_000_000:
                raise ValueError("图片像素数超过 6400 万，请缩小后重试。")
            exif = source.getexif()
            focal = exif.get(41989) or exif.get_ifd(34665).get(41989)
            focal_35mm = float(focal) if isinstance(focal, (int, float)) and 1 <= focal <= 1200 else None
            if pixels > 24_000_000:
                # Shrink high-resolution phone photos before making a rotated RGB copy.
                source.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
            return ImageOps.exif_transpose(source).convert("RGB"), focal_35mm
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise ValueError("无法读取图片，请上传有效的 JPG 或 PNG。") from error


class Pipeline:
    def __init__(self, profile: Profile, device: str = "cuda", region_mode: str = "depth",
                 context_depth_ratio: float | None = None):
        self.profile = profile
        self.depth = DepthEstimator(profile, device)
        self.masker = SAM2Masker(device) if region_mode == "sam2" else None
        self.context_depth_ratio = context_depth_ratio

    def load(self) -> None:
        self.depth.load()
        if self.masker is not None:
            self.masker.load()

    def run(self, path: str | Path | None, instruction: str | None, directory: Path) -> Result:
        instruction = (instruction or "").strip()
        if not path:
            raise ValueError("请先上传一张照片。")
        if not instruction:
            raise ValueError("请输入要查找的物体和它的位置。")
        if len(instruction) > 500:
            raise ValueError("请将指令控制在 500 字以内。")

        start = perf_counter()
        image, focal_35mm = read_image(path)
        target = locate(image, instruction, self.profile)
        localized = perf_counter()
        depth = self.depth.predict(image, focal_35mm)
        estimated = perf_counter()
        result = self._extract(image, depth, target, directory, instruction=instruction)
        result.timing.update({
            "localization_s": localized - start,
            "depth_s": estimated - localized,
            "backend_s": perf_counter() - start,
        })
        return result

    def refine(self, result: Result, target: Target, points: tuple[tuple[float, float, int], ...],
               directory: Path) -> Result:
        if self.masker is None:
            raise ValueError("当前配置未启用掩码修正。")
        return self._extract(result.image, result.depth_frame, target, directory, points=points)

    def build_scene(self, path: str | Path | None, instructions: list[str], cached: Result | None = None) -> Scene:
        if not path:
            raise ValueError("请先上传照片，或在「点云分层预览」中导入点云文件。")
        if len(instructions) + bool(cached) > 3 or any(len(text) > 500 for text in instructions):
            raise ValueError("场景最多提取 3 个物体，每条指令最多 500 字。")
        if cached is None:
            image, focal = read_image(path)
            depth = self.depth.predict(image, focal)
            objects = []
        else:
            image, depth = cached.image, cached.depth_frame
            objects = [(cached.target.label, cached.target_mask)]
        for instruction in instructions:
            target = locate(image, instruction, self.profile)
            mask, _, _ = self._mask(image, depth, target)
            objects.append((target.label, mask))
        return photo_scene(depth, objects, estimated_metric=self.profile.depth_is_metric)

    def _mask(self, image: Image.Image, depth: DepthMap, target: Target,
              points: tuple[tuple[float, float, int], ...] = ()) -> tuple[np.ndarray, str, float]:
        if self.masker is None:
            return target_region(depth, target), "depth", 0.0
        started = perf_counter()
        mask = self.masker.mask(image, target, depth.depth.shape, points=points,
                                automatic=self.profile.automatic_mask) & depth.valid
        if not points and self.profile.automatic_mask:
            isolated = isolated_subject_mask(depth.rgb, target, mask)
            if isolated is not None and (isolated & depth.valid).any():
                return isolated & depth.valid, "studio-contour", perf_counter() - started
        elapsed = perf_counter() - started
        if mask.any():
            return mask, "sam2", elapsed
        return target_region(depth, target), "depth", elapsed

    def separate_instance_mask(self, image, depth, target, mask, positive_uv=(), negative_uv=()):
        """Use exclusive visible parts of nearby instances to resolve a merged SAM region."""
        from scipy.ndimage import distance_transform_edt
        from .spoon_asset import is_spoon, separate_bowl_rim, supports_spoon_mask, trace_spoon_handle

        if self.masker is None or target.box is None or not negative_uv:
            return None
        positive = tuple(positive_uv) or (target.point,)
        scale = np.array(mask.shape[::-1]) - 1
        extent = np.maximum((np.array(target.box[2:]) - target.box[:2]) * scale, 1.)
        length = np.linalg.norm(extent)
        spoon = len(positive) >= 2 and is_spoon(target.label)
        if spoon and mask.any():
            # A box for two overlapping bowls may enclose a strip of bare plate.
            # Move an off-object bowl seed onto the widest nearby part of the mask.
            head, tip = np.asarray(positive[:2]) * scale
            yy, xx = np.indices(mask.shape)
            radius = np.hypot(xx - head[0], yy - head[1])
            distance = distance_transform_edt(mask)
            influence = np.maximum(0., 1. - radius / max(3., .32 * length))
            y, x = np.unravel_index(np.argmax(distance * influence), mask.shape)
            px, py = np.rint(head).astype(int).clip(0, scale)
            if distance[py, px] < .4 * distance[y, x]:
                positive = (tuple(np.array([x, y]) / scale), *positive[1:])
        pxy = np.asarray(positive) * scale
        near = max(3., .045 * length)
        negatives = tuple(p for p in negative_uv if all(np.linalg.norm(p * scale - q) > near for q in pxy))
        if not negatives:
            return None
        if len(positive) == 2 and len(negatives) >= 2 and mask.any():
            # At a crossing the model can correctly locate four ends but pair
            # the heads with the wrong handles. The visible shaft gives its axis.
            head,tip = pxy
            shaft_length = np.linalg.norm(head-tip)
            yy,xx = np.nonzero(mask)
            xy = np.column_stack((xx,yy))
            dist = np.linalg.norm(xy-tip, axis=1)
            other_tip = np.asarray(negatives[0])*scale
            shaft = xy[(dist < .31*shaft_length) & (dist < .88*np.linalg.norm(xy-other_tip,axis=1))]
            heads = np.asarray([positive[0], *negatives[1:]])*scale
            vectors = heads-tip
            distances = np.linalg.norm(vectors,axis=1)
            if len(shaft)>18 and distances.min()>.45*shaft_length:
                eigen, axes = np.linalg.eigh(np.cov(shaft.T))
                cosine = np.abs((vectors/distances[:,None]) @ axes[:,-1])
                k = int(cosine.argmax())
                if eigen[1]>3*eigen[0] and cosine[k]>.96 and cosine[k]-cosine[0]>.07:
                    negatives = tuple(positive[0] if j==k else v for j,v in enumerate(negatives))
                    positive = (tuple(heads[k]/scale),positive[1])
                    pxy = np.asarray(positive)*scale

        def coverage(candidate, pixels):
            # Five samples avoid rejecting a narrow handle because a point lies on
            # the antialiased edge. The same rule is used on the opposing object.
            offsets = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]]) * max(1., .006 * length)
            xy = np.rint(pixels[:, None, :] + offsets).astype(int).clip(0, scale)
            return candidate[xy[:, :, 1], xy[:, :, 0]].mean(axis=1)

        nxy = np.asarray(negatives) * scale
        # Leave an already separated body untouched unless a neighboring anchor
        # falls on (or very near) its current mask.
        if not spoon and mask.any() and coverage(mask, pxy).min() >= .6:
            outside = distance_transform_edt(~mask)
            nx, ny = np.rint(nxy).astype(int).clip(0, scale).T
            if np.all(outside[ny, nx] > max(2., .05*length)):
                return None
        options = self.masker.instance_candidates(image, target.box, mask.shape, positive, negatives)
        # Retain the original proposal as a candidate: on a merged mask, a trace
        # along an exclusive handle can be clearer than a new decoder proposal.
        best, best_score = None, -np.inf
        for proposal, confidence in [*options, (mask, .72)]:
            candidate = proposal & depth.valid
            if spoon:
                candidate = trace_spoon_handle(candidate, *positive[:2], negatives)
            area = np.count_nonzero(candidate)
            if area < 12 or (mask.any() and np.count_nonzero(candidate & mask) < .18*min(mask.sum(), area)):
                continue
            own = coverage(candidate, pxy)
            other = coverage(candidate, nxy)
            if own.min() < .20 or other.min() > .40:
                continue
            shape = .55 if spoon and supports_spoon_mask(candidate, *positive[:2]) else 0.
            score = confidence + .35 * own.mean() - .65 * other.mean() + shape
            if score > best_score:
                best, best_score = candidate, score
        if spoon and best is not None and image is not None:
            rgb = np.asarray(image.resize(tuple(scale+1),Image.Resampling.BILINEAR))
            rim = separate_bowl_rim(rgb,best,*positive[:2],negatives)
            if rim is not None:
                best = rim
        return best

    def refine_spoon_mask(self, image, depth, target, mask, landmarks=None):
        """Retry a fragmented automatic selection with verified points on each end of the utensil."""
        from .spoon_asset import is_spoon, supports_spoon_mask

        if self.masker is None or target.box is None or not is_spoon(target.label) or supports_spoon_mask(mask):
            return None
        if landmarks is None:
            from .scene_plan import spoon_landmarks
            landmarks = spoon_landmarks(image, target.box, self.profile)
        if not landmarks:
            return None
        head, tip = landmarks
        focused = Target(target.label, head, target.box)
        candidate = self.masker.mask(image, focused, mask.shape, points=((*tip, 1),)) & depth.valid
        if not supports_spoon_mask(candidate, head, tip):
            return None
        # A point on a neighboring plate can yield a perfectly good outline for a different object.
        h, w = mask.shape
        span = np.linalg.norm((np.asarray(head) - tip) * [w, h])
        radius = max(2, int(.025 * span))
        for u, v in landmarks:
            x, y = round(u*(w-1)), round(v*(h-1))
            if not candidate[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1].any():
                return None
        return candidate

    def _extract(self, image: Image.Image, depth: DepthMap, target: Target, directory: Path, *,
                 points: tuple[tuple[float, float, int], ...] = (), instruction: str = "") -> Result:
        estimated = perf_counter()
        region, region_method, segmentation_s = self._mask(image, depth, target, points)
        if instruction and self.masker is not None:
            guides = None
            if instance_selection_prompt(instruction):
                guides = instance_seeds(image, target, instruction, self.profile)
                if guides is not None:
                    focused, positives, negatives = guides
                    separate = self.separate_instance_mask(image, depth, focused, region, positives, negatives)
                    if separate is not None:
                        target, region, region_method = focused, separate, "sam2-instance"
            refined = self.refine_spoon_mask(image, depth, target, region) if region_method != "sam2-instance" else None
            if refined is not None:
                region, region_method = refined, "sam2-spoon"
            from .scene_instances import selected_tool_outline, tool_kind
            from .spoon_asset import supports_spoon_mask
            if (instance_selection_prompt(instruction) and tool_kind(target.label)
                    and not (region_method == "sam2-instance" and supports_spoon_mask(region))):
                from .instance_detector import detect
                positives,negatives = guides[1:] if guides else ((target.point,),())
                proposal = selected_tool_outline(detect(image, masker=self.masker), target, region, positives, negatives)
                if proposal is not None and np.count_nonzero(proposal & depth.valid)>=12:
                    region,region_method = proposal & depth.valid,"detected-instance"
            segmentation_s = perf_counter() - estimated
        if not region.any():
            raise ValueError("目标区域没有有效深度，请尝试其他照片或目标。")
        cloud = build_cloud(depth, region, self.profile.max_points, self.context_depth_ratio)
        directory.mkdir(parents=True, exist_ok=True)
        scene_path, target_path = export_cloud(cloud, directory, self.profile.preview_mode)
        finished = perf_counter()
        return Result(image, scene_path, target_path, target, len(cloud.xyz), int(cloud.target.sum()), {
            "segmentation_s": segmentation_s,
            "pointcloud_s": finished - estimated - segmentation_s,
            "backend_s": finished - estimated,
        }, region, region_method, depth, cloud)
