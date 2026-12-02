import numpy as np
from PIL import Image

from .vlm import Target


SAM2_MODEL = "facebook/sam2.1-hiera-tiny"
SAM2_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
REGION_MODES = ("depth", "sam2")


def isolated_subject_mask(rgb: np.ndarray, target: Target, mask: np.ndarray) -> np.ndarray | None:
    """Recover a single contrasting subject when SAM selects a fragment of a nearly full-frame box."""
    if target.box is None:
        return None
    left, top, right, bottom = target.box
    if min(right-left, bottom-top) < .80:
        return None
    import cv2

    height, width = mask.shape
    edge = max(2, round(.04*min(height, width)))
    corners = np.concatenate([rgb[:edge, :edge], rgb[:edge, -edge:],
                              rgb[-edge:, :edge], rgb[-edge:, -edge:]]).reshape(4, -1, 3)
    background = np.median(corners.reshape(-1, 3), axis=0).astype(np.float32)
    corner_error = np.abs(corners-background).max(axis=2)
    if np.quantile(corner_error, .9, axis=1).max() > 12:
        return None
    contrast = np.abs(rgb.astype(np.float32)-background).max(axis=2)
    foreground = contrast > 24
    x, y = np.rint(np.clip(target.point, 0, 1)*[width-1, height-1]).astype(int)
    if not foreground[y, x]:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
    selected = labels[y, x]
    count = stats[selected, cv2.CC_STAT_AREA]
    if not (.22*mask.size < count < .96*mask.size and count >= .97*foreground.sum()):
        return None
    candidate = labels == selected
    if np.median(contrast[candidate]) < 62:
        return None
    # A substantial mask already on the foreground may be one of two touching objects.
    overlap = np.count_nonzero(candidate & mask)
    if overlap >= .20*count and overlap >= .65*mask.sum():
        return None
    return candidate


class SAM2Masker:
    def __init__(self, device: str) -> None:
        self.device = device
        self.predictor = None

    def load(self) -> None:
        if self.predictor is not None:
            return
        from huggingface_hub import hf_hub_download
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        checkpoint = hf_hub_download(SAM2_MODEL, "sam2.1_hiera_tiny.pt", revision=SAM2_REVISION)
        model = build_sam2(
            "configs/sam2.1/sam2.1_hiera_t.yaml", checkpoint, device=self.device, apply_postprocessing=False,
        )
        self.predictor = SAM2ImagePredictor(model)

    def instance_candidates(self, image, box, shape, positive_uv, negative_uv):
        """Decode alternative instance masks with hints on both sides of an occlusion."""
        import torch

        self.load()
        pixels = np.asarray(image.size) - 1
        points = np.asarray([*positive_uv, *negative_uv], np.float32) * pixels
        labels = np.r_[np.ones(len(positive_uv), int), np.zeros(len(negative_uv), int)]
        bounds = np.asarray(box) * np.tile(pixels, 2)
        device = torch.device(self.device).type
        lower = np.minimum(bounds[:2], points.min(axis=0))
        upper = np.maximum(bounds[2:], points.max(axis=0))
        pad = .28 * (upper - lower)
        crop = np.rint(np.r_[np.maximum(0,lower-pad),np.minimum(pixels+1,upper+pad+1)]).astype(int)
        regions = [(0,0,*image.size)]
        if np.prod(crop[2:]-crop[:2]) < .65 * image.width*image.height and min(crop[2:]-crop[:2])>=24:
            regions.append(crop)
        with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            try:
                candidates = []
                for x,y,r,b in regions:
                    self.predictor.set_image(np.array(image.crop((x,y,r,b))))
                    # The crop preserves thin edges that disappear in the downscaled
                    # whole frame. Reuse its embedding for both decoder variants.
                    for prompt_box in (bounds-[x,y,x,y], None):
                        masks, scores, _ = self.predictor.predict(point_coords=points-[x,y], point_labels=labels,
                                                                  box=prompt_box, multimask_output=True)
                        for mask, score in zip(masks, scores):
                            full = Image.new("L",image.size)
                            full.paste(Image.fromarray(mask.astype(np.uint8)),(x,y))
                            region = full.resize(shape[::-1], Image.Resampling.NEAREST)
                            candidates.append((np.asarray(region, bool), float(score)))
            finally:
                self.predictor.reset_predictor()
        return candidates

    def _local_candidate(self, image: Image.Image, box: tuple[float, ...],
                         coordinates: np.ndarray, mask: np.ndarray) -> np.ndarray:
        width, height = image.size
        bounds = np.asarray(box)
        extent = bounds[2:] - bounds[:2]
        lower, upper = bounds[:2] - 0.35 * extent, bounds[2:] + 0.35 * extent
        lower = np.minimum(lower, coordinates[:, :2].min(axis=0) - 0.015)
        upper = np.maximum(upper, coordinates[:, :2].max(axis=0) + 0.015)
        x0, y0, x1, y1 = np.rint(np.clip(np.r_[lower, upper], 0, 1) * [width, height, width, height]).astype(int)
        if min(x1 - x0, y1 - y0) < 16 or (x1 - x0) * (y1 - y0) >= 0.7 * width * height:
            return mask
        hints = coordinates[:, :2] * [width - 1, height - 1] - [x0, y0]
        self.predictor.set_image(np.asarray(image.crop((x0, y0, x1, y1))))
        masks, scores, _ = self.predictor.predict(point_coords=hints, point_labels=coordinates[:, 2].astype(int),
                                                  multimask_output=True)
        candidate = masks[int(np.argmax(scores))].astype(bool)
        original = mask[y0:y1, x0:x1]
        if (np.count_nonzero(original & candidate) >= 0.4 * min(original.sum(), candidate.sum())
                and candidate.sum() <= 2.25 * mask.sum() and original.any()):
            mask = mask.copy()
            mask[y0:y1, x0:x1] |= candidate
        return mask

    def mask(
        self, image: Image.Image, target: Target, shape: tuple[int, int],
        *, points: tuple[tuple[float, float, int], ...] = (), automatic: bool = False,
    ) -> np.ndarray:
        import torch

        self.load()
        width, height = image.size
        prompt = {"multimask_output": target.box is None}
        if target.box:
            prompt["box"] = np.asarray(target.box, dtype=np.float32) * [width - 1, height - 1, width - 1, height - 1]
        if points or target.box is None:
            hints = ((*target.point, 1), *points)
            coordinates = np.asarray(hints, dtype=np.float32)
            prompt["point_coords"] = coordinates[:, :2] * [width - 1, height - 1]
            prompt["point_labels"] = coordinates[:, 2].astype(np.int32)

        device = torch.device(self.device).type
        with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            try:
                self.predictor.set_image(np.array(image))
                masks, scores, _ = self.predictor.predict(**prompt)
                mask = masks[int(np.argmax(scores))].astype(bool)
                if automatic and target.box and not points and scores.max() < 0.8:
                    extra = {
                        "point_coords": np.asarray([target.point], dtype=np.float32) * [width - 1, height - 1],
                        "point_labels": np.array([1]),
                    }
                    candidates, quality, _ = self.predictor.predict(**prompt, **extra)
                    selected = int(np.argmax(quality))
                    candidate = candidates[selected].astype(bool)
                    # Favor a better-scoring, overlapping region that retains the existing object.
                    overlap = np.count_nonzero(mask & candidate)
                    if quality[selected] > scores.max() + 0.04 and (
                        overlap >= 0.60 * mask.sum() and mask.sum() <= candidate.sum() <= 2.5 * mask.sum()
                    ):
                        mask = candidate
                if target.box and points and all(label == 1 for _, _, label in points):
                    mask = self._local_candidate(image, target.box, coordinates, mask)
            finally:
                self.predictor.reset_predictor()

        region = Image.fromarray(mask.astype(np.uint8))
        return np.asarray(region.resize(shape[::-1], Image.Resampling.NEAREST), dtype=bool)
