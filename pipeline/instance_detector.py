"""Independent visible masks of spoons and forks from Torchvision's COCO Mask R-CNN."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps


WEIGHTS = Path(__file__).resolve().parents[1] / ".cache/instance-detector/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
WEIGHTS_URL = "https://download.pytorch.org/models/" + WEIGHTS.name
WEIGHTS_SHA256 = "73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e"
_LOCK = Lock()


@dataclass(frozen=True)
class Detection:
    category: str
    score: float
    box_uv: tuple[float, float, float, float]
    mask: np.ndarray
    independent: bool = True


@lru_cache(maxsize=1)
def _model(device):
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

    model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, box_nms_thresh=.70, box_score_thresh=.30)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval().to(device), device, MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1.meta["categories"]


def _view(image, crop, flip, device):
    from torchvision.transforms.functional import to_tensor

    model, device, names = _model(device)
    x, y, r, b = crop
    part = image.crop(crop)
    if flip:
        part = ImageOps.mirror(part)
    output = model([to_tensor(part).to(device)])[0]
    labels = output["labels"].tolist()
    scores = output["scores"].tolist()
    candidates = []
    for index, label in enumerate(labels):
        category = names[label]
        if category not in ("spoon", "fork"):
            continue
        mask = output["masks"][index, 0].cpu().numpy() > .45
        if flip:
            mask = mask[:, ::-1]
        if (x and mask[:, 0].sum() > 2 or y and mask[0].sum() > 2
                or r < image.width and mask[:, -1].sum() > 2 or b < image.height and mask[-1].sum() > 2):
            continue
        if mask.sum() < 28:
            continue
        full = np.zeros((image.height, image.width), bool)
        full[y:b, x:r] = mask
        candidates.append((category, scores[index], full))
    return candidates


def _box(mask):
    y, x = np.nonzero(mask)
    return np.array([x.min(), y.min(), x.max()+1, y.max()+1])


def _overlap(a, b):
    shared = np.count_nonzero(a & b)
    return shared / max(1, np.count_nonzero(a | b)), shared / max(1, min(np.count_nonzero(a), np.count_nonzero(b)))


def _combine(views):
    """Require corroboration in another view. Exclude duplicate or nested part detections."""
    proposals = [(label, score, mask, view) for view, items in enumerate(views) for label, score, mask in items]
    proposals.sort(key=lambda p: p[1], reverse=True)
    groups = []
    for label, score, mask, view in proposals:
        prior = [(_overlap(mask, group[0][2])[0], i) for i, group in enumerate(groups) if group[0][0] == label]
        similarity, index = max(prior, default=(0., -1))
        if similarity >= .46:
            if all(item[3] != view for item in groups[index]):
                groups[index].append((label, score, mask, view))
        else:
            groups.append([(label, score, mask, view)])

    confirmed = []
    for group in groups:
        if len(group) < 2 or group[0][1] < .65:
            continue
        weights = np.array([x[1]**2 for x in group])
        if sorted(weights)[-2] < .43**2:
            continue
        shape = np.average([x[2] for x in group], axis=0, weights=weights) >= .5
        if not shape.any():
            continue
        score = float(np.mean(sorted([x[1] for x in group], reverse=True)[:2]))
        h, w = shape.shape
        confirmed.append(Detection(group[0][0], score, tuple((_box(shape) / [w,h,w,h]).tolist()), shape))

    accepted = []
    for item in sorted(confirmed, key=lambda d:d.score, reverse=True):
        overlaps = [_overlap(item.mask, other.mask) for other in accepted]
        if not any(iou > .46 or contained > .73 for iou,contained in overlaps):
            accepted.append(item)
    return accepted


def _local_parts(image, masker, family):
    """Point-prompt SAM along the whole detected group so thin, dark exposed edges also get a seed."""
    import cv2
    import torch

    x, y, r, b = _box(family)
    pad = max(16, round(.16 * max(r-x,b-y)))
    x, y, r, b = max(0,x-pad), max(0,y-pad), min(image.width,r+pad), min(image.height,b+pad)
    region = family[y:b,x:r]
    dist = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    yy, xx = np.nonzero(dist >= 2)
    if len(xx) < 35:
        return []
    points = np.column_stack((xx,yy))
    inside = dist[yy,xx]
    seeds = [points[inside.argmax()]]
    nearest = np.full(len(points), np.inf)
    for _ in range(35):
        nearest = np.minimum(nearest, np.linalg.norm(points-seeds[-1], axis=1))
        seeds.append(points[np.argmax(nearest * np.minimum(1.,inside/5))])
    masker.load()
    device = torch.device(masker.device).type
    segments = []
    with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        try:
            masker.predictor.set_image(np.array(image.crop((x,y,r,b))))
            for batch in np.array_split(np.float32(seeds), 6):
                masks, scores, _ = masker.predictor.predict(point_coords=batch[:,None,:],
                    point_labels=np.ones((len(batch),1),int), multimask_output=True)
                for part, score in zip(masks.reshape(-1,b-y,r-x),scores.ravel()):
                    part = part.astype(bool)
                    area = np.count_nonzero(part)
                    if score < .75 or area < .06 * region.sum() or np.count_nonzero(part&region) < .65 * area:
                        continue
                    mask = np.zeros_like(family)
                    mask[y:b,x:r] = part
                    segments.append((mask,float(score)))
        finally:
            masker.predictor.reset_predictor()
    return segments


def _partition(anchor, detected, segmented):
    """Find two independently supported, similarly directed pieces in a nested group."""
    import cv2

    if not segmented:
        return None
    h,w = anchor.shape
    scale = min(1., 260/max(w,h))
    size = (round(w*scale),round(h*scale))

    def reduced(mask):
        return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)

    def unique(parts):
        kept = []
        for full, score in sorted(parts, key=lambda p:p[1], reverse=True):
            small = reduced(full)
            if small.any() and not any(_overlap(small,k[0])[0]>.88 for k in kept):
                kept.append((small,score,full))
        return kept

    detector, sampler = unique(detected), unique(segmented)
    anchors = reduced(anchor)
    proposals = detector + sampler
    best = None
    for front, fs, full_front in proposals:
        if fs < .58 or _overlap(front,anchors)[1] < .22:
            continue
        for covered, cs, full_covered in proposals:
            if cs < .55 or _overlap(covered,anchors)[1] < .12 or _overlap(front,covered)[0] > .72:
                continue
            rear = covered & ~front
            if rear.sum() < max(25,.23*covered.sum()) or min(rear.sum(),front.sum()) < .18*max(rear.sum(),front.sum()):
                continue
            left = np.column_stack(np.nonzero(front))
            right = np.column_stack(np.nonzero(rear))
            left_axis = np.linalg.eigh(np.cov(left.T))[1][:,-1]
            right_axis = np.linalg.eigh(np.cov(right.T))[1][:,-1]
            if abs(left_axis @ right_axis) < .87:
                continue
            along = np.linalg.eigh(np.cov(np.concatenate([left,right]).T))[1][:,-1]
            u, v = left @ along, right @ along
            length = max(u.max(),v.max())-min(u.min(),v.min())
            # A bowl and its own handle occupy successive sections of the same axis.
            if min(u.max(),v.max())-max(u.min(),v.min()) < .53 * length:
                continue
            strength, distinct = [], []
            for mask, other in ((front,rear),(rear,front)):
                support = [max((_overlap(mask,p)[0] * q**.7 for p,q,_ in source), default=0.)
                           for source in (detector,sampler)]
                witness = max((_overlap(mask,p)[0] * q for p,q,_ in proposals
                               if np.count_nonzero(p&other)<.32*p.sum()),default=0.)
                if support[0] < .18 or sum(support) < .58 or witness < .19:
                    break
                strength.append(sum(support))
                distinct.append(witness)
            if len(strength) != 2:
                continue
            union = front | rear
            cover = max(np.count_nonzero(p&union)**2 / (float(p.sum())*union.sum())*q for p,q,_ in proposals)
            score = .5*sum(strength) + .45*min(strength) + .8*min(distinct) + .35*cover
            if best is None or score > best[0]:
                best = (score, full_front, full_covered & ~full_front)
    return best[1:] if best and best[0]>1.94 else None


def _refine(image, confirmed, views, masker):
    if masker is None:
        return confirmed
    parts = [part for level in views for part in level]
    result = []
    for item in confirmed:
        x,y,r,b = item.box_uv
        peers = [p for p in confirmed if p is not item and p.category == item.category]
        if item.category != "spoon" or any(min(r,p.box_uv[2])>max(x,p.box_uv[0]) and
                min(b,p.box_uv[3])>max(y,p.box_uv[1]) for p in peers):
            result.append(item)
            continue
        nearby = [(m,s) for label,s,m in parts if label == item.category and _overlap(item.mask,m)[1]>.12]
        family = np.logical_or.reduce([m for m,s in nearby if s>.45]+[item.mask])
        # Skip stable single detections with virtually identical masks at all scales.
        if not any(s>.30 and _overlap(m,item.mask)[0] < .87 for m,s in nearby):
            result.append(item)
            continue
        masks = _partition(item.mask,nearby,_local_parts(image,masker,family))
        if masks is None:
            result.append(item)
            continue
        h,w = item.mask.shape
        for mask in masks:
            box = tuple((_box(mask) / [w,h,w,h]).tolist())
            result.append(Detection(item.category,item.score,box,mask,independent=False))
    return result


def _detect(image, device, masker):
    w, h = image.size
    full = (0,0,w,h)
    first = _view(image, full, False, device)
    mirrored = _view(image, full, True, device)
    views = [first, mirrored]
    # Inspect each high-confidence region at a second scale. Preserve natural photo borders.
    crops = []
    for _, score, mask in sorted(first+mirrored, key=lambda v:v[1], reverse=True):
        if score < .64:
            break
        x, y, r, b = _box(mask)
        span = max(r-x, b-y)
        pad = max(.30 * span, .08 * min(w,h))
        box = np.rint([max(0,x-pad), max(0,y-pad), min(w,r+pad), min(h,b+pad)]).astype(int)
        if ((box[2]-box[0])*(box[3]-box[1]) < .80*w*h
                and all(np.abs(box-prior).sum() > .35*span for prior in crops)):
            crops.append(box)
        if len(crops) == 3:
            break
    for crop in crops:
        views.append(_view(image, tuple(crop), False, device))
        views.append(_view(image, tuple(crop), True, device))
    return _refine(image,_combine(views),views,masker)

def detect(image: Image.Image, *, masker=None) -> list[Detection]:
    """Masks are aligned to the entire image with a maximum 1024-pixel long edge."""
    import torch

    if not WEIGHTS.is_file():
        return []
    w, h = image.size
    if max(w,h) > 1024:
        scale = 1024 / max(w,h)
        image = image.resize((max(1,round(w*scale)), max(1,round(h*scale))), Image.Resampling.LANCZOS)
    image = image.convert("RGB")
    with _LOCK, torch.inference_mode():
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            budget = torch.cuda.get_per_process_memory_fraction() * total - torch.cuda.memory_allocated()
            if min(free, budget) > 2 * 1024**3:
                try:
                    return _detect(image, "cuda",masker)
                except torch.cuda.OutOfMemoryError:
                    pass
                _model.cache_clear()
                torch.cuda.empty_cache()
        return _detect(image, "cpu",None)
