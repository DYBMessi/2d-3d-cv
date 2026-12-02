"""Associate photographed cutlery masks with distinct objects in a scene plan."""

import re

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .scene_plan import SceneObject
from .spoon_asset import is_spoon


def tool_kind(label):
    text = label.casefold().replace("_", " ")
    if re.search(r"holder|rest\b|rack|勺架|刀叉架", text):
        return None
    if is_spoon(text) or re.search(
        r"\b(?:spoons?|ladles?|teaspoons?|tablespoons?)\b|勺[子儿]?$|汤匙$", text
    ):
        return "spoon"
    if re.search(r"\bforks?\b|叉子?$", text):
        return "fork"
    return None


def _overlap(box, other):
    a, b = np.asarray(box), np.asarray(other)
    intersection = np.maximum(
        0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    ).prod()
    return intersection / max(
        1e-9, (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
    )


def _covers(mask, uv):
    if uv is None:
        return False
    h, w = mask.shape
    x, y = np.rint(np.asarray(uv) * [w - 1, h - 1]).astype(int)
    return mask[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2].any()


def _paired_heads(first, second):
    if not all((first.point_uv, first.handle_uv, second.point_uv, second.handle_uv)):
        return False
    heads = np.array([first.point_uv, second.point_uv])
    tips = np.array([first.handle_uv, second.handle_uv])
    length = np.linalg.norm(heads - tips, axis=1).min()
    return (
        np.linalg.norm(heads[0] - heads[1]) < 0.22 * length
        and np.linalg.norm(tips[0] - tips[1]) > 0.18 * length
    )


def _landmarks(mask):
    h, w = mask.shape
    radius = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(radius), mask.shape)
    yy, xx = np.nonzero(mask)
    far = (xx - x) ** 2 + (yy - y) ** 2
    distal = far >= np.quantile(far, 0.965)
    tip = np.argmax(np.where(distal, radius[yy, xx], -1.0))
    return ((x + 0.5) / w, (y + 0.5) / h), ((xx[tip] + 0.5) / w, (yy[tip] + 0.5) / h)


def selected_tool_outline(detections, target, region, positives, negatives):
    """Confirm a text-selected instance against independent masks of the same class."""
    category = tool_kind(target.label)
    options = [
        d for d in detections if d.category == category and (d.independent or negatives)
    ]
    if len(options) < 2 or not target.box:
        return None
    scored = []
    for d in options:
        overlap = _overlap(target.box, d.box_uv)
        if overlap < 0.10:
            continue
        mask = cv2.resize(
            d.mask.astype(np.uint8), region.shape[::-1], interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        shared = np.count_nonzero(mask & region)
        iou = shared / max(1, np.count_nonzero(mask | region))
        support = np.mean([_covers(mask, p) for p in positives])
        conflict = np.mean([_covers(mask, p) for p in negatives]) if negatives else 0.0
        score = (
            0.28 * overlap
            + 0.27 * iou
            + 0.35 * support
            - 0.30 * conflict
            + 0.10 * d.score
        )
        scored.append((score, iou, support, conflict, mask))
    scored.sort(key=lambda v: v[0], reverse=True)
    if not scored:
        return None
    score, iou, support, conflict, mask = scored[0]
    if (
        support < 0.5
        or conflict > 0.5
        or score < 0.48
        or iou > 0.82
        or (len(scored) > 1 and score - scored[1][0] < 0.10)
    ):
        return None
    return mask


def associate_tools(plan, detections, *, allow_add):
    """Preserve planned IDs and support relations. Assign each new visible mask at most once."""
    objects = list(plan.objects)
    known_ids = {o.id for o in [*objects, *plan.surfaces, *plan.openings]}
    matches = {}
    for category in ("spoon", "fork"):
        candidates = [d for d in detections if d.category == category and d.mask.any()]
        if len(candidates) < 2:
            continue

        def compatible(item):
            return tool_kind(item.label) == category or (
                category == "spoon"
                and re.search(r"measuring[ _]cup|量杯", item.label, re.I)
            )

        planned = [
            i for i, item in enumerate(objects) if item.bbox_uv and compatible(item)
        ]
        if len(planned) == 1 and objects[planned[0]].handle_uv:
            # A polished fork can get a second, high-confidence "spoon" box
            # containing the nearby spoon bowl and the fork handle. Two models
            # agree on the other tool here; keep the verified single-spoon grip.
            own_box = objects[planned[0]].bbox_uv
            other_kind = "fork" if category == "spoon" else "spoon"
            cross_boxes = [
                obj.bbox_uv
                for obj in objects
                if obj.bbox_uv
                and tool_kind(obj.label) == other_kind
                and any(
                    d.category == other_kind
                    and d.independent
                    and _overlap(obj.bbox_uv, d.box_uv) > 0.25
                    for d in detections
                )
            ]
            candidates = [
                d
                for d in candidates
                if not (
                    _overlap(d.box_uv, own_box) > 0.20
                    and any(_overlap(d.box_uv, b) > 0.20 for b in cross_boxes)
                )
            ]
        # A single spoon can produce two SAM parts. Keep such proposals only in
        # a region where the independent semantic inventory saw two utensils.
        candidates = [
            d
            for d in candidates
            if d.independent
            or sum(_overlap(objects[i].bbox_uv, d.box_uv) > 0.07 for i in planned) >= 2
        ]
        if len(candidates) < 2:
            continue
        scores = np.array(
            [
                [_overlap(objects[i].bbox_uv, d.box_uv) for d in candidates]
                for i in planned
            ]
        )
        occupied = {}
        if planned:
            # A reference to the handle separates two near-identical bounding boxes.
            bonus = np.array(
                [
                    [
                        0.28 * _covers(d.mask, objects[i].handle_uv)
                        + 0.12 * _covers(d.mask, objects[i].point_uv)
                        for d in candidates
                    ]
                    for i in planned
                ]
            )
            rows, cols = linear_sum_assignment(scores + bonus, maximize=True)
            occupied = {
                int(j): planned[int(i)]
                for i, j in zip(rows, cols)
                if scores[i, j] >= 0.13
            }
        for j, detection in enumerate(candidates):
            i = occupied.get(j)
            if i is not None:
                item = objects[i]
                if any(_paired_heads(item, objects[k]) for k in planned if k != i):
                    continue
                label = (
                    "measuring spoon" if tool_kind(item.label) is None else item.label
                )
            else:
                if not allow_add or not detection.independent or len(objects) >= 20:
                    continue
                # A cropped duplicate can account for a small part of an existing
                # utensil, especially when two polished bowls touch.
                if any(
                    _overlap(detection.box_uv, objects[k].bbox_uv) > 0.36
                    and _paired_heads(objects[k], objects[l])
                    for k in planned
                    for l in planned
                    if l != k
                ):
                    continue
                support = None
                if planned:
                    closest = max(
                        planned,
                        key=lambda k: _overlap(objects[k].bbox_uv, detection.box_uv),
                    )
                    if _overlap(objects[closest].bbox_uv, detection.box_uv) > 0.05:
                        support = objects[closest].support_id
                suffix = j + 1
                while f"{category}-{suffix}" in known_ids:
                    suffix += 1
                item = SceneObject(
                    id=f"{category}-{suffix}",
                    label=category,
                    source="observed",
                    support_id=support,
                )
                known_ids.add(item.id)
                label = category
            # Match in photo space. Bound retained masks for high-resolution uploads.
            mask = detection.mask
            if max(mask.shape) > 900:
                scale = 900 / max(mask.shape)
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            if mask.sum() < 12:
                continue
            head, tip = _landmarks(mask)
            if (
                item.point_uv
                and item.handle_uv
                and _covers(mask, item.point_uv)
                and _covers(mask, item.handle_uv)
            ):
                head, tip = item.point_uv, item.handle_uv
            b = detection.box_uv
            box = (
                min(b[0], head[0], tip[0]),
                min(b[1], head[1], tip[1]),
                max(b[2], head[0], tip[0]),
                max(b[3], head[1], tip[1]),
            )
            updated = item.model_copy(
                update=dict(label=label, bbox_uv=box, point_uv=head, handle_uv=tip)
            )
            if i is None:
                objects.append(updated)
            else:
                objects[i] = updated
            matches[item.id] = mask
    if not matches:
        return plan, {}
    description = plan.description
    if len(objects) > len(plan.objects):
        description += (
            " 局部轮廓复核补入"
            + "、".join(o.label for o in objects[len(plan.objects) :])
            + "。"
        )
    revised = plan.model_copy(
        update={"objects": objects, "description": description[:800]}
    )
    return revised, matches
