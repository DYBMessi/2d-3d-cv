"""Plan a scene with a local VLM or DeepSeek, or validate a saved plan."""
import base64
from io import BytesIO
from math import dist
import json
import os
from pathlib import Path
import re
from typing import Annotated, Literal

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field, ValidationError, model_validator
import requests

from .config import Profile
from .vlm import LocalizationError, _coordinates, query_image


SceneType = Literal["indoor", "outdoor", "tabletop", "object", "uncertain"]
Source = Literal["observed", "user", "inferred"]
Coordinate = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Point = tuple[Coordinate, Coordinate]
Box = tuple[Coordinate, Coordinate, Coordinate, Coordinate]
Side = Literal["left", "right", "far", "near"]
SCENE_TYPES = {"indoor": "室内", "outdoor": "户外", "tabletop": "桌面近景", "object": "单一主体", "uncertain": "信息不足"}
MAX_PLAN_BYTES = 128 * 1024
MODEL = "deepseek-flash"
PROMPT = """根据一张照片规划可从原视角侧移或环绕查看的 3D 场景。先判断画面类型，再描述适用的结构：
indoor 看墙地、开口、朝向和通道。outdoor 看地面、地形和建筑，天空作为远景。
tabletop 看支撑面、物体摆放和遮挡。object 看单一主体轮廓及侧后形状。缺少空间线索时使用 uncertain。
用户给出指定类型时按该类型规划，在 assumptions 说明与画面冲突之处。
保留照片中主体的数量、轮廓、位置与颜色。补全用最简单且符合画面的形体。区分 observed、user 和 inferred。
有冲突或需要补全的结构写入 assumptions。不确定的真实尺寸、朝向和位置使用 null。缺少的类别填空数组。
用约 120–200 字中文描述视角、空间结构、主体和侧后补全。uncertain 用一句话解释原因。
图像坐标归一化至 [0,1]，原点左上，bbox_uv 顺序是左、上、右、下。
relative_side 以照片视角为参考，far 是相机前方的远墙，near 在靠近或背向相机处。
support_id 是支撑该物体的表面或物体，against_id 是贴靠的表面，in_front_of 是该物体遮挡的元素 ID 清单。
facing 可以是另一个元素 ID，也可用 left、right、camera、away。所有关系只能引用本次返回中已定义的 ID。
仅输出 JSON 对象。示例格式：
{"scene_type":"tabletop","description":"场景描述","surfaces":[{"id":"table","kind":"tabletop","source":"observed"}],"openings":[],"objects":[],"background":[],"assumptions":[]}
JSON Schema 如下。"""
_LOCAL_CONTEXT = """Classify this photo: indoor (room), outdoor, tabletop (objects on a close-up surface),
object (a single close-up subject), or uncertain (no reliable spatial clues).
Output only a compact JSON object like {"type":"indoor","base":true,"items":[["sofa",10,230,470,820]]}.
"base" is true only when the room floor, outdoor ground or table surface is clearly visible."""
_LOCAL_FORMAT = """Use short English noun labels, such as table, sofa, chair, cabinet, TV, bed, mug, bottle, or plant.
Use tight boxes [label,left,top,right,bottom], normalized independently to 0–1000 from top left.
Exclude walls, openings, ground, sky, rugs, and the supporting surface in tabletop. Do not invent hidden items.
Use the specified type unless it is auto. Consider user notes when identifying visible items."""
_FIRST_INVENTORY = "List up to four distinct, prominent visible objects from largest to smallest (only one for object)."
LOCAL_PROMPT = "\n".join((_LOCAL_CONTEXT, _FIRST_INVENTORY, _LOCAL_FORMAT))
_RECHECK = ("List at most six separate, clearly recognizable objects (only one for object). For tabletop, "
            "include utensils with visible heads even if small, beside or overlapping a larger dish. "
            "Each distinct instance has its own box, including separate dishes, cups or cutlery. "
            "Do not list food as part of a dish as a second object unless it is clearly a main subject. "
            "For other scenes list prominent visible objects from largest to smallest.")


class Surface(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    kind: str = Field(min_length=1, max_length=40)
    source: Source
    relative_side: Side | None = None
    anchors_uv: list[Point] | None = Field(default=None, max_length=24)
    connects_to: list[str] = Field(default_factory=list, max_length=12)
    color: str | None = None


class Opening(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    kind: Literal["door", "window", "门", "窗", "门洞", "窗户"]
    source: Source
    wall_id: str
    position_on_wall: Literal["left", "center", "right"] | None = None
    bbox_uv: Box | None = None


class SceneObject(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    label: str = Field(min_length=1, max_length=80)
    source: Source
    bbox_uv: Box | None = None
    point_uv: Point | None = None
    handle_uv: Point | None = None
    support_id: str | None = None
    against_id: str | None = None
    facing: str | None = None
    in_front_of: list[str] = Field(default_factory=list, max_length=20)
    material: str | None = None
    color: str | None = None
    visible_color: str | None = Field(default=None, max_length=80)
    visible_shape: str | None = Field(default=None, max_length=80)


class Background(BaseModel):
    label: str = Field(max_length=100)
    source: Source


class Assumption(BaseModel):
    target_id: str | None
    reason: str = Field(min_length=1, max_length=350)


class ScenePlan(BaseModel):
    scene_type: SceneType
    description: str = Field(min_length=1, max_length=800)
    surfaces: list[Surface] = Field(max_length=20)
    openings: list[Opening] = Field(max_length=12)
    objects: list[SceneObject] = Field(max_length=20)
    background: list[Background] = Field(max_length=12)
    assumptions: list[Assumption] = Field(max_length=40)

    @model_validator(mode="after")
    def check_geometry_references(self):
        definitions = self.surfaces + self.openings + self.objects
        ids = {entry.id for entry in definitions}
        surfaces = {surface.id for surface in self.surfaces}
        walls = {surface.id for surface in self.surfaces if surface.kind.lower() in ("wall", "墙", "墙面")}
        supports = {item.id: item.support_id for item in self.objects}
        if len(ids) != len(definitions):
            raise ValueError("元素 ID 必须唯一。")
        for surface in self.surfaces:
            if surface.id in surface.connects_to or not set(surface.connects_to) <= surfaces:
                raise ValueError("表面连接必须引用另一处已有表面。")
        for opening in self.openings:
            if opening.wall_id not in walls:
                raise ValueError("门窗必须关联已有墙面。")
        for item in self.openings + self.objects:
            box = item.bbox_uv
            if box is not None and (box[0] >= box[2] or box[1] >= box[3]):
                raise ValueError("边框坐标必须按左、上、右、下排列。")
        for item in self.objects:
            if item.bbox_uv:
                l, t, r, b = item.bbox_uv
                if any(p and not (l <= p[0] <= r and t <= p[1] <= b) for p in (item.point_uv, item.handle_uv)):
                    raise ValueError("实例内点必须在该物体边框内。")
            refs = set(item.in_front_of)
            refs.update(ref for ref in (item.support_id, item.against_id) if ref is not None)
            if item.facing not in (None, "left", "right", "camera", "away"):
                refs.add(item.facing)
            if item.id in refs or not refs <= ids:
                raise ValueError("物体关系必须引用另一处已有元素。")
            if item.against_id and item.against_id not in surfaces:
                raise ValueError("贴靠对象必须是表面。")
            if item.support_id and item.support_id not in surfaces and item.support_id not in supports:
                raise ValueError("支撑关系必须指向表面或物体。")
            visited = {item.id}
            parent = item.support_id
            while parent in supports:
                if parent in visited:
                    raise ValueError("支撑关系不能形成环。")
                visited.add(parent)
                parent = supports[parent]
        if any(item.target_id is not None and item.target_id not in ids for item in self.assumptions):
            raise ValueError("补全依据应关联有效元素，整图说明可填 null。")
        return self


class PlanningError(RuntimeError):
    """User-facing error from scene planning."""


def parse_scene_plan(value: str) -> ScenePlan:
    if len(value.encode()) > MAX_PLAN_BYTES:
        raise PlanningError("场景 JSON 超过 128 KiB。")
    try:
        return ScenePlan.model_validate_json(value)
    except ValidationError as error:
        first = error.errors(include_input=False, include_url=False, include_context=False)[0]
        field = ".".join(str(part) for part in first["loc"]) or "场景关系"
        raise PlanningError(f"场景 JSON 校验失败（{field}）。{first['msg']}") from None


def read_scene_plan(path: Path) -> ScenePlan:
    with path.open("rb") as file:
        data = file.read(MAX_PLAN_BYTES + 1)
    if len(data) > MAX_PLAN_BYTES:
        raise PlanningError("场景 JSON 超过 128 KiB。")
    try:
        return parse_scene_plan(data.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise PlanningError("请使用 UTF-8 编码的场景 JSON。") from None


def _check_request(supplement: str, scene_type: str) -> None:
    if scene_type not in ("auto", *SCENE_TYPES):
        raise PlanningError("请选择有效的场景类型。")
    if len(supplement) > 1000:
        raise PlanningError("场景补充说明最多 1000 字。")


_SPOON = re.compile(r"\b(?:spoons?|teaspoons?|tablespoons?|cutlery|utensil)\b|勺|汤匙", re.I)
_SPOON_PARTS = """Inspect this one utensil. Identify it as spoon, fork, knife or unknown. For a spoon, locate
its bowl and the last visible portion of the handle (the last quarter of visible length, away from the bowl).
Draw two tight boxes [left,top,right,bottom] around those parts. If either part is hidden set its box to null.
Coordinates in this crop are normalized independently to 0–1000, origin top left. Return only JSON
{"kind":"spoon|fork|knife|unknown","bowl_box":[x1,y1,x2,y2],"handle_end_box":[x1,y1,x2,y2]}."""


def _crop_bounds(image: Image.Image, box: Box) -> tuple[int, int, int, int]:
    return tuple(round(v*n) for v, n in zip(box, image.size*2))


def _read_box(values) -> Box | None:
    box = _coordinates(values, 4)
    if box and box[0] < box[2] and box[1] < box[3]:
        return box
    return None


def spoon_landmarks(image: Image.Image, box: Box, profile: Profile) -> tuple[Point, Point] | None:
    """Inspect a utensil crop and return the bowl and visible handle interiors in full-photo UV."""
    x0, y0, x1, y1 = _crop_bounds(image, box)
    if min(x1-x0, y1-y0) < 16:
        return
    try:
        raw = query_image(image.crop((x0, y0, x1, y1)), _SPOON_PARTS, profile, timeout=12)
    except LocalizationError:
        return
    if not isinstance(raw, dict) or raw.get("kind") != "spoon":
        return
    head, end = (_read_box(raw.get(key)) for key in ("bowl_box", "handle_end_box"))
    if head is None or end is None:
        return
    hx, hy = (head[0]+head[2])/2, (head[1]+head[3])/2
    ex, ey = (end[0]+end[2])/2, (end[1]+end[3])/2
    if max(abs(hx-ex), abs(hy-ey)) < .25:
        return
    return (((x0+hx*(x1-x0))/image.width, (y0+hy*(y1-y0))/image.height),
            ((x0+ex*(x1-x0))/image.width, (y0+ey*(y1-y0))/image.height))


def _inspect_spoon(image: Image.Image, item: SceneObject, profile: Profile) -> None:
    if not _SPOON.search(item.label):
        return
    landmarks = spoon_landmarks(image, item.bbox_uv, profile)
    if landmarks is None:
        return
    item.point_uv, item.handle_uv = landmarks
    if item.label.casefold() in {"cutlery", "utensil"}:
        item.label = "spoon"


def instance_category(label: str) -> str:
    words = label.casefold().split()
    word = words[-1] if words else ""
    for ending, category in (("汤匙", "spoon"), ("勺子", "spoon"), ("马克杯", "cup"), ("杯子", "cup"),
                             ("瓶子", "bottle"), ("苹果", "apple"), ("叉子", "fork"), ("餐叉", "fork")):
        if word.endswith(ending):
            return category
    if word in {"spoons", "knives", "forks", "plates", "cups", "bottles", "apples", "pears", "glasses"}:
        word = {"knives": "knife", "glasses": "glass"}.get(word, word[:-1])
    return {"mug": "cup", "teacup": "cup", "coffee-cup": "cup", "teaspoon": "spoon", "tablespoon": "spoon",
            "dish": "plate", "saucer": "plate", "tumbler": "glass", "goblet": "glass",
            "wineglass": "glass", "水杯": "cup", "杯子": "cup", "勺子": "spoon", "汤匙": "spoon",
            "餐叉": "fork", "叉子": "fork", "盘子": "plate"}.get(word, word)


def _coverage(a: Box, b: Box) -> float:
    area = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    return area / min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))


def _within_crop(box: Box, parent: Box) -> Box:
    return tuple(parent[i%2]+v*(parent[2+i%2]-parent[i%2]) for i, v in enumerate(box))


def _instance_rows(raw: list, limit: int) -> list[tuple[str, Box]]:
    result = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 5 or not isinstance(row[0], str) or not row[0].strip():
            continue
        label, box = row[0].strip()[:80], _read_box(row[1:])
        if box is not None and not any(instance_category(name) == instance_category(label) and
                                      max(abs(a-b) for a, b in zip(previous, box)) <= .025 and
                                      _coverage(previous, box) >= .90 for name, previous in result):
            result.append((label, box))
            if len(result) == limit:
                break
    return result


_CUTLERY = {"spoon", "fork", "knife"}
_UTENSIL_SWEEP = """Inventory this tabletop, especially at the frame edges and around or under larger dishes.
Locate the separate visible eating or serving utensils. Include wood, plastic and metal, forks, spoons, knives
or chopsticks. Only report an identifiable utensil, never a cup handle, pattern, food or shadows. Give one
bounding box per distinct tool. When two tools overlap, their two separate handle tips identify the two boxes.
Return only JSON {"utensils":[["spoon|fork|knife|chopsticks",left,top,right,bottom]]}, tight coordinates in
0–1000, empty list if none."""


def utensil_instances(image: Image.Image, box: Box, profile: Profile, label: str = "spoon") -> list[SceneObject]:
    """Trace separately visible handle ends to the heads in one crop, in full-image coordinates."""
    name = instance_category(label)
    if name not in _CUTLERY:
        return []
    bounds = _crop_bounds(image, box)
    crop = image.crop(bounds)
    if min(crop.size) < 14:
        return []
    scale = 640/max(crop.size)
    crop = crop.resize(tuple(max(1, round(n*scale)) for n in crop.size), Image.Resampling.LANCZOS)
    part = {"spoon": "bowl", "fork": "tines", "knife": "blade"}[name]
    prompt = (f"Look closely at each utensil in this crop. List all distinct handle tips of {name}s as tight "
              "small boxes relative to the whole crop, coordinates from 0 to 1000, left to right. For each trace "
              f'the handle to its own {name} {part}. Return JSON {{"items":[{{"handle_tip_box":[x1,y1,x2,y2],'
              f'"{part}_box":[x1,y1,x2,y2]}}]}}. A single {name} has exactly one handle tip. Give one row per '
              f"real {name}, no extra rows. If the {part} is partly occluded, mark its visible part.")
    try:
        raw = query_image(crop, prompt, profile, timeout=13)
    except LocalizationError:
        return []
    rows = raw.get("items") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        return []
    valid = []
    for row in rows[:6]:
        if not isinstance(row, dict):
            continue
        tip, head = _read_box(row.get("handle_tip_box")), _read_box(row.get(f"{part}_box"))
        if not head or not tip:
            continue
        hx, hy = (head[0]+head[2])/2, (head[1]+head[3])/2
        tx, ty = (tip[0]+tip[2])/2, (tip[1]+tip[3])/2
        length = ((hx-tx)**2+(hy-ty)**2)**.5
        if length < .30 or _coverage(tip, head) > .20:
            continue
        # Duplicate tips are common when the VLM repeats a detection. Overlapping heads are valid.
        if any((_coverage(tip, seen_tip) > .45 or (tx-x)**2+(ty-y)**2 < (.13*length)**2)
               and _coverage(head, seen_head) > .45 for seen_tip, seen_head, x, y, _ in valid):
            continue
        shape = (min(head[0],tip[0]),min(head[1],tip[1]),max(head[2],tip[2]),max(head[3],tip[3]))
        ends = _within_crop((hx, hy, tx, ty), box)
        obj = SceneObject(id=f"candidate-{len(valid)+1}", label=label, source="observed",
                          bbox_uv=_within_crop(shape, box), point_uv=ends[:2], handle_uv=ends[2:])
        valid.append((tip, head, tx, ty, obj))
    return [entry[-1] for entry in valid]


_NESTED_SPOONS = """Independently list all visible spoons from top to bottom (left to right when at the same height). Mark a precise tiny dot on the visible scoop material of each spoon and on the farthest visible segment of that SAME spoon's handle. For a partly hidden scoop use its exposed rim, not the top spoon. For a handle cut off by the photo use its visible tip inside the picture. Give ONLY JSON {"items":[{"whole_box":[left,top,right,bottom],"scoop_x":0,"scoop_y":0,"handle_x":0,"handle_y":0}]} with all coordinates as integers 0–1000 in this image. A single tool has one row. Never count a shadow, printed shape or soup bowl as a spoon."""

_SPOON_PATCHES = """Mark a tiny square patch ON solid material, on each separately visible spoon. Sample in 3 places per tool: one patch on the exposed scoop/rim, a second at its narrow neck, a third patch at the farthest still-visible part of its handle. If an upper scoop covers the lower scoop, sample the lower scoop on the exposed band. Do not place a patch on the background or another spoon. Use tight small local boxes for the three patches (not the extent of the whole tool). Output only JSON {"items":[{"scoop_patch":[left,top,right,bottom],"neck_patch":[left,top,right,bottom],"handle_patch":[left,top,right,bottom],"tool_box":[left,top,right,bottom]}]}. Coordinates in 0-1000 on this crop. One row per actual spoon (wooden spoons and serving spoons count), no guesses."""


def _nested_spoons(image: Image.Image, objects: list[SceneObject], profile: Profile) -> None:
    """Inspect a supported local region for nested spoons whose ends are covered or cut by the frame."""
    spoons = [o for o in objects if instance_category(o.label) == "spoon" and o.bbox_uv]
    if len(spoons) > 1:
        return
    if spoons:
        seed, margin = spoons[0], .18
    else:
        people = [o for o in objects if instance_category(o.label) in {"person", "woman", "man", "hand"} and o.bbox_uv]
        bowls = [o for o in objects if instance_category(o.label) == "bowl" and o.bbox_uv
                 and any(_coverage(o.bbox_uv, person.bbox_uv) > .025 for person in people)]
        if not bowls:
            return
        seed, margin = max(bowls, key=lambda o: (o.bbox_uv[2]-o.bbox_uv[0])*(o.bbox_uv[3]-o.bbox_uv[1])), .45
    x, y, r, b = seed.bbox_uv
    w, h = r-x, b-y
    region = (max(0.,x-margin*w), max(0.,y-margin*h), min(1.,r+margin*w), min(1.,b+margin*h))
    crop = image.crop(_crop_bounds(image, region))
    if min(crop.size) < 14 or max(high-low for low, high in crop.convert("RGB").getextrema()) < 12:
        return
    zoom = crop.resize(tuple(max(1,round(650*d/max(crop.size))) for d in crop.size), Image.Resampling.LANCZOS)
    try:
        raw = query_image(zoom, _NESTED_SPOONS, profile, timeout=25)
    except LocalizationError:
        return
    rows = raw.get("items") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not 2 <= len(rows) <= 4:
        return
    traced = []
    for row in rows:
        if not isinstance(row, dict):
            return
        box = _read_box(row.get("whole_box"))
        head = _coordinates([row.get("scoop_x"),row.get("scoop_y")], 2)
        tip = _coordinates([row.get("handle_x"),row.get("handle_y")], 2)
        if not box or not head or not tip:
            return
        traced.append((box, head, tip))
    if any(dist(head, tip) < .187 for _,head,tip in traced):
        # Some low-precision responses repeat the scoop as the tip. Request independent part patches.
        try:
            raw = query_image(crop.resize((560,560), Image.Resampling.LANCZOS), _SPOON_PATCHES, profile, timeout=20)
        except LocalizationError:
            return
        rows = raw.get("items") if isinstance(raw, dict) else raw
        if not isinstance(rows, list) or len(rows) != len(traced):
            return
        patches = []
        for row in rows:
            box = _read_box(row.get("tool_box")) if isinstance(row,dict) else None
            tip = _read_box(row.get("handle_patch")) if isinstance(row,dict) else None
            if not box or not tip:
                return
            patches.append((box,((tip[0]+tip[2])/2,(tip[1]+tip[3])/2)))
        repaired = []
        for box,head,tip in traced:
            best = min(range(len(patches)),key=lambda i:sum(abs(a-b) for a,b in zip(box,patches[i][0])))
            other,point = patches.pop(best)
            if _coverage(box,other) < .60:
                return
            repaired.append((box,head,point) if dist(head, tip) < .187 else (box,head,tip))
        traced = repaired
    new = []
    for box,head,tip in traced:
        if dist(head, tip) < .187 or any(dist(tip, old_tip) < .03 and dist(head, old_head) < .15
                                             for _,old_head,old_tip in new):
            return
        if not all(box[0] <= px <= box[2] and box[1] <= py <= box[3] for px,py in (head,tip)):
            return
        new.append((box,head,tip))
    for i,(box,head,tip) in enumerate(new):
        bounds = _within_crop(box, region)
        points = _within_crop((*head,*tip), region)
        if i == 0 and spoons:
            spoons[0].bbox_uv, spoons[0].point_uv, spoons[0].handle_uv = bounds, points[:2], points[2:]
        elif len(objects) < 9:
            objects.append(SceneObject(id=f"object-{len(objects)+1}",label="spoon",source="observed",
                bbox_uv=bounds, point_uv=points[:2], handle_uv=points[2:],
                support_id=seed.support_id if spoons else seed.id))


def _review_solid_points(image: Image.Image, objects: list[SceneObject], profile: Profile) -> None:
    """Find visible interior points for touching instances, where a box center can land on its neighbor."""
    for name in dict.fromkeys(instance_category(obj.label) for obj in objects):
        if name in _CUTLERY or name not in {"cup", "bottle", "glass", "apple", "pear", "banana", "orange",
                                           "bowl", "plate", "vase", "can", "book", "chair"}:
            continue
        siblings = [obj for obj in objects if instance_category(obj.label) == name and obj.bbox_uv]
        if not any(_coverage(a.bbox_uv, b.bbox_uv) > .18 for i, a in enumerate(siblings) for b in siblings[i+1:]):
            continue
        prompt = (f"Locate every distinct {name} visible in this photograph, including partly occluded instances. "
                  "Box the visible part only. Within each box mark a point on a clearly visible, unique surface "
                  "of that particular object away from nearby instances and away from the shared occlusion edge. "
                  'Return JSON {"instances":[{"box":[left,top,right,bottom],"point":[x,y]}]} with 0-1000 coordinates '
                  "independently for each image dimension. Single subject means one row. Exclude visually different "
                  "objects, reflections and printed pictures.")
        try:
            raw = query_image(image, prompt, profile, timeout=14)
        except LocalizationError:
            continue
        hits = raw.get("instances") if isinstance(raw, dict) else raw
        if not isinstance(hits, list):
            continue
        remaining = siblings.copy()
        for hit in hits[:8]:
            if not isinstance(hit, dict) or not remaining:
                continue
            box = _read_box(hit.get("box") or hit.get("bbox_2d"))
            point = _coordinates(hit.get("point"), 2)
            if not box or not point:
                continue
            item = min(remaining, key=lambda obj: sum(abs(a-b) for a, b in zip(box, obj.bbox_uv)))
            l, t, r, b = item.bbox_uv
            if not (l < point[0] < r and t < point[1] < b and _coverage(box, item.bbox_uv) > .65):
                continue
            # Reject a point surrounded by the other instance's exclusive box interior.
            overlaps = [peer.bbox_uv for peer in siblings if peer is not item]
            if any(a+.07*(c-a) < point[0] < c-.07*(c-a) and b+.07*(d-b) < point[1] < d-.07*(d-b)
                   for a, b, c, d in overlaps):
                continue
            item.point_uv = point
            remaining.remove(item)


def _review_instances(image: Image.Image, objects: list[SceneObject], profile: Profile) -> None:
    """Scan for omitted tools, and resolve overlapping proposals on their full-resolution joint crop."""
    # A broad inventory often spends all its slots on plates, food and bowls before reaching a utensil.
    proposals = []
    if len(objects) >= 3:
        try:
            result = query_image(image, _UTENSIL_SWEEP, profile, timeout=18)
            rows = result.get("utensils") if isinstance(result, dict) else result
            if isinstance(rows, list):
                proposals = _instance_rows(rows, 6)
        except LocalizationError:
            # A crowded full-frame response can repeat one box until it is truncated.
            # Each overlapping half has its own coordinate frame and a shorter inventory.
            tiles = ((0., 0., .55, 1.), (.45, 0., 1., 1.)) if image.width >= image.height else (
                (0., 0., 1., .55), (0., .45, 1., 1.))
            for tile in tiles:
                try:
                    compact = query_image(image.crop(_crop_bounds(image, tile)),
                        "Locate each distinct eating utensil, also if partly cropped or overlapping. Use tight "
                        'boxes of its whole visible length. Return at most six rows as JSON {"items":[["spoon",'
                        "left,top,right,bottom]]}. Allowed labels spoon, fork, knife. Coordinates 0 to 1000. "
                        "Empty if none.", profile, timeout=15)
                except LocalizationError:
                    continue
                rows = compact.get("items") if isinstance(compact, dict) else compact
                if isinstance(rows, list):
                    proposals.extend((name, _within_crop(part, tile)) for name, part in _instance_rows(rows, 6))
    groups = []
    for item in objects:
        if instance_category(item.label) in _CUTLERY and item.bbox_uv:
            groups.append(([item], [], item.bbox_uv, instance_category(item.label)))
    for name, box in proposals:
        if instance_category(name) in _CUTLERY:
            groups.append(([], [box], box, instance_category(name)))
    # Group same-category boxes before inspecting native pixels. Two spoons can share almost their entire head.
    merged = []
    for members, hints, box, name in groups:
        for i in range(len(merged)-1, -1, -1):
            old, old_hints, extent, category = merged[i]
            if category == name and _coverage(extent, box) >= .24:
                del merged[i]
                members = old + members
                hints = old_hints + hints
                box = (min(box[0],extent[0]),min(box[1],extent[1]),max(box[2],extent[2]),max(box[3],extent[3]))
        merged.append((members, hints, box, name))
    for members, hints, box, name in merged[:4]:
        candidates = utensil_instances(image, box, profile, name)
        expected = max(len(hints), len(members))
        if expected >= 2 and len(candidates) < expected:
            # Inspect a border around tightly cropped heads or handles before deciding two proposals are one.
            w, h = box[2]-box[0], box[3]-box[1]
            padded = (max(0.,box[0]-.15*w), max(0.,box[1]-.15*h),
                      min(1.,box[2]+.15*w), min(1.,box[3]+.15*h))
            wider = utensil_instances(image, padded, profile, name)
            if len(wider) > len(candidates):
                candidates = wider
        if not candidates or len(candidates) == len(members) == 1:
            continue
        if len(candidates) < len(members):
            continue
        pending = list(members)
        for candidate in sorted(candidates, key=lambda item: item.handle_uv):
            if pending:
                # Preserve IDs and relations established by dish inspection.
                current = min(pending, key=lambda other: sum(abs(a-b) for a, b in zip(
                    candidate.bbox_uv, other.bbox_uv)))
                pending.remove(current)
                current.bbox_uv, current.point_uv, current.handle_uv = (
                    candidate.bbox_uv, candidate.point_uv, candidate.handle_uv)
            elif len(objects) < 9:
                support = members[0].support_id if members else next((obj.support_id for obj in objects
                    if obj.support_id == "base"), None)
                objects.append(candidate.model_copy(update={"id": f"object-{len(objects)+1}", "support_id": support}))


def _inspect_dishes(image: Image.Image, objects: list[SceneObject], profile: Profile) -> None:
    dishes = [item for item in objects if instance_category(item.label) in {"plate", "bowl", "platter"}
              and min((item.bbox_uv[2]-item.bbox_uv[0])*image.width,
                      (item.bbox_uv[3]-item.bbox_uv[1])*image.height) >= 24]
    if not dishes:
        return
    # Keep the exact padded rectangle of each photo for mapping panel coordinates back to the source.
    panel = Image.new("RGB", (520, 325*len(dishes)), (54, 54, 54))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=22)
    tiles = []
    for rank, dish in enumerate(dishes):
        bounds = _crop_bounds(image, dish.bbox_uv)
        sample = image.crop(bounds)
        sample.thumbnail((520, 295))
        x, y = (520-sample.width)//2, 325*rank+30
        panel.paste(sample, (x, y))
        draw.text((10, 325*rank), f"DISH {rank+1}", font=font, fill="white")
        tiles.append((x, y, x+sample.width, y+sample.height))
    prompt = (
        "Each numbered photograph is a close-up of one dish from the same tabletop scene. Inspect each dish "
        "individually. Identify any clearly visible and recognisable objects resting in that dish, including "
        "pastries, bread, fruit, a utensil, a cup, even if partly cropped. Exclude background objects outside "
        'the dish and the dish itself. Reply only JSON {"contents":[[dish_number,"object noun",left,top,right,bottom]]}, '
        "at most 2 contents per dish, no rows for empty dishes. Use 0–1000 coordinates across the ENTIRE composite "
        "image, from its top-left to bottom-right corner. Each box must only include the visible subject inside "
        "the panel with that dish number."
    )
    try:
        response = query_image(panel, prompt, profile, timeout=15)
    except LocalizationError:
        return
    rows = response.get("contents") if isinstance(response, dict) else None
    if not isinstance(rows, list):
        return
    for row in rows[:2*len(dishes)]:
        if (not isinstance(row, list) or len(row) != 6 or type(row[0]) is not int
                or not 1 <= row[0] <= len(dishes) or not isinstance(row[1], str)):
            continue
        label = " ".join(row[1].split())[:40]
        candidate = _read_box(row[2:])
        if not label or candidate is None or instance_category(label) in {"plate", "bowl", "platter", "table", "surface"}:
            continue
        dish, tile = dishes[row[0]-1], tiles[row[0]-1]
        pixels = tuple(v*n for v, n in zip(candidate, panel.size*2))
        ox, oy, xmax, ymax = tile
        if not (ox <= (pixels[0]+pixels[2])/2 <= xmax and oy <= (pixels[1]+pixels[3])/2 <= ymax):
            continue
        crop_box = tuple(max(0., min(1., (v-tile[i%2])/(tile[2+i%2]-tile[i%2]))) for i, v in enumerate(pixels))
        box = _within_crop(crop_box, dish.bbox_uv)
        matches = [item for item in objects if instance_category(item.label) == instance_category(label)
                   and _coverage(box, item.bbox_uv) >= .65]
        if matches:
            if len(matches) == 1:
                item = matches[0]
                l, t, r, b = item.bbox_uv
                px, py = item.point_uv or ((l+r)/2, b-.05*(b-t))
                l, t, r, b = dish.bbox_uv
                if l <= px <= r and t <= py <= b and item.support_id in (None, "base"):
                    item.support_id = dish.id
            continue
        if len(objects) >= 6:
            continue
        # Confirm a new subject on its own dish at native resolution before allocating geometry.
        crop = image.crop(_crop_bounds(image, dish.bbox_uv))
        confirm = (f"Find the visible {label} in this crop. Return a tight box around the {label} itself excluding "
                   f"plate/table in 0-1000 coordinates. If there are several, return each clearly separable one. "
                   f'JSON {{"items":[["{label}",left,top,right,bottom]]}}; empty if absent.')
        try:
            checked = query_image(crop, confirm, profile, timeout=12)
        except LocalizationError:
            return
        candidates = checked.get("items") if isinstance(checked, dict) else None
        if not isinstance(candidates, list):
            continue
        for candidate in candidates[:2]:
            if (not isinstance(candidate, list) or len(candidate) != 5 or not isinstance(candidate[0], str)
                    or candidate[0].casefold() != label.casefold() or (local := _read_box(candidate[1:])) is None):
                continue
            verified = _within_crop(local, dish.bbox_uv)
            if _coverage(box, verified) < .65 or len(objects) >= 6:
                continue
            if any(instance_category(old.label) == instance_category(label) and _coverage(verified, old.bbox_uv) > .65 for old in objects):
                continue
            item = SceneObject(id=f"object-{len(objects)+1}", label=label, source="observed",
                               bbox_uv=verified, support_id=dish.id)
            _inspect_spoon(image, item, profile)
            objects.append(item)


def _fruit_detail(image: Image.Image, box: Box, label: str, profile: Profile) -> str:
    name = label.casefold()
    if name not in ("fruit", "apple", "pear"):
        return label
    x0, y0, x1, y1 = _crop_bounds(image, box)
    if min(x1-x0, y1-y0) < 20:
        return label
    prompt = (
        'Inspect the fruit in this photograph. Return JSON {"fruit":"apple|pear|other|unknown",'
        '"form":"whole|bitten|cut|unknown"}. Look for exposed flesh or a missing chunk caused by eating; '
        'a stalk, natural apple dimple or off-camera edge alone does not imply a bite. '
        'Identify a round variety by its peel and crown as well as its silhouette.'
    )
    try:
        detail = query_image(image.crop((x0, y0, x1, y1)), prompt, profile, timeout=12)
    except LocalizationError:
        return label
    if not isinstance(detail, dict) or detail.get("fruit") not in ("apple", "pear"):
        return label
    fruit = detail["fruit"]
    if name != "fruit" and name != fruit:
        return label
    form = detail.get("form")
    return f"{form} {fruit}" if form in ("bitten", "cut") else fruit


def plan_local_scene(image: Image.Image, profile: Profile, supplement: str = "", scene_type: str = "auto") -> ScenePlan:
    _check_request(supplement, scene_type)
    instructions = json.dumps({"type": scene_type, "notes": supplement}, ensure_ascii=False)
    try:
        result = query_image(image, f"{LOCAL_PROMPT}\nInput settings: {instructions}", profile, timeout=20)
    except LocalizationError:
        raise PlanningError("本地视觉模型未能返回场景规划。请重试，或手动选择场景类型。") from None
    if not isinstance(result, dict) or not isinstance(result.get("items"), list):
        raise PlanningError("本地视觉模型返回的场景规划格式不完整，请重试。")
    kind = result.get("type") if scene_type == "auto" else scene_type
    if not isinstance(kind, str) or kind not in SCENE_TYPES:
        raise PlanningError("本地模型未能识别场景类型。请手动选择场景类型后重试。")

    base = {"indoor": "floor", "outdoor": "ground", "tabletop": "tabletop"}.get(kind)
    visible_base = result.get("base") is True
    surfaces = [Surface(id="base", kind=base, source="observed" if visible_base else "inferred")] if (
        base and (visible_base or kind in ("indoor", "tabletop"))) else []
    objects = []
    limit = 1 if scene_type == "object" else 4
    if kind != "uncertain":
        rows = _instance_rows(result["items"], limit)
        if kind == "tabletop" and len(result["items"]) >= limit and len(rows) < limit:
            # A model can repeat the exact same detection until it exhausts its list.
            inventory_prompt = "\n".join((_LOCAL_CONTEXT, _RECHECK, _LOCAL_FORMAT))
            try:
                reviewed = query_image(image, f"{inventory_prompt}\nInput settings: {instructions}", profile, timeout=15)
            except LocalizationError:
                reviewed = None
            extra = reviewed.get("items") if isinstance(reviewed, dict) else None
            if isinstance(extra, list):
                merged = list(result["items"]) + extra
                rows = _instance_rows(merged, 6)
        for name, box in rows:
            label = _fruit_detail(image, box, name, profile)
            item = SceneObject(id=f"object-{len(objects)+1}", label=label, source="observed", bbox_uv=box,
                               support_id="base" if surfaces else None)
            _inspect_spoon(image, item, profile)
            objects.append(item)
    if kind == "tabletop":
        _inspect_dishes(image, objects, profile)
        _review_instances(image, objects, profile)
    if scene_type != "object" and kind in ("tabletop", "indoor", "object"):
        _nested_spoons(image, objects, profile)
    if kind in ("tabletop", "object"):
        _review_solid_points(image, objects, profile)
    if not objects and kind in ("object", "tabletop"):
        raise PlanningError("本地模型未能定位主要物体。请换一张主体轮廓更清楚的照片，或导入规划 JSON。")
    if kind == "outdoor" and not surfaces:
        kind, objects = "uncertain", []

    assumptions = [Assumption(target_id=None, reason="物体背面和尺度由单张照片估算。")]
    if kind == "indoor":
        assumptions.append(Assumption(target_id=None, reason="房间边界由可见深度推定，墙面为简化平面。"))
    if surfaces and not visible_base:
        assumptions.append(Assumption(target_id="base", reason="支撑面在照片中不清楚，位置由可见深度估算。"))
    labels = "、".join(item.label for item in objects)
    description = f"主要可见物体为{labels}。" if labels else "未识别出可单独建模的主要物体。"
    if kind == "uncertain":
        description, assumptions = "照片缺少足够的结构线索。户外场景需要可辨认的地面。", []
    return ScenePlan(scene_type=kind, description=description, surfaces=surfaces, openings=[],
                     objects=objects, background=[], assumptions=assumptions)


def request_scene_plan(image: Image.Image, supplement: str = "", scene_type: str = "auto") -> ScenePlan:
    _check_request(supplement, scene_type)
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise PlanningError("服务器尚未配置 DeepSeek 密钥。可以在此导入已有场景 JSON。")
    thumb = image.copy()
    thumb.thumbnail((1280, 1280))
    with BytesIO() as buffer:
        thumb.save(buffer, format="JPEG", quality=88)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    description = {"用户补充": supplement or "无", "指定类型": scene_type}
    prompt = PROMPT + "\n" + json.dumps(ScenePlan.model_json_schema(), ensure_ascii=False)
    payload = {
        "model": MODEL,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "max_tokens": 4000,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": [
                {"type": "text", "text": json.dumps(description, ensure_ascii=False)},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
            ]},
        ],
    }
    try:
        response = requests.post("https://api.deepseek.com/chat/completions",
                                 headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=(5, 75))
        if response.status_code in (401, 403):
            raise PlanningError("DeepSeek 授权失败，请检查服务端密钥。")
        if response.status_code == 429:
            raise PlanningError("DeepSeek 请求过多，请稍后重试。")
        response.raise_for_status()
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
        if choice.get("finish_reason") == "length" or not isinstance(content, str) or not content.strip():
            raise PlanningError("DeepSeek 返回空内容或规划被截断，请重试。")
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        raise PlanningError("连接 DeepSeek 失败，请检查模型服务后重试。") from None
    plan = parse_scene_plan(content)
    if scene_type != "auto" and plan.scene_type != scene_type:
        raise PlanningError("规划的类型与手动选择不一致，请重试或导入修正后的 JSON。")
    return plan
