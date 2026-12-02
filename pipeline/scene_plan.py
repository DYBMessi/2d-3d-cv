"""Plan a scene with a local VLM or DeepSeek, or validate a saved plan."""
import base64
from io import BytesIO
import json
import os
from pathlib import Path
from typing import Annotated, Literal

from PIL import Image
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
LOCAL_PROMPT = """Classify this photo: indoor (room), outdoor, tabletop (objects on a close-up surface),
object (a single close-up subject), or uncertain (no reliable spatial clues).
Output only a compact JSON object like {"type":"indoor","base":true,"items":[["sofa",10,230,470,820]]}.
"base" is true only when the room floor, outdoor ground or table surface is clearly visible.
List up to four distinct, prominent visible objects from largest to smallest (only one for object).
Use short English noun labels, such as table, sofa, chair, cabinet, TV, bed, mug, bottle, or plant.
Use tight boxes [label,left,top,right,bottom], normalized independently to 0–1000 from top left.
Exclude walls, openings, ground, sky, rugs, and the supporting surface in tabletop. Do not invent hidden items.
Use the specified type unless it is auto. Consider user notes when identifying visible items."""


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


def _fruit_detail(image: Image.Image, box: Box, label: str, profile: Profile) -> str:
    name = label.casefold()
    if name not in ("fruit", "apple", "pear"):
        return label
    x0, y0, x1, y1 = (round(v*n) for v, n in zip(box, image.size*2))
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
    limit = 1 if kind == "object" else 4
    if kind != "uncertain":
        for row in result["items"][:limit]:
            if not isinstance(row, list) or len(row) != 5 or not isinstance(row[0], str) or not row[0].strip():
                continue
            box = _coordinates(row[1:], 4)
            if box and box[0] < box[2] and box[1] < box[3]:
                label = _fruit_detail(image, box, row[0].strip()[:80], profile)
                objects.append(SceneObject(id=f"object-{len(objects)+1}", label=label,
                                           source="observed", bbox_uv=box,
                                           support_id="base" if surfaces else None))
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
