"""Use numbered photo crops to enrich a local scene plan with visible attributes."""
import json
from math import ceil, floor

from PIL import Image, ImageDraw, ImageFont

from .config import Profile
from .scene_plan import Assumption, PlanningError, SCENE_TYPES, SceneObject, ScenePlan
from .vlm import LocalizationError, query_image


DETAIL_PROMPT = """Inspect the small numbered crops below the complete photograph. The provided list names
the intended subject in each crop. Return only one compact JSON array, one row per crop:
[id, short English object name, main visible color, visible material, visible shape in 2-4 words].
Example format: [[1,"lamp","black","metal","tapered shade"]]. Use an empty string for uncertain attributes.
Check the provisional name, but focus on the intended object rather than its background. Describe only what
is visible. Do not predict geometry behind the object or add objects to the image."""
_BASE_LABELS = {"floor": "地板", "ground": "地面", "tabletop": "桌面"}
_LABEL_ALIASES = {"armchair": "chair", "mug": "cup", "couch": "sofa"}


def _category(label: str) -> str:
    word = label.casefold().split()[-1]
    return _LABEL_ALIASES.get(word, word)


def _detail_image(image: Image.Image, objects: list[SceneObject]) -> Image.Image:
    width, height = image.size
    overview = image.copy()
    columns = len(objects)
    tile_width, tile_height = 480, 260
    overview.thumbnail((tile_width*columns, 280))
    panel = Image.new("RGB", (tile_width*columns, overview.height+tile_height), "#202631")
    panel.paste(overview, ((panel.width-overview.width)//2, 0))
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=18)
    for index, item in enumerate(objects):
        left, top, right, bottom = item.bbox_uv
        crop = image.crop((floor(left*width), floor(top*height), ceil(right*width), ceil(bottom*height)))
        scale = min((tile_width-10)/crop.width, (tile_height-35)/crop.height)
        crop = crop.resize((max(1, round(crop.width*scale)), max(1, round(crop.height*scale))), Image.Resampling.LANCZOS)
        x, y = index*tile_width, overview.height
        panel.paste(crop, (x+(tile_width-crop.width)//2, y+29))
        draw.text((x+8, y+4), str(index+1), font=font, fill="white")
    return panel


def _apply_details(plan: ScenePlan, raw: object) -> ScenePlan:
    if not isinstance(raw, list):
        raise PlanningError("局部模型未返回可用的物体细节。")
    reviewed = {}
    for row in raw:
        if (isinstance(row, list) and len(row) == 5 and type(row[0]) is int and
                1 <= row[0] <= len(plan.objects) and all(isinstance(value, str) for value in row[1:])):
            fields = [" ".join(value.split())[:32] for value in row[1:]]
            if any(fields):
                reviewed.setdefault(row[0], fields)
    if not reviewed:
        raise PlanningError("局部模型未返回可用的物体细节。")

    updated = plan.model_copy(deep=True)
    description = [f"以输入照片为基准生成{SCENE_TYPES[plan.scene_type]} 3D 布局。保留原相机视角、主体数量和相对摆位。"]
    base = next((_BASE_LABELS[surface.kind] for surface in plan.surfaces if surface.kind in _BASE_LABELS), None)
    if base:
        description.append(f"依据照片深度校准物体与{base}的接触位置。")
    for index, item in enumerate(updated.objects, 1):
        left, top, right, bottom = item.bbox_uv
        center = (left+right)/2
        side = "左侧" if center < .36 else "右侧" if center > .64 else "中央"
        candidate, color, material, shape = reviewed.get(index, ("", "", "", ""))
        matching_name = not candidate or _category(candidate) == _category(item.label)
        if matching_name:
            item.visible_color = color or item.visible_color
            item.material = material or item.material
            item.visible_shape = shape or item.visible_shape
        elif len(updated.assumptions) < 40:
            updated.assumptions.append(Assumption(target_id=item.id,
                                                  reason=f"{side}「{item.label}」的局部分类为「{candidate}」，保留初次定位，需人工确认。"))
        observed = "、".join(value for value in (item.visible_color, item.material, item.visible_shape) if value)
        box = f"{left:.2f},{top:.2f}–{right:.2f},{bottom:.2f}"
        line = f"- {side}「{item.label[:28]}」，归一化投影框 {box}。"
        if observed:
            line += f"局部图估计外观为{observed}。"
        description.append(line)
    description.append("保持可见轮廓和相对尺度。遮挡处及侧后方用与可见部分一致的简单形体估算。")
    full = "\n".join(description)
    if len(full) > 800:
        # Keep every instance in the summary. Its full box and attributes stay on the corresponding object.
        inventory = "、".join(f"{i} {item.label[:24]}" for i, item in enumerate(updated.objects, 1))
        full = f"场景的 {len(updated.objects)} 个主体为{inventory}。各主体的位置和已识别的外观见规划条目。"
    updated.description = full
    return ScenePlan.model_validate(updated.model_dump())


def refine_local_scene(image: Image.Image, profile: Profile, plan: ScenePlan, supplement: str = "") -> ScenePlan:
    if not plan.objects or any(item.bbox_uv is None for item in plan.objects):
        raise PlanningError("照片中缺少可复核的主体。")
    rows = []
    # Two adjacent crops remain legible and avoid assigning one object's description to a different row.
    for start in range(0, len(plan.objects), 2):
        items = plan.objects[start:start+2]
        notes = json.dumps({"objects": [item.label for item in items], "notes": supplement}, ensure_ascii=False)
        try:
            raw = query_image(_detail_image(image, items), f"{DETAIL_PROMPT}\nOrdered subjects and notes: {notes}",
                              profile, timeout=15)
        except LocalizationError:
            break
        if isinstance(raw, list):
            rows.extend([[start+row[0], *row[1:]] for row in raw
                         if isinstance(row, list) and len(row) == 5 and type(row[0]) is int and 1 <= row[0] <= len(items)])
    return _apply_details(plan, rows)
