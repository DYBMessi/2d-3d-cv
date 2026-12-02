import base64
from dataclasses import dataclass
from io import BytesIO
import json
import re

from PIL import Image
import requests

from .config import Profile


class NoTarget(ValueError):
    """The instruction did not resolve to one visible target."""


class ClarificationNeeded(NoTarget):
    """Several visible targets or an unanchored reference need more detail."""


class LocalizationError(RuntimeError):
    """The VLM service failed or returned a malformed localization."""


_UNRESOLVED = re.compile(
    r"^(?:(?:麻烦|请|你|帮我|我想|我说的是|就是|把|选择|选中|选一下|选|找出|找到|找|定位|提取|生成))*"
    r"[这那](?:(?:一)?[个只件辆张把条本杯颗])?"
    r"(?P<description>[\u4e00-\u9fff]{0,12}?)"
    r"(?:找出来|选出来|提取出来|找出|选出|吧)?$"
)
_FEATURE = re.compile(r"左|右|前|后|上|下|中间|远|近|最大|最小|第|旁|里的|颜色|[红橙黄绿蓝紫黑白灰棕粉金银]色|的")
_EXTREME = re.compile(r"最(?P<direction>[左右])(?:边|侧)的(?P<category>[\u4e00-\u9fffA-Za-z]{1,14})[。！？!.?]*$")
_CLARIFY = "请补充物体的颜色、方位或参照物，例如「桌上左边的杯子」。"


def require_reference(instruction: str) -> None:
    compact = re.sub(r"[\s，。！？、,.!?]+", "", instruction)
    if (match := _UNRESOLVED.fullmatch(compact)) and not _FEATURE.search(match["description"]):
        raise ClarificationNeeded(_CLARIFY)


@dataclass(frozen=True)
class Target:
    label: str
    point: tuple[float, float]
    box: tuple[float, float, float, float] | None = None


def _coordinates(value: object, count: int) -> tuple[float, ...] | None:
    if not isinstance(value, list) or len(value) != count:
        return None
    if not all(type(number) in (int, float) and 0 <= number <= 1000 for number in value):
        return None
    return tuple(number / 1000 for number in value)


def _box(result: dict) -> tuple[float, float, float, float] | None:
    box = _coordinates(result.get("bbox_2d"), 4)
    if box and box[0] < box[2] and box[1] < box[3]:
        return box
    return None


def _unique_result(value: object) -> dict:
    if isinstance(value, dict):
        return value
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise LocalizationError("定位模型返回了无效坐标，请重试。")
    if len(value) == 1:
        return value[0]

    # Some models repeat one target with increasingly tight bounding boxes.
    boxes = [_box(item) for item in value]
    if boxes and all(box is not None for box in boxes) and all(item.get("label") == value[0].get("label") for item in value):
        smallest = min(range(len(boxes)), key=lambda index: (boxes[index][2] - boxes[index][0]) * (boxes[index][3] - boxes[index][1]))
        left, top, right, bottom = boxes[smallest]
        if all(box[0] <= left and box[1] <= top and box[2] >= right and box[3] >= bottom for box in boxes):
            return value[smallest]

    raise ClarificationNeeded(_CLARIFY)


def _decode_target(text: str) -> object:
    text = text.rsplit("</think>", 1)[-1]
    starts = [index for delimiter in ("{", "[") if (index := text.find(delimiter)) >= 0]
    if not starts:
        raise LocalizationError("定位模型没有返回坐标，请换一种方式描述目标。")
    try:
        value, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    except json.JSONDecodeError as error:
        raise LocalizationError("定位模型返回了无效坐标，请重试。") from error
    return value


def _parse_item(result: dict) -> Target:
    if result.get("status") == "ambiguous":
        raise ClarificationNeeded(_CLARIFY)
    if result.get("status") == "not_found":
        raise NoTarget("照片中未找到符合描述的物体，请核对图片和目标名称。")

    box = _box(result)
    point = _coordinates(result.get("point_2d"), 2)
    if box and (point is None or not (box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3])):
        point = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    if point is None:
        raise LocalizationError("定位模型返回了无效坐标，请重试。")

    label = result.get("label")
    if not isinstance(label, str) or not label.strip():
        label = "目标"
    return Target(label.strip()[:80], point, box)


def parse_target(text: str) -> Target:
    return _parse_item(_unique_result(_decode_target(text)))


def _request_target(encoded: str, prompt: str, profile: Profile, *, timeout: int = 45) -> str:
    payload = {
        "model": profile.vlm_model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "max_tokens": profile.vlm_max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = requests.post(f"{profile.vlm_url.rstrip('/')}/chat/completions", json=payload, timeout=(3, timeout))
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("empty VLM message")
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as error:
        raise LocalizationError("无法取得定位结果，请检查本地 VLM 服务后重试。") from error
    return content


def _encode_image(image: Image.Image, profile: Profile) -> str:
    thumbnail = image.copy()
    thumbnail.thumbnail((profile.vlm_image_side, profile.vlm_image_side), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    thumbnail.save(buffer, format="JPEG", quality=91)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def query_image(image: Image.Image, prompt: str, profile: Profile, *, timeout: int = 45) -> object:
    return _decode_target(_request_target(_encode_image(image, profile), prompt, profile, timeout=timeout))


def locate(image: Image.Image, instruction: str, profile: Profile) -> Target:
    require_reference(instruction)
    encoded = _encode_image(image, profile)
    if profile.rank_lateral_targets and (match := _EXTREME.search(instruction.strip())):
        categories = match["category"]
        enumeration = (
            f"List every independently visible instance of the object category {categories}, including partial "
            "instances that are clearly identifiable. Return a JSON list. Each item has the tight box and one "
            "interior point belonging to just that instance. Avoid combining separate instances into one box. "
            "Coordinates 0–1000. For example "
            '[{"label":"object","bbox_2d":[40,100,240,420],"point_2d":[110,210]}]. '
            "Return only the JSON list, ordered from left to right. Detect up to five distinct instances."
        )
        try:
            objects = _decode_target(_request_target(encoded, enumeration, profile))
            if isinstance(objects, list) and objects and all(isinstance(item, dict) for item in objects):
                targets = [_parse_item(item) for item in objects]
                select = min if match["direction"] == "左" else max
                return select(targets, key=lambda item: (item.box[0] + item.box[2]) / 2 if item.box else item.point[0])
        except (LocalizationError, NoTarget):
            # The original single-target request can still recover from a malformed candidate list.
            pass
    prompt = (
        "Locate exactly one visible object matching this instruction. Interpret left and right "
        "from the viewer's perspective. Use nearby objects as spatial references when requested. "
        "Return just one JSON object. Use the format "
        '{"status":"ok","label":"short Chinese name","bbox_2d":[x1,y1,x2,y2],"point_2d":[x,y]}. '
        "Give the tight bounding box and an interior point on the object. Normalize x and y "
        "independently to 0–1000 from the upper-left corner to the lower-right corner. "
        'If there is no such visible object return {"status":"not_found"}. '
        'If the instruction does not identify a unique object return {"status":"ambiguous"}. '
        f"Instruction: {instruction}"
    )
    return parse_target(_request_target(encoded, prompt, profile))
