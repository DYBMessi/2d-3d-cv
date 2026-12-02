"""Simple local furniture and object meshes in Y-up coordinates."""
import numpy as np
from PIL import ImageColor
import trimesh


_COLORS = {"白": "#dedbd2", "浅木": "#bc946b", "深木": "#61472f", "木": "#a07c56",
           "米": "#c5b394", "灰": "#a1a19f", "黑": "#29292a", "棕": "#8e6652", "蓝": "#5b7d9d",
           "绿": "#638268", "红": "#a24f46", "黄": "#ba9859", "粉": "#be8d8f"}


def surface_color(description: str | None, fallback) -> np.ndarray:
    if description:
        try:
            return np.asarray(ImageColor.getrgb(description)[:3], dtype=float)
        except ValueError:
            for word, color in _COLORS.items():
                if word in description:
                    return np.asarray(ImageColor.getrgb(color), dtype=float)
    return np.asarray(fallback, dtype=float)


def paint(mesh, color, *, vertices=False):
    rgb = np.asarray(color, dtype=float) / 255
    linear = np.where(rgb < .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
    material = trimesh.visual.material.PBRMaterial(
        name="scene material", roughnessFactor=1, metallicFactor=0, doubleSided=True,
        baseColorFactor=None if vertices else [*linear.clip(0, 1), 1.],
    )
    visual = trimesh.visual.texture.TextureVisuals(material=material)
    if vertices:
        alpha = np.full((len(rgb), 1), 255, dtype=np.uint8)
        visual.vertex_attributes["color"] = np.c_[np.round(linear.clip(0, 1)*255).astype(np.uint8), alpha]
    mesh.visual = visual
    return mesh


def object_asset(label: str, color):
    label = label.casefold()
    parts = []

    def block(size, center, tint=1.):
        part = trimesh.creation.box(extents=size)
        part.apply_translation(center)
        part.visual.vertex_colors = np.tile([*np.clip(color*tint, 0, 255), 255], (len(part.vertices), 1)).astype(np.uint8)
        parts.append(part)

    def legs(width, depth, top, leg):
        for x in (-width, width):
            for z in (-depth, depth):
                block((leg, top, leg), (x, top/2, z), .62)

    if any(name in label for name in ("bed", "床")) and "bedside" not in label and "床头柜" not in label:
        legs(.40, .72, .21, .08)
        block((1., .18, 1.72), (0, .26, 0), .72)
        block((.95, .18, 1.63), (0, .43, .02), 1.07)
        block((1., .65, .10), (0, .46, -.81), .75)
        for x in (-.22, .22):
            block((.35, .075, .31), (x, .55, -.52), 1.21)
    elif any(name in label for name in ("sofa", "couch", "沙发", "座椅", "扶手椅", "armchair")):
        legs(.68, .34, .12, .07)
        block((1.56, .30, .86), (0, .25, 0), .84)
        block((1.55, .64, .16), (0, .52, -.35))
        block((1.25, .13, .65), (0, .43, .04), 1.08)
        for x in (-.72, .72):
            block((.19, .34, .86), (x, .42, 0), .92)
    elif any(name in label for name in ("chair", "椅", "stool", "凳")):
        legs(.36, .36, .47, .08)
        block((.92, .11, .87), (0, .51, 0))
        if "stool" not in label and "凳" not in label:
            block((.87, .57, .11), (0, .74, -.39), .88)
    elif any(name in label for name in ("table", "desk", "桌", "几")) and not any(name in label for name in ("bedside", "床头柜")):
        legs(.58, .37, .67, .09)
        block((1.42, .09, .93), (0, .69, 0))
    elif any(name in label for name in ("tv", "monitor", "screen", "电视", "显示器", "屏幕")):
        block((.62, .06, .30), (0, .03, 0), .68)
        block((.12, .15, .11), (0, .11, 0), .50)
        block((1., .59, .085), (0, .45, 0), .42)
        block((.94, .53, .025), (0, .45, .052), .18)
    elif any(name in label for name in ("cup", "mug", "杯", "bottle", "瓶", "bowl", "碗")):
        cup = any(name in label for name in ("cup", "mug", "杯"))
        bottle = any(name in label for name in ("bottle", "瓶"))
        height = .65 if bottle else .60 if cup else .32
        form = trimesh.creation.annulus(r_min=.31, r_max=.36, height=height, sections=28)
        form.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, (1, 0, 0)))
        form.apply_translation((0, height/2, 0))
        base = trimesh.creation.cylinder(radius=.36, height=.055, sections=28)
        base.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, (1, 0, 0)))
        base.apply_translation((0, .028, 0))
        parts.extend([form, base])
        if bottle:
            neck = trimesh.creation.cylinder(radius=.16, height=.23, sections=28)
            neck.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, (1, 0, 0)))
            neck.apply_translation((0, height+.10, 0))
            parts.append(neck)
        if cup:
            handle = trimesh.creation.torus(major_radius=.19, minor_radius=.045, major_sections=22, minor_sections=8)
            handle.apply_translation((.43, .31, 0))
            parts.append(handle)
        for part in parts:
            part.visual.vertex_colors = np.tile([*color, 255], (len(part.vertices), 1)).astype(np.uint8)
    elif any(name in label for name in ("cabinet", "shelf", "wardrobe", "dresser", "柜", "架")):
        block((1., 1., .48), (0, .5, 0), .9)
        for x in (-.25, .25):
            block((.46, .89, .045), (x, .53, .25))
            block((.045, .17, .04), (x*.35, .53, .29), .55)
    elif any(name in label for name in ("plant", "盆栽", "绿植")):
        pot = trimesh.creation.cylinder(radius=.25, height=.36, sections=24)
        pot.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, (1, 0, 0)))
        pot.apply_translation((0, max(0., -pot.bounds[0, 1]), 0))
        pot.visual.vertex_colors = np.tile([159, 105, 71, 255], (len(pot.vertices), 1))
        parts.append(pot)
        for pivot in ((-.12, .57, -.07), (.13, .73, .07), (.01, .91, -.03)):
            leaves = trimesh.creation.icosphere(subdivisions=2, radius=.27)
            leaves.apply_scale((1., 1.3, .81))
            leaves.apply_translation(pivot)
            leaves.visual.vertex_colors = np.tile([*np.clip(color, 0, 255), 255], (len(leaves.vertices), 1))
            parts.append(leaves)
    else:
        return None
    mesh = trimesh.util.concatenate(parts)
    return paint(mesh, mesh.visual.vertex_colors[:, :3].copy(), vertices=True)
