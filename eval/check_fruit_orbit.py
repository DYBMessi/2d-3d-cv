"""Compare a single-photo object GLB to input and held-out turntable silhouettes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from eval.mesh_projection import triangle_depth


def projection(mesh, camera, image_size, angle):
    # A margin avoids truncating a rear silhouette wider than the input crop.
    width, height = np.asarray(image_size) * 3
    fx, fy, cx, cy = camera["intrinsics_uv"]
    k = np.array([[fx*width, 0, (cx+.5)*width-.5],
                  [0, fy*height, (cy+.5)*height-.5], [0, 0, 1]])
    center = mesh.bounds.mean(axis=0)
    turn = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    world = (mesh.vertices-center) @ turn.T + center
    camera_xyz = world @ np.asarray(camera["rotation"]) * [1., -1., -1.]
    depth = triangle_depth(camera_xyz, mesh.faces, k, (2*height, 2*width))
    return np.isfinite(depth) & (depth > 0)


def cropped(mask):
    y, x = np.nonzero(mask)
    if not len(y):
        raise ValueError("Empty silhouette")
    return mask[y.min():y.max()+1, x.min():x.max()+1]


def silhouette_score(projected, reference, scale):
    mask = cropped(projected).astype(np.uint8)
    aligned = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    ref = cropped(reference)
    # The original frames are independently cropped. Remove translation only.
    coords = [np.column_stack(np.nonzero(m)) for m in (aligned, ref)]
    # Round only the centroid shift, preserving all foreground pixels.
    a = coords[0] + np.rint(coords[1].mean(axis=0)-coords[0].mean(axis=0)).astype(int)
    b = coords[1]
    low = np.minimum(a.min(axis=0), b.min(axis=0))
    shape = np.maximum(a.max(axis=0), b.max(axis=0)) - low + 1
    pair = np.zeros((2, *shape), dtype=bool)
    for canvas, points in zip(pair, (a, b), strict=True):
        canvas[tuple((points-low).T)] = True
    return round(float((pair[0] & pair[1]).sum() / (pair[0] | pair[1]).sum()), 4)


def measure(glb, front_mask, rear_mask, degrees=180.0):
    scene = trimesh.load_scene(glb, process=False)
    meta = scene.metadata["world"]
    item, = meta["objects"]
    mesh = scene.geometry["object " + item["id"]]
    with Image.open(front_mask) as im:
        size = im.size
        front_ref = np.asarray(im.convert("L")) > 0
    with Image.open(rear_mask) as im:
        rear_ref = np.asarray(im.convert("L")) > 0
    front = projection(mesh, meta["camera"], size, 0.)
    rear = projection(mesh, meta["camera"], size, degrees)
    # The only scale estimate is derived from the input, then reused for the held-out view.
    scale = cropped(front_ref).shape[0] / cropped(front).shape[0]
    return {"geometry": item["geometry"], "front_iou": silhouette_score(front, front_ref, scale),
            "opposite_iou": silhouette_score(rear, rear_ref, scale)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("input_mask", type=Path)
    parser.add_argument("opposite_mask", type=Path)
    parser.add_argument("--degrees", type=float, default=180.)
    args = parser.parse_args()
    print(json.dumps(measure(args.glb, args.input_mask, args.opposite_mask, args.degrees), indent=2))
