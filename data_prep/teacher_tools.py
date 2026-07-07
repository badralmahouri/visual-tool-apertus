"""Geometry-only execution of the 3 visual tools for TEACHER trajectory generation.

During cold-start teacher generation the teacher (Qwen3-VL) reads PIXEL images, not
IBQ tokens, so this module performs ONLY the geometric manipulation each live tool
does and returns a PIL image downscaled to the SAME resolution the Apertus student
will later see (``smart_resize`` to the tool's ``max_patches``). The IBQ encoding for
the student is deferred to the cold-start SFT parse (``prepare_coldstart_parse.py``).

Geometry mirrors the live verl tools so the cold-start matches RL exactly:
  - tools/image_zoom_in_emu_tool.py  (bbox rescale displayed->original, crop, min_dimension)
  - tools/line_drawing_emu_tool.py   (point clamp, ImageDraw.line)
  - tools/rotate_flip_emu_tool.py    (VALID_OPERATIONS, rotate/flip/transpose)

``smart_resize`` is IMPORTED (not copied) from inference.vision so the pixels the
teacher sees are byte-for-byte the student's downscale — no drift on the faithfulness-
critical step. The small arg-validation helpers below are mirrored (with citations)
to keep this module free of the verl/BaseTool dependency, matching the codebase's
existing practice of duplicating `_scale_bbox` (it also lives in prepare_cof_sft_parse).

Each live tool re-reads a FIXED base image per call (it is stateless w.r.t. prior
turns): ZoomIn crops the ORIGINAL full-res; LineDrawing/RotateFlip transform the
DISPLAYED main image. The teacher harness mirrors this — see data_prep/teacher_generate.py.
"""

import os
import sys
from math import ceil, floor
from typing import Any

from PIL import Image, ImageDraw, ImageOps

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference.vision import smart_resize


class ToolError(ValueError):
    """Invalid tool-call arguments (mirrors the emu tools' error-text returns)."""


# --- ZoomIn ---------------------------------------------------------------
# Mirrors tools/image_zoom_in_emu_tool.py (_scale_bbox, _sanitize_bbox).

def _scale_bbox(bbox, src_size, dst_size):
    """Rescale [x1,y1,x2,y2] from src (w,h) to dst (w,h). == image_zoom_in_emu_tool._scale_bbox"""
    sw, sh = src_size
    if sw <= 0 or sh <= 0:
        return [float(v) for v in bbox]
    dw, dh = dst_size
    sx, sy = dw / sw, dh / sh
    x1, y1, x2, y2 = bbox
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


def _sanitize_bbox(bbox, image_width, image_height, min_dimension=16):
    """Clamp to bounds, validate, snap to int. == image_zoom_in_emu_tool._sanitize_bbox.

    Returns int [x1,y1,x2,y2] inside the image with both sides >= min_dimension, or None.
    """
    left = max(0.0, float(bbox[0]))
    top = max(0.0, float(bbox[1]))
    right = min(float(image_width), float(bbox[2]))
    bottom = min(float(image_height), float(bbox[3]))
    if not (left < right and top < bottom):
        return None
    h, w = bottom - top, right - left
    if h < min_dimension or w < min_dimension:
        return None
    if max(h, w) / min(h, w) > 100:
        return None
    return [floor(left), floor(top), ceil(right), ceil(bottom)]


def zoom_in(
    original: Image.Image,
    bbox_displayed: list[float],
    displayed_size: tuple[int, int],
    max_patches: int = 512,
    min_dimension: int = 16,
) -> tuple[Image.Image, dict[str, Any]]:
    """Crop the ORIGINAL full-res image at a displayed-space bbox; return the
    student-faithful crop (smart_resize'd to <= max_patches).

    original:        full-resolution source PIL image (un-downscaled).
    bbox_displayed:  [x1,y1,x2,y2] in the DISPLAYED image's pixel space.
    displayed_size:  (W,H) of the downscaled image the teacher saw.

    Raises ToolError on an invalid bbox (mirrors the live tool's error return).
    """
    if not isinstance(bbox_displayed, (list, tuple)) or len(bbox_displayed) != 4:
        raise ToolError("bbox_2d must be a list of 4 numbers")
    try:
        bbox = [float(v) for v in bbox_displayed]
    except (TypeError, ValueError):
        raise ToolError("bbox_2d entries must be numeric")

    if tuple(displayed_size) != original.size:
        bbox = _scale_bbox(bbox, displayed_size, original.size)
    sanitized = _sanitize_bbox(bbox, original.width, original.height, min_dimension)
    if sanitized is None:
        raise ToolError(
            f"bbox {list(bbox_displayed)} is invalid or has a side smaller than "
            f"{min_dimension}px after clamping to the image"
        )
    crop = original.crop(tuple(sanitized))
    shown = smart_resize(crop, max_patches=max_patches)
    meta = {
        "bbox_displayed": [float(v) for v in bbox_displayed],
        "bbox_original": sanitized,
        "crop_size": list(crop.size),
        "shown_size": list(shown.size),
    }
    return shown, meta


# --- LineDrawing ----------------------------------------------------------
# Mirrors tools/line_drawing_emu_tool.py (_parse_points, _parse_width, ImageDraw.line).

def _parse_points(points, image_width, image_height, max_points=64):
    if not isinstance(points, (list, tuple)):
        raise ToolError("points must be a list of [x, y] coordinates")
    if len(points) < 2:
        raise ToolError("points must contain at least two coordinates")
    if len(points) > max_points:
        raise ToolError(f"points must contain at most {max_points} coordinates")
    parsed = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ToolError("each point must be [x, y]")
        x = max(0, min(image_width - 1, int(round(float(point[0])))))
        y = max(0, min(image_height - 1, int(round(float(point[1])))))
        parsed.append((x, y))
    return parsed


def draw_lines(
    displayed: Image.Image,
    points: list,
    color: str = "red",
    width: Any = 4,
    max_points: int = 64,
    max_patches: int = 1024,
) -> tuple[Image.Image, dict[str, Any]]:
    """Draw connected line segments on the DISPLAYED image; return student-faithful image."""
    pts = _parse_points(points, displayed.width, displayed.height, max_points)
    w = 4 if width is None else max(1, min(64, int(round(float(width)))))
    col = str(color or "red")
    annotated = displayed.copy()
    try:
        ImageDraw.Draw(annotated).line(pts, fill=col, width=w)
    except Exception as e:  # bad color name etc.
        raise ToolError(f"failed to draw line: {e}")
    shown = smart_resize(annotated, max_patches=max_patches)
    meta = {"points": [list(p) for p in pts], "color": col, "width": w, "shown_size": list(shown.size)}
    return shown, meta


# --- RotateFlip -----------------------------------------------------------
# Mirrors tools/rotate_flip_emu_tool.py (VALID_OPERATIONS, _apply).

VALID_OPERATIONS = {
    "rotate_30", "rotate_45", "rotate_60", "rotate_90", "rotate_120", "rotate_135",
    "rotate_150", "rotate_180", "rotate_210", "rotate_225", "rotate_240", "rotate_270",
    "rotate_300", "rotate_315", "rotate_330", "flip_horizontal", "flip_vertical",
    "transpose", "transverse",
}


def _apply_ops(image: Image.Image, operations: list[str]) -> Image.Image:
    transformed = image.copy()
    for op in operations:
        if op.startswith("rotate_"):
            angle = int(op.removeprefix("rotate_"))
            transformed = transformed.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        elif op == "flip_horizontal":
            transformed = ImageOps.mirror(transformed)
        elif op == "flip_vertical":
            transformed = ImageOps.flip(transformed)
        elif op == "transpose":
            transformed = transformed.transpose(Image.Transpose.TRANSPOSE)
        elif op == "transverse":
            transformed = transformed.transpose(Image.Transpose.TRANSVERSE)
    return transformed


def rotate_flip(
    displayed: Image.Image,
    operations: Any,
    max_operations: int = 4,
    max_patches: int = 1024,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply discretized rotate/flip op(s) to the DISPLAYED image; return student-faithful image.

    ``operations`` may be a single op string or a list of op strings.
    """
    if isinstance(operations, str):
        operations = [operations]
    if not isinstance(operations, (list, tuple)) or not operations:
        raise ToolError("provide operation or operations")
    if len(operations) > max_operations:
        raise ToolError(f"operations must contain at most {max_operations} items")
    ops = [str(o).strip().lower() for o in operations]
    invalid = [o for o in ops if o not in VALID_OPERATIONS]
    if invalid:
        raise ToolError(f"invalid operation(s): {invalid}; valid: {sorted(VALID_OPERATIONS)}")
    transformed = _apply_ops(displayed, ops)
    shown = smart_resize(transformed, max_patches=max_patches)
    return shown, {"operations": ops, "shown_size": list(shown.size)}


# --- Main image -----------------------------------------------------------

def downscale_main(original: Image.Image, max_patches: int = 2048) -> tuple[Image.Image, dict[str, Any]]:
    """The student's view of the main image: smart_resize(original).

    Returns (displayed_image, meta) where meta carries original/displayed sizes so the
    harness can rescale the teacher's displayed-space bboxes back to the original.
    """
    shown = smart_resize(original, max_patches=max_patches)
    return shown, {"original_size": list(original.size), "displayed_size": list(shown.size)}
