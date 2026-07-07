"""Apertus image_zoom_in_tool for verl rollouts.

Differs from verl/tools/image_zoom_in_tool.py:
- Returns the cropped region as IBQ token text (string), not as a PIL image.
  Apertus consumes images via inline IBQ token strings, so the tool message
  body is a string starting with <|img_start|> and ending with <|img_end|>.
- Source image is loaded from `image_path` provided by the dataset row via
  tools_kwargs.image_zoom_in_tool.create_kwargs.image_path. The model passes
  only `bbox_2d` in the tool call.
- Schema exposes only `bbox_2d` (no label, no ratio).
"""

import logging
import os
import sys
from math import ceil, floor
from typing import Any, Optional
from uuid import uuid4

from PIL import Image

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference.vision import encode_image
from tools.vq_cache import get_vq_model, resolve_vq_device

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _scale_bbox(bbox: list[float], src_size: tuple[int, int], dst_size: tuple[int, int]) -> list[float]:
    """Rescale [x1, y1, x2, y2] from a source image size to a destination size."""
    sw, sh = src_size
    if sw <= 0 or sh <= 0:
        return list(bbox)
    dw, dh = dst_size
    sx, sy = dw / sw, dh / sh
    x1, y1, x2, y2 = bbox
    return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]


class ImageZoomInEmuTool(BaseTool):
    """Crop a bbox from a source image and return its IBQ token string."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.vq_model_path: str = config["vq_model_path"]
        self.vq_device: str = config.get("vq_device", "cuda:0")
        self.min_dimension: int = int(config.get("min_dimension", 16))
        # Token budget for the encoded crop. Defaults to encode_image's 2048 so
        # callers without this key (the legacy CoF config) are unchanged.
        self.max_patches: int = int(config.get("max_patches", 2048))

        self._instance_dict: dict[str, dict[str, Any]] = {}

    def _ensure_vq_model(self):
        return get_vq_model(self.vq_model_path, resolve_vq_device(self.vq_device, "image_zoom_in_tool"))

    def _validate_bbox(self, left: float, top: float, right: float, bottom: float) -> bool:
        if not (left < right and top < bottom):
            return False
        h = bottom - top
        w = right - left
        if h < self.min_dimension or w < self.min_dimension:
            return False
        if max(h, w) / min(h, w) > 100:
            return False
        return True

    def _sanitize_bbox(
        self, bbox_2d: list[float], image_width: int, image_height: int
    ) -> Optional[list[int]]:
        """Clamp the bbox to image bounds, validate, and snap to int coords.

        Returns int [x1, y1, x2, y2] inside the image, with both sides
        >= self.min_dimension, or None if the bbox is invalid.
        """
        left = max(0.0, float(bbox_2d[0]))
        top = max(0.0, float(bbox_2d[1]))
        right = min(float(image_width), float(bbox_2d[2]))
        bottom = min(float(image_height), float(bbox_2d[3]))

        if not self._validate_bbox(left, top, right, bottom):
            return None

        return [floor(left), floor(top), ceil(right), ceil(bottom)]

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())

        create_kwargs = kwargs.get("create_kwargs", {}) or {}
        image_path = create_kwargs.get("image_path")
        # The model emits its bbox in the coordinate space of the image it SAW
        # (the downscaled image encoded into the prompt). `displayed_size` is
        # that image's [W, H]; when present, `image_path` is the ORIGINAL
        # full-res image and we rescale the bbox displayed->original before
        # cropping, so the crop recovers detail the downscaled image lost. When
        # absent, the opened image is treated as both original and displayed
        # (no rescale) — backward compatible with callers that pass only the
        # displayed file (e.g. the legacy CoF pipeline).
        displayed_size = create_kwargs.get("displayed_size")

        entry: dict[str, Any] = {
            "image": None,
            "error": None,
            "image_path": image_path,
            "displayed_size": tuple(displayed_size) if displayed_size else None,
        }
        if not image_path:
            entry["error"] = "tools_kwargs.image_zoom_in_tool.create_kwargs.image_path is missing"
        else:
            try:
                entry["image"] = Image.open(image_path).convert("RGB")
            except Exception as e:
                entry["error"] = f"failed to open image_path={image_path!r}: {e}"

        self._instance_dict[instance_id] = entry
        return instance_id, ToolResponse()

    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        entry = self._instance_dict.get(instance_id)
        if entry is None:
            return (
                ToolResponse(text="Error: tool instance not found."),
                0.0,
                {"success": False},
            )

        if entry["error"]:
            return (
                ToolResponse(text=f"Error: {entry['error']}"),
                0.0,
                {"success": False},
            )

        bbox_2d = parameters.get("bbox_2d")
        if not isinstance(bbox_2d, (list, tuple)) or len(bbox_2d) != 4:
            return (
                ToolResponse(text="Error: bbox_2d must be a list of 4 numbers."),
                0.0,
                {"success": False},
            )
        try:
            bbox_floats = [float(v) for v in bbox_2d]
        except (TypeError, ValueError):
            return (
                ToolResponse(text="Error: bbox_2d entries must be numeric."),
                0.0,
                {"success": False},
            )

        image: Image.Image = entry["image"]  # original full-res when displayed_size is set
        # Rescale the model's bbox from displayed (downscaled) coords to the
        # original image's coords, then crop the original so the zoom recovers
        # real detail instead of upscaling already-downscaled pixels.
        displayed_size = entry.get("displayed_size")
        if displayed_size and tuple(displayed_size) != image.size:
            bbox_floats = _scale_bbox(bbox_floats, displayed_size, image.size)

        sanitized = self._sanitize_bbox(bbox_floats, image.width, image.height)
        if sanitized is None:
            return (
                ToolResponse(
                    text=(
                        f"Error: bbox {bbox_2d} is invalid or has a side smaller "
                        f"than {self.min_dimension}px after clamping to the image."
                    )
                ),
                0.0,
                {"success": False},
            )

        try:
            vq_model = self._ensure_vq_model()
            cropped = image.crop(tuple(sanitized))
            token_str = encode_image(cropped, vq_model, max_patches=self.max_patches)
        except Exception as e:
            logger.warning(f"image_zoom_in_tool encoding failed: {e}")
            return (
                ToolResponse(text=f"Error: failed to encode cropped region: {e}"),
                0.0,
                {"success": False},
            )

        return (
            ToolResponse(text=token_str),
            0.0,
            {"success": True, "bbox": sanitized},
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        entry = self._instance_dict.pop(instance_id, None)
        if entry is not None and entry.get("image") is not None:
            try:
                entry["image"].close()
            except Exception:
                pass
