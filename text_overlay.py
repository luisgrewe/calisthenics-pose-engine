"""
Typography for video overlays.

OpenCV can only draw its built-in Hershey stroke fonts, which are single-weight
vector outlines from the 1980s — they alias badly and look dated no matter how
they are positioned. This module renders text with Pillow using a real system
font, draws it into a rounded translucent pill, and alpha-composites the result
onto the BGR frame.

Only the small badge region is converted between OpenCV and Pillow, so the cost
per frame stays negligible even at 4K.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RGBA = Tuple[int, int, int, int]

# Ordered by preference. The macOS system font is a variable font, so we can
# dial in a real semibold rather than faking it.
_FONT_CANDIDATES: List[str] = [
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/inter/Inter-SemiBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
]


@lru_cache(maxsize=64)
def load_font(size: int, weight: int = 600) -> ImageFont.ImageFont:
    """
    Load the best available system font at `size`, targeting `weight`.

    Cached because Pillow re-parses the font file on every construction, and
    the export loop asks for the same handful of sizes on every frame.
    """
    for path in _FONT_CANDIDATES:
        if not os.path.isfile(path):
            continue
        try:
            font = ImageFont.truetype(path, size)
        except OSError:
            continue
        _apply_weight(font, weight)
        return font
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def _apply_weight(font: ImageFont.FreeTypeFont, weight: int) -> None:
    """
    Set the Weight axis on a variable font.

    `set_variation_by_axes` expects a value for every axis in declaration
    order, so the other axes have to be filled with their defaults — passing
    a single number would silently set Width instead.
    """
    try:
        axes = font.get_variation_axes()
    except OSError:
        return  # static font, nothing to vary

    values = []
    for axis in axes:
        name = axis.get("name", b"")
        if isinstance(name, bytes):
            name = name.decode("utf-8", "ignore")
        if name.strip().lower() == "weight":
            values.append(float(max(axis["minimum"], min(axis["maximum"], weight))))
        else:
            values.append(float(axis["default"]))

    try:
        font.set_variation_by_axes(values)
    except OSError:
        pass


def render_pill(
    text: str,
    font_size: int,
    text_color: RGBA = (255, 255, 255, 255),
    pill_color: RGBA = (0, 0, 0, 130),
    dot_color: Optional[RGBA] = None,
    weight: int = 600,
    pad_x: Optional[int] = None,
    pad_y: Optional[int] = None,
    min_text_width: int = 0,
) -> np.ndarray:
    """
    Render `text` into a rounded translucent pill and return it as RGBA.

    `min_text_width` reserves horizontal space so a counter does not make the
    pill jump around as digits are added.
    """
    font = load_font(font_size, weight)

    pad_x = pad_x if pad_x is not None else int(font_size * 0.75)
    pad_y = pad_y if pad_y is not None else int(font_size * 0.42)
    dot_r = int(font_size * 0.16)
    dot_gap = int(font_size * 0.45) if dot_color else 0
    dot_space = (dot_r * 2 + dot_gap) if dot_color else 0

    # Measure against the font's ascender/descender rather than the glyph
    # bounding box, so the baseline does not shift between "1.0s" and "12.4s".
    ascent, descent = font.getmetrics()
    text_w = int(font.getlength(text))
    text_w = max(text_w, min_text_width)
    text_h = ascent + descent

    w = text_w + dot_space + pad_x * 2
    h = text_h + pad_y * 2

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([(0, 0), (w - 1, h - 1)], radius=h // 2, fill=pill_color)

    x = pad_x
    if dot_color:
        cy = h // 2
        draw.ellipse(
            [(x, cy - dot_r), (x + dot_r * 2, cy + dot_r)],
            fill=dot_color,
        )
        x += dot_r * 2 + dot_gap

    draw.text((x, pad_y), text, font=font, fill=text_color)
    return np.array(img)


def blend(canvas_bgr: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    """Alpha-composite an RGBA patch onto a BGR frame, in place."""
    ch, cw = canvas_bgr.shape[:2]
    ph, pw = rgba.shape[:2]

    # Clip the patch against the frame edges
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(cw, x + pw), min(ch, y + ph)
    if x0 >= x1 or y0 >= y1:
        return

    patch = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    fg_bgr = patch[:, :, 2::-1].astype(np.float32)

    roi = canvas_bgr[y0:y1, x0:x1].astype(np.float32)
    canvas_bgr[y0:y1, x0:x1] = (fg_bgr * alpha + roi * (1.0 - alpha)).astype(np.uint8)
