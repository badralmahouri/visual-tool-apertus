"""CPU unit test for data_prep/teacher_tools.py (no GPU, no IBQ, no server).

Run: python data_prep/test_teacher_tools.py
Proves the geometry layer (Stage 1/3 of the pipeline) before the harness stacks on it.
"""

import sys

from PIL import Image

import teacher_tools as tt


def _patches(img, ds=16):
    w, h = img.size
    assert w % ds == 0 and h % ds == 0, f"dims not divisible by {ds}: {img.size}"
    return (w // ds) * (h // ds)


def test_scale_bbox_roundtrip():
    disp, orig = (320, 240), (1600, 1200)  # 5x
    b_disp = [40, 30, 120, 90]
    b_orig = tt._scale_bbox(b_disp, disp, orig)
    assert b_orig == [200, 150, 600, 450], b_orig
    back = tt._scale_bbox(b_orig, orig, disp)
    assert [round(v) for v in back] == b_disp, back


def test_sanitize_bbox():
    assert tt._sanitize_bbox([10, 10, 200, 200], 320, 240) == [10, 10, 200, 200]
    assert tt._sanitize_bbox([-5, -5, 50, 50], 320, 240) == [0, 0, 50, 50]   # clamp
    assert tt._sanitize_bbox([10, 10, 20, 12], 320, 240) is None             # <16px side
    assert tt._sanitize_bbox([100, 100, 50, 50], 320, 240) is None           # inverted


def test_downscale_main():
    img = Image.new("RGB", (1600, 1200), "white")
    shown, meta = tt.downscale_main(img, max_patches=2048)
    assert meta["original_size"] == [1600, 1200]
    assert meta["displayed_size"] == list(shown.size)
    assert _patches(shown) <= 2048, _patches(shown)


def test_zoom_in_crops_original():
    original = Image.new("RGB", (1600, 1200), "white")
    # paint a 60x60 red square at original (800,600)-(860,660)
    for x in range(800, 860):
        for y in range(600, 660):
            original.putpixel((x, y), (255, 0, 0))
    displayed, m = tt.downscale_main(original, max_patches=2048)
    dW, dH = displayed.size
    # bbox in DISPLAYED space around the square (scale 1600->dW)
    sx = dW / 1600
    sy = dH / 1200
    bbox_disp = [790 * sx, 590 * sy, 870 * sx, 670 * sy]
    shown, meta = tt.zoom_in(original, bbox_disp, (dW, dH), max_patches=512)
    # the rescaled-original bbox should land back near (790,590,870,670)
    bo = meta["bbox_original"]
    assert abs(bo[0] - 790) <= 8 and abs(bo[2] - 870) <= 8, bo
    assert _patches(shown) <= 512, _patches(shown)
    # crop should actually contain red pixels (target landed)
    assert original.crop(tuple(bo)).getextrema()[0][1] == 255  # red channel hits 255


def test_zoom_invalid_bbox_raises():
    original = Image.new("RGB", (800, 600), "white")
    try:
        tt.zoom_in(original, [10, 10, 12, 12], (800, 600))  # <16px
        assert False, "expected ToolError"
    except tt.ToolError:
        pass


def test_draw_lines():
    img = Image.new("RGB", (800, 600), "white")
    shown, meta = tt.draw_lines(img, [[10, 10], [700, 500]], color="red", width=4, max_patches=1024)
    assert meta["points"] == [[10, 10], [700, 500]]
    assert _patches(shown) <= 1024
    try:
        tt.draw_lines(img, [[10, 10]])  # <2 points
        assert False, "expected ToolError"
    except tt.ToolError:
        pass


def test_rotate_flip():
    img = Image.new("RGB", (800, 600), "white")
    shown, meta = tt.rotate_flip(img, "rotate_90", max_patches=1024)
    assert meta["operations"] == ["rotate_90"]
    assert _patches(shown) <= 1024
    # multi-op + flip
    shown2, meta2 = tt.rotate_flip(img, ["flip_horizontal", "rotate_180"])
    assert meta2["operations"] == ["flip_horizontal", "rotate_180"]
    try:
        tt.rotate_flip(img, "rotate_999")
        assert False, "expected ToolError"
    except tt.ToolError:
        pass


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  PASS {t.__name__}")
    print(f"\nAll {len(tests)} teacher_tools tests PASSED")


if __name__ == "__main__":
    sys.exit(main())
