"""wmviz/compose.py — PIL/numpy post-processing, and the video of the composed frames (no bpy)."""

import numpy as np
import pytest

import wmviz.render
from wmviz.compose import hstack, hud, label, pip, split, to_rgb, upscale, vstack
from wmviz.render import write_mp4


def _img(h, w, v):
    return np.full((h, w, 3), v, dtype=np.uint8)


def test_to_rgb_drops_alpha_and_promotes_grey():
    assert to_rgb(np.zeros((4, 5, 4), np.uint8)).shape == (4, 5, 3)
    assert to_rgb(np.zeros((4, 5), np.uint8)).shape == (4, 5, 3)


def test_hstack_pads_and_gaps():
    out = hstack([_img(10, 4, 1), _img(6, 3, 2)], gap=2, gap_color=(9, 9, 9))
    assert out.shape == (10, 9, 3)
    assert (out[:, 4:6] == 9).all() and (out[:6, 6:] == 2).all() and (out[6:, 6:] == 9).all()


def test_vstack_shape():
    assert vstack([_img(3, 4, 1), _img(2, 4, 2)], gap=1).shape == (6, 4, 3)


def test_label_adds_a_bar_with_text():
    out = label(_img(10, 40, 0), "step 12", height=12)
    assert out.shape == (22, 40, 3)
    assert out[:12].max() > 100 and (out[12:] == 0).all()  # text pixels in the bar, image untouched


def test_hud_draws_in_a_corner_only():
    base = _img(60, 120, 0)
    out = hud(base, ["step 3/10", "return 0.0"], corner="tl")
    assert out.shape == base.shape and out[:30, :60].max() > 0
    assert (out[:, 150:] == 0).all() and (out[62:, :] == 0).all()  # box stays in the top-left


def test_upscale_nearest():
    out = upscale(_img(2, 2, 7), (8, 4))
    assert out.shape == (4, 8, 3) and (out == 7).all()


def test_pip_places_insets_in_the_corner():
    base = _img(100, 200, 0)
    out = pip(
        base,
        [(_img(8, 8, 200), "real"), (_img(8, 8, 100), "dream")],
        corner="tr",
        frac=0.2,
        border=(255, 0, 0),
    )
    assert out.shape == base.shape
    assert out[:40, 100:].max() == 255 and (out[60:, :100] == 0).all()
    assert (out[:, :, 0] == 255).sum() > (out[:, :, 1] == 255).sum()  # red border pixels present


def test_split_upscales_right_and_colours_divider():
    out = split(_img(60, 90, 1), _img(6, 6, 2), divider=(0, 0, 255), divider_px=4)
    assert out.shape == (60, 90 + 4 + 60, 3)
    assert (out[:, 90:94] == (0, 0, 255)).all() and (out[:, 94:] == 2).all()


def test_split_is_an_even_number_of_pixels_wide():
    for left_w, divider_px, right_w in ((100, 6, 48), (100, 5, 48), (101, 6, 64)):
        out = split(_img(100, left_w, 1), _img(64, right_w, 2), divider_px=divider_px)
        assert out.shape[1] % 2 == 0
        assert abs(out.shape[1] - (left_w + divider_px + right_w * 100 / 64)) <= 1.5
        assert (out[:, -1] == 2).all()  # the right picture fills the added column


def test_pip_border_px_zero_keeps_inset_pixels():
    inset = np.full((8, 8, 3), 200, dtype=np.uint8)
    out = pip(_img(100, 200, 0), [(inset, "r")], corner="tr", frac=0.2, border_px=0)
    assert (
        out == 200
    ).any()  # inset pixel value survives instead of being erased to the border colour


def test_to_rgb_scales_float_01_range():
    out = to_rgb(np.full((4, 4, 3), 0.9, dtype=np.float64))
    assert out.dtype == np.uint8
    assert out[0, 0, 0] in (229, 230)  # 0.9 * 255, not clipped-then-cast to 0


def test_label_offset_scales_with_font_size():
    for height in (12, 40):
        out = label(_img(10, 60, 0), "g", height=height)
        bar = out[:height]
        assert bar.max() > 100  # text renders inside the bar
        assert (out[height:] == 0).all()  # image below untouched
        if height == 40:
            ink_rows = np.where((bar > 100).any(axis=(1, 2)))[0]
            assert (
                ink_rows.min() >= 1 and ink_rows.max() <= height - 2
            )  # background row above and below


def test_upscale_and_hud_return_writeable_arrays():
    assert upscale(_img(2, 2, 5), (4, 4)).flags.writeable
    assert hud(_img(20, 20, 0), ["x"]).flags.writeable


def test_a_failed_video_keeps_the_earlier_one(tmp_path, monkeypatch):
    out = write_mp4(iter([_img(16, 16, 9)] * 3), tmp_path / "x.mp4", fps=1)
    before = out.read_bytes()

    def stops_early():
        yield _img(16, 16, 1)
        raise OSError("no frame")

    with pytest.raises(OSError, match="no frame"):
        write_mp4(stops_early(), out, fps=1)
    with pytest.raises(RuntimeError, match="no video"):
        write_mp4(iter([]), out, fps=1)
    monkeypatch.setattr(wmviz.render, "count_frames_and_secs", lambda _: (2, 2.0))
    with pytest.raises(RuntimeError, match="2 of 3 frames"):
        write_mp4(iter([_img(16, 16, 1)] * 3), out, fps=1)
    assert out.read_bytes() == before and list(tmp_path.iterdir()) == [out]


def test_a_video_leaves_every_other_file_beside_it_alone(tmp_path):
    other = write_mp4(iter([_img(16, 16, 9)] * 3), tmp_path / "demo.tmp.mp4", fps=1)
    before = other.read_bytes()
    out = write_mp4(iter([_img(16, 16, 1)] * 2), tmp_path / "demo.mp4", fps=1)
    assert other.read_bytes() == before
    with pytest.raises(RuntimeError):
        write_mp4(iter([]), out, fps=1)
    assert other.read_bytes() == before and sorted(tmp_path.iterdir()) == [out, other]
