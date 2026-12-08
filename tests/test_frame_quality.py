"""Synthetic capture-quality checks; no live camera images are used."""
from dataclasses import FrozenInstanceError

import cv2
import numpy as np
import pytest

import frame_quality
from frame_quality import analyze_black_panes


def test_all_black_and_sparse_nvr_labels_are_blank():
    frame = np.full((720, 1280, 3), 3, np.uint8)
    for row in range(4):
        for column in range(4):
            # 150 / 57,600 pixels: small date/camera labels may remain visible.
            frame[row * 180 + 4:row * 180 + 7, column * 320 + 10:column * 320 + 60] = 220
    result = analyze_black_panes(frame, 4, 4)
    assert result.blank_panes == tuple(range(16))
    assert result.all_blank
    assert result.pane_count == 16
    with pytest.raises(FrozenInstanceError):
        result.blank_panes = ()


def test_fully_near_black_panes_need_no_native_masks(monkeypatch):
    def unexpected_mask(*args):
        pytest.fail('Fully near-black panes must not allocate native masks')

    monkeypatch.setattr(frame_quality.cv2, 'inRange', unexpected_mask)
    frame = np.full((1080, 1920, 3), 3, np.uint8)
    assert analyze_black_panes(frame, 4, 4).all_blank
    frame[:3 * 1080 // 4] = 20
    assert analyze_black_panes(frame, 4, 4).blank_panes == (12, 13, 14, 15)


def test_small_labels_still_receive_native_ratio_verification(monkeypatch):
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[30:33, 10:60] = 220
    calls = []
    native_in_range = cv2.inRange

    def verify(pane, lower, upper):
        calls.append(pane.shape)
        return native_in_range(pane, lower, upper)

    monkeypatch.setattr(frame_quality.cv2, 'inRange', verify)
    assert analyze_black_panes(frame).all_blank
    assert calls == [(360, 640, 3)]


def test_independently_blank_pane_uses_native_grid_boundaries():
    frame = np.full((109, 193, 3), 20, np.uint8)
    frame[2 * 109 // 3:109, 2 * 193 // 4:3 * 193 // 4] = 0
    original = frame.copy()
    result = analyze_black_panes(frame, 3, 4)
    assert result.blank_panes == (10,)
    assert not result.all_blank
    np.testing.assert_array_equal(frame, original)


def test_dark_textured_night_and_a_single_nonblack_color_channel_are_retained():
    rng = np.random.default_rng(42)
    night = rng.integers(4, 14, (360, 640, 3), dtype=np.uint8)
    assert analyze_black_panes(night, 4, 4).blank_panes == ()
    blue_only = np.zeros_like(night)
    blue_only[..., 0] = 4
    assert not analyze_black_panes(blue_only).all_blank


def test_more_than_one_percent_visible_detail_is_retained():
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[100:105, :] = 12  # 1.39% visible detail, still otherwise black.
    assert not analyze_black_panes(frame).all_blank


def test_exact_native_99_percent_boundary():
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[50, :] = 255
    assert analyze_black_panes(frame).all_blank
    frame[51, 51] = 4
    assert not analyze_black_panes(frame).all_blank


def test_numpy_grid_integers_do_not_overflow_pane_indices():
    result = analyze_black_panes(np.zeros((16, 16, 3), np.uint8), np.int8(16), np.int8(16))
    assert result.blank_panes == tuple(range(256))
    assert result.pane_count == 256
    assert result.all_blank


def test_native_verification_rejects_detail_between_every_sample(monkeypatch):
    frame = np.full((360, 640, 3), 35, np.uint8)
    frame[::10, ::10] = 0  # Every one of the 64x36 samples is black.
    calls = []
    native_in_range = cv2.inRange

    def verify(pane, lower, upper):
        calls.append(pane.shape)
        return native_in_range(pane, lower, upper)

    monkeypatch.setattr(frame_quality.cv2, 'inRange', verify)
    assert not analyze_black_panes(frame).all_blank
    assert calls == [(360, 640, 3)]


def test_ordinary_frames_only_use_small_strided_views(monkeypatch):
    frame = np.full((1440, 2560, 3), 20, np.uint8)
    shapes = []
    native_maximum = np.maximum

    def small_maximum(first, second, *args, **kwargs):
        assert np.shares_memory(second, frame)
        assert first.shape[0] <= 36 and first.shape[1] <= 64
        assert second.shape == first.shape
        shapes.append(first.shape)
        return native_maximum(first, second, *args, **kwargs)

    def unexpected_native_check(*args):
        pytest.fail('An ordinary frame must not need native-pixel masks')

    monkeypatch.setattr(frame_quality.np, 'maximum', small_maximum)
    monkeypatch.setattr(frame_quality.cv2, 'inRange', unexpected_native_check)
    assert analyze_black_panes(frame, 4, 4).blank_panes == ()
    assert len(shapes) == 32


@pytest.mark.parametrize('rows, columns', [(0, 1), (1, 0), (-1, 1), (1.5, 1), (True, 1), (4, 1), (1, 5)])
def test_invalid_grid_is_rejected(rows, columns):
    with pytest.raises(ValueError):
        analyze_black_panes(np.zeros((3, 4, 3), np.uint8), rows, columns)


@pytest.mark.parametrize('frame', [None, np.zeros((3, 4), np.uint8), np.zeros((3, 4, 4), np.uint8),
                                 np.zeros((3, 4, 3), np.float32), np.zeros((0, 4, 3), np.uint8)])
def test_invalid_frames_are_rejected(frame):
    with pytest.raises(ValueError):
        analyze_black_panes(frame)
