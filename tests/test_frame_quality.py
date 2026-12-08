"""Synthetic capture-quality checks; no live camera images are used."""
from dataclasses import FrozenInstanceError
from unittest.mock import Mock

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
    assert result.preview_blank_panes == result.blank_panes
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


def test_more_than_one_percent_detail_is_not_skipped_before_inference():
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[100:105, :] = 12  # 1.39% visible detail, still otherwise black.
    result = analyze_black_panes(frame)
    assert not result.all_blank
    assert result.preview_blank_panes == (0,)


@pytest.mark.parametrize('visible_pixels,strict,preview', [
    (100, True, True), (101, False, True), (200, False, True),
    (283, False, True), (300, False, True), (301, False, False),
])
def test_preview_label_tolerance_keeps_strict_inference_boundary(visible_pixels, strict, preview):
    frame = np.zeros((100, 100, 3), np.uint8)
    frame.reshape(-1, 3)[:visible_pixels] = 220
    result = analyze_black_panes(frame, diagnostics=True)
    assert result.all_blank is strict
    assert result.blank_panes == ((0,) if strict else ())
    assert result.preview_blank_panes == ((0,) if preview else ())
    assert result.pane_stats[0].native_black_percent == pytest.approx(100 - visible_pixels / 100)


def test_preview_threshold_applies_to_each_pane_without_making_whole_capture_skippable():
    frame = np.zeros((200, 200, 3), np.uint8)
    # Native black percentages are100,98,97,96 in row-major order.
    frame[:2, 100:] = 220
    frame[100:103, :100] = 220
    frame[100:104, 100:] = 220
    result = analyze_black_panes(frame, 2, 2)
    assert result.blank_panes == (0,)
    assert result.preview_blank_panes == (0, 1, 2)
    assert not result.all_blank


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
    result = analyze_black_panes(frame)
    assert not result.all_blank
    assert result.preview_blank_panes == ()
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


def test_diagnostics_are_opt_in_without_extra_default_sample_statistics(monkeypatch):
    frame = np.full((360, 640, 3), 16, np.uint8)
    counts = Mock(wraps=np.count_nonzero)
    monkeypatch.setattr(frame_quality.np, 'count_nonzero', counts)
    monkeypatch.setattr(frame_quality.np, 'mean',
                        Mock(side_effect=AssertionError('default analysis must not calculate diagnostic mean')))
    result = analyze_black_panes(frame)
    assert result.pane_stats == ()
    assert result.blank_panes == ()
    assert counts.call_count == 1  # Only the existing <=3 classification sample.


def test_uniform_16_diagnostics_explain_intensity_cutoff_without_native_scan(monkeypatch):
    frame = np.full((360, 640, 3), 16, np.uint8)
    monkeypatch.setattr(frame_quality.cv2, 'inRange',
                        Mock(side_effect=AssertionError('diagnostics must not add a native scan')))
    ordinary = analyze_black_panes(frame)
    result = analyze_black_panes(frame, diagnostics=True)
    assert result.blank_panes == ordinary.blank_panes == ()
    assert result.preview_blank_panes == ordinary.preview_blank_panes == ()
    assert result.pane_count == ordinary.pane_count == 1
    stats, = result.pane_stats
    assert stats.pane == 0
    assert stats.sample_black_percent == 0
    assert stats.sample_le16_percent == stats.sample_le32_percent == 100
    assert stats.sample_mean_peak == 16
    assert stats.native_black_percent is None
    with pytest.raises(FrozenInstanceError):
        stats.pane = 1


def test_border_alias_now_reaches_native_check_without_extra_diagnostic_scans(monkeypatch):
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[[0, 10], :] = 255
    # Two thin rows are <1% of native pixels, but >5% of the strided sample.
    assert float((frame.max(axis=2) <= 3).mean()) > .99
    masks = Mock(wraps=cv2.inRange)
    counts = Mock(wraps=cv2.countNonZero)
    monkeypatch.setattr(frame_quality.cv2, 'inRange', masks)
    monkeypatch.setattr(frame_quality.cv2, 'countNonZero', counts)
    ordinary = analyze_black_panes(frame)
    result = analyze_black_panes(frame, diagnostics=True)
    assert result.blank_panes == ordinary.blank_panes == (0,)
    assert result.preview_blank_panes == ordinary.preview_blank_panes == (0,)
    assert result.all_blank
    assert masks.call_count == counts.call_count == 2  # Once per analysis, for both thresholds.
    stats, = result.pane_stats
    assert stats.sample_black_percent == pytest.approx(100 * 34 / 36)
    assert stats.sample_le16_percent == stats.sample_le32_percent == stats.sample_black_percent
    assert stats.sample_mean_peak == pytest.approx(255 * 2 / 36)
    assert stats.native_black_percent == pytest.approx(100 * 358 / 360)


def test_sample_prefilter_still_skips_native_work_below_90_percent(monkeypatch):
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[[0, 10, 20, 30], :] = 255
    monkeypatch.setattr(frame_quality.cv2, 'inRange',
                        Mock(side_effect=AssertionError('sample gate should avoid this native scan')))
    result = analyze_black_panes(frame, diagnostics=True)
    assert result.blank_panes == result.preview_blank_panes == ()
    assert result.pane_stats[0].sample_black_percent == pytest.approx(100 * 32 / 36)
    assert result.pane_stats[0].native_black_percent is None


def test_diagnostics_reuse_native_verification_and_report_exact_fraction(monkeypatch):
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[30:33, 10:60] = 220
    masks = Mock(wraps=cv2.inRange)
    counts = Mock(wraps=cv2.countNonZero)
    monkeypatch.setattr(frame_quality.cv2, 'inRange', masks)
    monkeypatch.setattr(frame_quality.cv2, 'countNonZero', counts)
    result = analyze_black_panes(frame, diagnostics=True)
    assert result.all_blank
    assert masks.call_count == counts.call_count == 1
    stats, = result.pane_stats
    assert stats.native_black_percent == pytest.approx(100 * (360 * 640 - 150) / (360 * 640))


def test_diagnostic_panes_are_row_major_and_native_fast_path_is_reused(monkeypatch):
    frame = np.empty((120, 160, 3), np.uint8)
    frame[:60, :80], frame[:60, 80:] = 0, 16
    frame[60:, :80], frame[60:, 80:] = 32, 64
    monkeypatch.setattr(frame_quality.cv2, 'inRange',
                        Mock(side_effect=AssertionError('native maximum already proves the only blank pane')))
    result = analyze_black_panes(frame, 2, 2, diagnostics=True)
    assert result.blank_panes == (0,)
    assert tuple(stats.pane for stats in result.pane_stats) == (0, 1, 2, 3)
    assert tuple(stats.sample_mean_peak for stats in result.pane_stats) == (0, 16, 32, 64)
    assert tuple(stats.sample_le16_percent for stats in result.pane_stats) == (100, 100, 0, 0)
    assert tuple(stats.sample_le32_percent for stats in result.pane_stats) == (100, 100, 100, 0)
    assert tuple(stats.native_black_percent for stats in result.pane_stats) == (100, None, None, None)


@pytest.mark.parametrize('rows, columns', [(0, 1), (1, 0), (-1, 1), (1.5, 1), (True, 1), (4, 1), (1, 5)])
def test_invalid_grid_is_rejected(rows, columns):
    with pytest.raises(ValueError):
        analyze_black_panes(np.zeros((3, 4, 3), np.uint8), rows, columns)


@pytest.mark.parametrize('frame', [None, np.zeros((3, 4), np.uint8), np.zeros((3, 4, 4), np.uint8),
                                 np.zeros((3, 4, 3), np.float32), np.zeros((0, 4, 3), np.uint8)])
def test_invalid_frames_are_rejected(frame):
    with pytest.raises(ValueError):
        analyze_black_panes(frame)
