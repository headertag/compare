"""Conservative, pane-local checks for unusable black capture frames.

This detects almost empty pixels, not frozen cameras or generally dark scenes.
Raw uint8 BGR frames must be checked before annotations add nonblack pixels.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BlackPaneStats:
    pane: int
    sample_black_percent: float
    sample_le16_percent: float
    sample_le32_percent: float
    sample_mean_peak: float
    native_black_percent: float | None


@dataclass(frozen=True)
class BlackPaneAnalysis:
    blank_panes: tuple[int, ...]
    pane_count: int
    pane_stats: tuple[BlackPaneStats, ...] = ()

    @property
    def all_blank(self) -> bool:
        return len(self.blank_panes) == self.pane_count


def analyze_black_panes(frame: np.ndarray, rows: int = 1, columns: int = 1, *,
                        diagnostics: bool = False) -> BlackPaneAnalysis:
    """Find panes with >=99% of native pixels at or below 3 in every channel.

    Ordinary panes only require a strided view of at most 64 x 36 pixels.
    A deliberately looser 95% sample prefilter tolerates sampling variation
    around small NVR labels; candidates must still pass the exact native-pixel
    99% check. Sampling can miss a blank pane, but cannot cause a pane containing
    more than 1% nonblack pixels to be classified as blank.

    Optional numeric diagnostics reuse these samples and any native verification
    already required for classification. They never add a native-pixel scan.
    """
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError('Frame quality requires a uint8 BGR image')
    height, width = frame.shape[:2]
    for name, value, limit in [('rows', rows, height), ('columns', columns, width)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 1 <= value <= limit:
            raise ValueError(f'Frame quality {name} must be a positive integer no larger than the image dimension')
    rows, columns = int(rows), int(columns)
    blank = []
    stats = [] if diagnostics else None
    for row in range(rows):
        top, bottom = row * height // rows, (row + 1) * height // rows
        for column in range(columns):
            left, right = column * width // columns, (column + 1) * width // columns
            pane = frame[top:bottom, left:right]
            step_y = (bottom - top + 35) // 36
            step_x = (right - left + 63) // 64
            sample = pane[::step_y, ::step_x]
            # Pairwise ufuncs avoid the higher overhead of a channel-axis
            # reduction on a strided view; only sample-sized masks are made.
            sample_peak = np.maximum(np.maximum(sample[..., 0], sample[..., 1]), sample[..., 2])
            sample_mask = sample_peak <= 3
            sampled_black = np.count_nonzero(sample_mask)
            native_black = None
            pane_id = row * columns + column
            if sampled_black * 100 >= sample_mask.size * 95:
                # A native maximum proves every pixel is near-black without
                # allocating a pane-sized mask. If the sample already shows any
                # nonblack pixel, this fast path cannot succeed: go straight to
                # the ratio check for sparse labels instead.
                if sampled_black == sample_mask.size and pane.max() <= 3:
                    native_black = pane.shape[0] * pane.shape[1]
                    blank.append(pane_id)
                else:
                    # This native-resolution verification prevents strided
                    # sampling from hiding narrow detail between sample positions.
                    mask = cv2.inRange(pane, (0, 0, 0), (3, 3, 3))
                    native_black = cv2.countNonZero(mask)
                    if native_black * 100 >= mask.size * 99:
                        blank.append(pane_id)
            if diagnostics:
                stats.append(BlackPaneStats(
                    pane=pane_id,
                    sample_black_percent=100.0 * sampled_black / sample_mask.size,
                    sample_le16_percent=100.0 * np.count_nonzero(sample_peak <= 16) / sample_peak.size,
                    sample_le32_percent=100.0 * np.count_nonzero(sample_peak <= 32) / sample_peak.size,
                    sample_mean_peak=float(np.mean(sample_peak)),
                    native_black_percent=(None if native_black is None else
                                          100.0 * native_black / (pane.shape[0] * pane.shape[1]))))
    return BlackPaneAnalysis(tuple(blank), int(rows * columns), tuple(stats) if diagnostics else ())
