"""Benchmark the pre-inference guard with synthetic 16:9, 4x4 camera walls."""
import argparse
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frame_quality import analyze_black_panes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--diagnostics', action='store_true', help='Include debug sample statistics')
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('--iterations must be positive')
    print('Synthetic 4x4 panes; wall time in milliseconds (no inference included)')
    print('size       scenario           median     p95')
    rng = np.random.default_rng(11)
    for width in (1280, 1920, 2560, 3840):
        height = width * 9 // 16
        ordinary = rng.integers(4, 80, (height, width, 3), dtype=np.uint8)
        one_blank = ordinary.copy()
        one_blank[2 * height // 4:3 * height // 4, 2 * width // 4:3 * width // 4] = 0
        four_blank = ordinary.copy()
        four_blank[3 * height // 4:] = 0
        all_blank = np.zeros_like(ordinary)
        four_labels = four_blank.copy()
        all_labels = all_blank.copy()
        for row in range(4):
            for column in range(4):
                top, left = row * height // 4 + 4, column * width // 4 + 10
                all_labels[top:top + 3, left:left + 50] = 220
                if row == 3:
                    four_labels[top:top + 3, left:left + 50] = 220
        for name, frame in [('ordinary', ordinary), ('one blank', one_blank),
                            ('four blank', four_blank), ('four + labels', four_labels),
                            ('all blank', all_blank), ('all + labels', all_labels)]:
            for _ in range(10):
                analyze_black_panes(frame, 4, 4, diagnostics=args.diagnostics)
            samples = []
            for _ in range(args.iterations):
                began = time.perf_counter_ns()
                analyze_black_panes(frame, 4, 4, diagnostics=args.diagnostics)
                samples.append((time.perf_counter_ns() - began) / 1_000_000)
            print(f'{width}x{height:<4}  {name:<16}  {statistics.median(samples):7.3f}  {np.percentile(samples, 95):7.3f}')


if __name__ == '__main__':
    main()
