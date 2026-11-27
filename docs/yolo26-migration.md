# YOLO26 deployment

YOLO26 detection weights use the existing Ultralytics adapter. Inference still
runs once over the full frame; pane-local trajectory tracking happens afterward.
The adapter retains the configured confidence gate, person-only filtering, model
weight, and all accepted person boxes needed for independent pane tracking.

Use Ultralytics **8.4.0 or newer** and the detection checkpoint `yolo26m.pt`.
Do not use the `-seg`, `-pose`, `-cls`, or `-obb` variants for this application.
See the official [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/)
and [v8.4.0 assets release](https://github.com/ultralytics/assets/releases/tag/v8.4.0).

## Configuration

For a medium-to-medium migration from YOLO11, disable the existing model entry
and enable:

```yaml
models:
  yolo26m:
    type: ultralytics
    name: yolo26m.pt
    enabled: true
    confidence_threshold: 0.65
    weight: 5
    color: [50, 205, 50]
```

Keep the existing tracking and ensemble settings for the initial comparison.
Avoid enabling both medium models unless the added inference cost is intended.
YOLO26 confidence scores are not calibrated to match YOLO11, so retaining 0.65
is a controlled starting point rather than proof of equal sensitivity. Verify
real-person recall and recurring false positives during UAT before retuning it.

## Validation before switching production

1. Save the current configuration and retain the YOLO11 checkpoint for rollback.
2. Place the official YOLO26 checkpoint on the device before restarting, so
   startup does not depend on a download.
3. Run a brief offline CUDA smoke test using a generated blank image and an
   explicitly supplied offline sample. Confirm output tensors are on CUDA and
   that the installed Ultralytics version can load this exact checkpoint.
4. Switch the model configuration, restart, and inspect processing logs for the
   expected model name, active model count, confidence threshold, and frame
   timings. Resolve model-loading failures before declaring success.
5. Roll back by disabling YOLO26, re-enabling the previous model entry, and
   restarting. No tracking algorithm change is required for either direction.

Do not upgrade the Jetson's PyTorch/CUDA stack as part of a weights-only switch.
Check installed versions first; an already compatible Ultralytics installation
needs no package upgrade.

## Offline comparison recorded November 27, 2026

The existing Jetson environment reported Ultralytics 8.4.120, Torch 2.13.0, and
Torchvision 0.28.0. The local RTX 4090 environment used Ultralytics 8.4.161 and
Torch 2.14.0. Both are above the YOLO26 release version; testing the exact
checkpoint on the Jetson is necessary in addition to checking version numbers.

The exact official `yolo26m.pt` checkpoint passed a brief offline CUDA smoke test
on that Jetson using its existing environment. Model parameters and result
tensors were on `cuda:0`. A blank frame yielded no people; the public bus image
yielded four person boxes at confidences 0.9556, 0.9528, 0.9346, and 0.8723.
Second-call end-to-end times were 159.41 ms and 165.95 ms respectively while the
production service was also running; these are not isolated benchmarks. The
pre-existing PyTorch compute-capability warning for Orin 8.7 was emitted, but
these CUDA calls completed. No model configuration or service restart was part
of that smoke test.

Local inference used a 0.65 confidence threshold and the default 640-pixel input
size. Each fixture was warmed up three times and timed six times on a shared
GPU. The 4×4 fixture is a 3840×2160 composite made from the same public Ultralytics
bus photograph repeated in each pane. It is not private camera footage.

| Fixture | YOLO11m median | YOLO26m median | YOLO11m accepted person boxes | YOLO26m accepted person boxes |
|---|---:|---:|---:|---:|
| Generated blank frame | 9.04 ms | 8.96 ms | 0 | 0 |
| Public bus photograph | 10.37 ms | 10.16 ms | 4 | 4 |
| Public photograph tiled 4×4 | 11.20 ms | 10.57 ms | 16 | 45 |

These are compatibility and illustrative sample results, **not** a representative
accuracy evaluation or a Jetson FPS prediction. Counting more boxes alone does
not establish improved precision or recall. Application overhead and different
hardware affect production throughput.

Focused tests verify that YOLO26 configuration selects the proper adapter and
that a full-frame call excludes below-threshold and non-person predictions while
retaining multiple accepted people:

```bash
python -m pytest tests/test_yolo26.py tests/test_n_models.py -q
```
