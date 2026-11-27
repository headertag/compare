"""YOLO26 uses the existing full-frame, hard-confidence-gated detector."""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from model_loader import UltralyticsDetector, create_detector


@pytest.mark.parametrize("key,config", [
    ("person", {"type": "ultralytics", "name": "yolo26m.pt"}),
    ("person", {"type": "yolo26", "name": "custom.pt"}),
    ("yolo26m", {}),
    ("person", {"name": "yolo26m.pt"}),
])
def test_yolo26_factory_uses_ultralytics(key, config):
    with patch("ultralytics.YOLO") as model:
        detector = create_detector(key, config, torch.device("cpu"))
        assert isinstance(detector, UltralyticsDetector)
        model.assert_called_once_with(config.get("name", key))


def test_yolo26_single_full_frame_call_preserves_confidence_gate():
    def box(confidence, class_id):
        item = MagicMock()
        item.conf = torch.tensor([confidence])
        item.cls = torch.tensor([class_id])
        item.xyxy = torch.tensor([[20., 30., 80., 150.]])
        return item

    result = MagicMock()
    result.names = {0: "person", 2: "car"}
    result.boxes = [box(.64, 0), box(.8, 0), box(.95, 2), box(.9, 0)]
    # Constructor is patched only; the real application adapter runs below.
    with patch("ultralytics.YOLO") as model:
        model.return_value.return_value = [result]
        detector = create_detector("yolo26m", {
            "type": "ultralytics", "name": "yolo26m.pt",
            "confidence_threshold": .65, "weight": 5,
        }, torch.device("cpu"))
        detector.collect_all = True
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        scores, boxes = [], []
        detector.run(image, scores, boxes)
        model.return_value.assert_called_once_with(image, device="cpu", conf=.65, verbose=False)
        assert scores == pytest.approx([4., 4.5])
        assert len(boxes) == 2
        assert all(model_key == "yolo26m" for _, model_key in boxes)
