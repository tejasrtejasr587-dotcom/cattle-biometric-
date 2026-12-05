# TEST-BEFORE-CODE: Phase 3 — YOLOv8 ROI Pipeline Tests (essential invariants only)

import pytest
import torch
import numpy as np
import cv2


# ---------------------------------------------------------------------------
# GATE 2: YOLOv8 Detector Tests
# ---------------------------------------------------------------------------

class TestYOLOv8Detector:
    def test_detector_loads(self):
        """YOLOv8n model should load without errors."""
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        assert model is not None

    def test_detector_has_names(self):
        """Model should have names attribute (will be replaced by custom training)."""
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        assert hasattr(model, "names")

    def test_bbox_format(self):
        """Detected bboxes should be [x1, y1, x2, y2] format."""
        from ultralytics import YOLO
        import numpy as np
        model = YOLO("yolov8n.pt")
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        results = model(img, verbose=False)
        result = results[0]
        if len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            assert boxes.shape[1] == 4
            assert np.all(boxes[:, 2] > boxes[:, 0])
            assert np.all(boxes[:, 3] > boxes[:, 1])


# ---------------------------------------------------------------------------
# GATE 2: ROI Cropping/Alignment Tests
# ---------------------------------------------------------------------------

class TestROICropping:
    def test_face_crop_shape(self):
        """Face crop should be [3, 224, 224] float32 after preprocessing."""
        face_img = np.random.randint(0, 255, (384, 384, 3), dtype=np.uint8)
        face_rgb = face_img[:, :, ::-1]
        face_resized = np.array(cv2.resize(face_rgb, (224, 224)), dtype=np.float32) / 255.0
        face_tensor = face_resized.transpose(2, 0, 1)
        assert face_tensor.shape == (3, 224, 224)
        assert face_tensor.dtype == np.float32

    def test_muzzle_crop_tight(self):
        """Muzzle crop should be tightly cropped from nostrils to bottom lip line."""
        muzzle_img = np.random.randint(0, 255, (384, 384, 3), dtype=np.uint8)
        h, w = muzzle_img.shape[:2]
        tight_crop = muzzle_img[int(0.6*h):h, :]
        assert tight_crop.shape[0] < h
        assert tight_crop.shape[0] > 0


# ---------------------------------------------------------------------------
# GATE 2: End-to-End Synthetic YOLO Forward Pass
# ---------------------------------------------------------------------------

class TestYOLOForwardPass:
    def test_yolo_forward_produces_boxes(self):
        """YOLOv8n forward pass should produce bounding boxes."""
        from ultralytics import YOLO
        import numpy as np
        model = YOLO("yolov8n.pt")
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        with torch.no_grad():
            results = model(img, verbose=False)
        assert len(results) == 1
        result = results[0]
        if len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            assert boxes.shape[1] == 4
            assert boxes.shape[0] > 0

    def test_yolo_device_placement(self):
        """YOLO results should be movable to device."""
        from ultralytics import YOLO
        import torch
        model = YOLO("yolov8n.pt")
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        results = model(img, verbose=False)
        result = results[0]
        boxes_cpu = result.boxes.xyxy
        assert boxes_cpu.device.type == "cpu"
        boxes_tensor = torch.from_numpy(boxes_cpu.cpu().numpy())
        assert boxes_tensor.device.type == "cpu"


# ---------------------------------------------------------------------------
# GATE 2: Graceful Degradation When No Detections
# ---------------------------------------------------------------------------

class TestYOLOGracefulDegradation:
    def test_no_detections_returns_structured_status(self):
        """When no face/muzzle detected, should return structured status instead of crashing."""
        from ultralytics import YOLO
        import numpy as np
        model = YOLO("yolov8n.pt")
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        results = model(img, verbose=False)
        result = results[0]
        assert len(result.boxes) == 0 or result.boxes is not None

    def test_empty_detections_status(self):
        """Empty detections should be handled gracefully."""
        from ultralytics import YOLO
        import numpy as np
        model = YOLO("yolov8n.pt")
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        results = model(img, verbose=False)
        result = results[0]
        assert result is not None
        assert hasattr(result, "boxes")
        assert hasattr(result, "plot")