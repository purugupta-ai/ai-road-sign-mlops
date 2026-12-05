"""Two-stage predictor: a detector finds signs, ConvNeXt classifies each crop.

The crop is cut exactly like the training crops: the detector box grows by `margin` of its own
size on every side, the window is clipped to the image, and the result is resized by the same
evaluation transform. `detect_fn` is any function image -> [(x0, y0, x1, y1, confidence), ...].
"""
from __future__ import annotations

import torch
from PIL import Image

from src.processing.build_dataset import expand_box


def crop_window(box, margin: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Same arithmetic as the training crops in build_dataset.process_image."""
    cb = expand_box(box, margin, width, height)
    return int(cb[0]), int(cb[1]), int(round(cb[2])), int(round(cb[3]))


def ultralytics_detect_fn(model, imgsz: int, conf: float, device: str = "cpu", max_det: int = 100):
    """Wrap an Ultralytics model as a detect_fn."""
    def detect(image: Image.Image):
        result = model.predict(image, imgsz=imgsz, conf=conf, device=device, verbose=False, max_det=max_det)[0]
        return [tuple(map(float, b[:4])) + (float(c),) for b, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]
    return detect


class TwoStagePredictor:
    def __init__(self, detect_fn, classifier: torch.nn.Module, transform, class_names: dict[int, str],
                 margin: float, min_crop_side: int = 24, device: str = "cpu", chunk: int = 16):
        self.chunk = chunk                                   # crops classified per forward pass: bounds memory on a small laptop
        self.detect_fn, self.classifier, self.transform = detect_fn, classifier.eval().to(device), transform
        self.class_names, self.margin, self.min_crop_side, self.device = class_names, margin, min_crop_side, device

    @torch.no_grad()
    def predict(self, image: Image.Image) -> list[dict]:
        image = image.convert("RGB")
        detections, tensors = [], []
        for x0, y0, x1, y1, conf in self.detect_fn(image):
            window = crop_window((x0, y0, x1, y1), self.margin, image.width, image.height)
            small = min(window[2] - window[0], window[3] - window[1]) < self.min_crop_side
            detections.append({"box": (x0, y0, x1, y1), "det_conf": conf, "window": window, "too_small": small})
            tensors.append(None if small else self.transform(image.crop(window)))
        batch = [t for t in tensors if t is not None]
        parts = [torch.softmax(self.classifier(torch.stack(batch[i:i + self.chunk]).to(self.device)), dim=1).cpu()
                 for i in range(0, len(batch), self.chunk)]
        probabilities = torch.cat(parts) if parts else torch.empty(0, len(self.class_names))
        index = 0
        for det, tensor in zip(detections, tensors):
            if tensor is None:                              # too small to classify: reported, never guessed
                det.update(label=None, class_id=None, probabilities=None)
                continue
            probs = probabilities[index].tolist()
            index += 1
            class_id = max(range(len(probs)), key=probs.__getitem__)
            det.update(label=self.class_names[class_id], class_id=class_id, probabilities=probs)
        return detections
