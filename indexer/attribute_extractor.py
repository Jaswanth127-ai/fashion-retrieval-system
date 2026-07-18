"""
Per-garment structured attribute extraction.

This is the component that actually solves the compositionality problem the
assignment calls out. Vanilla CLIP pools a whole image into one vector, so it has
no notion of *which* color belongs to *which* garment. Here we:

  1. Detect individual garment regions (crop-level, not whole-image).
  2. Zero-shot classify each crop's (garment_type, color) independently by
     comparing the crop's CLIP embedding against text-prompt embeddings for
     every (color, garment) combination in utils.vocab.
  3. Store the result as a list of {garment_type, color} dicts per image.

Because the color/type is attached to a crop rather than the whole image, "red
shirt + blue pants" and "blue shirt + red pants" produce different structured
attribute sets even though they might produce similar whole-image CLIP
embeddings -- which is exactly the failure mode we're avoiding.

Swap `GarmentDetector` for a fine-tuned DeepFashion2/Fashionpedia model in
production; a general-purpose person/object detector is used here as a
zero-shot-friendly stand-in so the pipeline needs no fashion-specific training
to run.
"""
from dataclasses import dataclass
from typing import List
from PIL import Image

from utils.vocab import COLORS, ALL_GARMENTS, color_garment_prompt


@dataclass
class GarmentCrop:
    box: tuple  # (x1, y1, x2, y2)
    image: Image.Image


class GarmentDetector:
    """
    Thin wrapper over an off-the-shelf detector (YOLOv8 here, via ultralytics)
    used to crop out individual garment/clothing regions from a full photo.

    A generic detector trained on person/clothing-adjacent classes is enough to
    get *regions*; the fine-grained garment_type and color labels come from the
    zero-shot classifier below, not from the detector's own class list. This
    keeps the detector swappable without touching the labeling logic.
    """

    def __init__(self, weights: str = "yolov8n.pt", conf_threshold: float = 0.35):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf_threshold = conf_threshold

    def detect_crops(self, image: Image.Image, max_crops: int = 6) -> List[GarmentCrop]:
        results = self.model(image, verbose=False)[0]
        crops = []
        for box in results.boxes:
            if float(box.conf[0]) < self.conf_threshold:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            crop = image.crop((x1, y1, x2, y2))
            crops.append(GarmentCrop(box=(x1, y1, x2, y2), image=crop))
            if len(crops) >= max_crops:
                break
        # Fall back to the whole image as a single "crop" if detection finds
        # nothing usable (e.g. a tightly-cropped product photo) -- degrades
        # gracefully to whole-image attribute tagging rather than dropping the
        # image from the index.
        if not crops:
            crops = [GarmentCrop(box=(0, 0, *image.size), image=image)]
        return crops


class ZeroShotAttributeTagger:
    """
    Classifies each garment crop into a (garment_type, color) pair by nearest
    CLIP-embedding match against every combination in the vocabulary. This is
    zero-shot: no fashion-labeled training data required, and new garment types
    or colors can be added just by extending utils.vocab.
    """

    def __init__(self, clip_encoder):
        self.encoder = clip_encoder
        self._prompt_bank = None
        self._prompt_labels = None

    def _build_prompt_bank(self):
        if self._prompt_bank is not None:
            return
        import numpy as np
        prompts, labels = [], []
        for garment in ALL_GARMENTS:
            for color in COLORS:
                prompts.append(color_garment_prompt(color, garment))
                labels.append((garment, color))
        self._prompt_bank = self.encoder.embed_texts_batch(prompts)  # [N, D]
        self._prompt_labels = labels

    def tag_crop(self, crop: Image.Image, top_k: int = 1) -> List[dict]:
        import numpy as np
        self._build_prompt_bank()
        crop_vec = self.encoder.embed_image(crop)  # [D]
        sims = self._prompt_bank @ crop_vec  # cosine sim, both L2-normalized
        top_idx = np.argsort(-sims)[:top_k]
        return [
            {"garment_type": self._prompt_labels[i][0], "color": self._prompt_labels[i][1], "confidence": float(sims[i])}
            for i in top_idx
        ]

    def tag_image(self, image: Image.Image, detector: GarmentDetector) -> List[dict]:
        crops = detector.detect_crops(image)
        attrs = []
        for c in crops:
            attrs.extend(self.tag_crop(c.image, top_k=1))
        return attrs


if __name__ == "__main__":
    # Smoke test (requires network + a sample image path as argv[1]).
    import sys
    from indexer.feature_extractor import ClipEncoder

    if len(sys.argv) < 2:
        print("usage: python -m indexer.attribute_extractor <image_path>")
        sys.exit(0)

    img = Image.open(sys.argv[1]).convert("RGB")
    encoder = ClipEncoder()
    detector = GarmentDetector()
    tagger = ZeroShotAttributeTagger(encoder)
    print(tagger.tag_image(img, detector))
