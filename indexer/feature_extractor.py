"""
Thin wrapper around a CLIP backbone. Used two ways:
  - indexer: embed the *whole image* to capture scene/context/vibe
  - retriever: embed the *query text* for stage-1 ANN search

Kept as its own module (rather than folded into build_index.py) so the retriever
can import the exact same encoder/preprocessing without importing indexing code.
"""
from typing import List
import numpy as np
from PIL import Image


class ClipEncoder:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai", device: str = None):
        import torch
        import open_clip

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.to(self.device).eval()
        self._torch = torch

    def embed_image(self, image: Image.Image) -> np.ndarray:
        with self._torch.no_grad():
            tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            feats = self.model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.squeeze(0).cpu().numpy()

    def embed_images_batch(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            with self._torch.no_grad():
                tensors = self._torch.stack([self.preprocess(im) for im in batch]).to(self.device)
                feats = self.model.encode_image(tensors)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            out.append(feats.cpu().numpy())
        return np.concatenate(out, axis=0)

    def embed_text(self, text: str) -> np.ndarray:
        with self._torch.no_grad():
            tokens = self.tokenizer([text]).to(self.device)
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.squeeze(0).cpu().numpy()

    def embed_texts_batch(self, texts: List[str]) -> np.ndarray:
        with self._torch.no_grad():
            tokens = self.tokenizer(texts).to(self.device)
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy()


if __name__ == "__main__":
    # Smoke test (requires network to pull weights + a local image).
    import sys
    encoder = ClipEncoder()
    if len(sys.argv) > 1:
        img = Image.open(sys.argv[1]).convert("RGB")
        vec = encoder.embed_image(img)
        print("image embedding shape:", vec.shape)
    text_vec = encoder.embed_text("a red raincoat in the rain")
    print("text embedding shape:", text_vec.shape)
