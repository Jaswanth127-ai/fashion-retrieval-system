"""
Orchestrates Part A (The Indexer):
  for each image -> global CLIP embedding (scene/context) + per-garment
  structured attributes -> upsert into a Chroma collection, embedding as the
  vector, attributes (+ path) as metadata.

Usage:
    python -m indexer.build_index --images_dir ./data/images --db_path ./chroma_db
"""
import argparse
import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from indexer.feature_extractor import ClipEncoder
from indexer.attribute_extractor import GarmentDetector, ZeroShotAttributeTagger

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def get_collection(db_path: str):
    import chromadb
    client = chromadb.PersistentClient(path=db_path)
    # cosine distance matches CLIP's L2-normalized embeddings
    return client.get_or_create_collection(name="fashion_images", metadata={"hnsw:space": "cosine"})


def build_index(images_dir: str, db_path: str, batch_size: int = 64):
    images_dir = Path(images_dir)
    image_paths = [p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    if not image_paths:
        raise FileNotFoundError(f"No images found under {images_dir}")

    encoder = ClipEncoder()
    detector = GarmentDetector()
    tagger = ZeroShotAttributeTagger(encoder)
    collection = get_collection(db_path)

    for i in tqdm(range(0, len(image_paths), batch_size), desc="Indexing"):
        batch_paths = image_paths[i:i + batch_size]
        ids, embeddings, metadatas = [], [], []

        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
            except Exception as e:
                print(f"skipping {p}: {e}")
                continue

            scene_embedding = encoder.embed_image(img)          # global context vector
            attrs = tagger.tag_image(img, detector)               # per-garment structured attrs

            # Use a relative, forward-slash path as the ID. `str(p)` uses the
            # OS's native separator (backslash on Windows, forward slash on
            # Linux/Colab), so indexing the same images_dir from two different
            # OSes would silently create two IDs per image instead of
            # overwriting -- that's what caused the earlier duplicates.
            rel_id = p.relative_to(images_dir).as_posix()

            ids.append(rel_id)
            embeddings.append(scene_embedding.tolist())
            metadatas.append({
                "path": str(p.resolve().as_posix()),
                "attributes": json.dumps(attrs),  # Chroma metadata must be flat; stash as JSON string
            })

        if ids:
            collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas)

    print(f"Indexed {len(image_paths)} images into {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--db_path", default="./chroma_db")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    build_index(args.images_dir, args.db_path, args.batch_size)