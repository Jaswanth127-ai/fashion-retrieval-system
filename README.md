# Multimodal Fashion & Context Retrieval

A two-stage retrieval system that goes beyond vanilla CLIP by binding colors and
patterns to specific garments (solving the "red shirt / blue pants" vs "blue shirt
/ red pants" compositionality problem), while still using CLIP's strong zero-shot
scene/vibe understanding for context queries like "modern office" or "casual weekend".

## Why not vanilla CLIP?

CLIP encodes an entire image into **one pooled embedding**. That's great at "what's
the overall vibe of this picture" but bad at **binding an attribute to the right
object** — the joint embedding has no notion of *which* color belongs to *which*
garment, so "red tie, white shirt" and "white tie, red shirt" land close together
in embedding space. See the submitted write-up PDF (`docs/` has the source notes)
for the full comparison of alternatives and why this hybrid was chosen.

## Architecture

```
                         +-------------------------------+
                         |            INDEXER             |
  raw image ───────────▶ |  1. Garment detector (crops)   |
                         |  2. Per-crop attribute tag      |──▶ structured attrs
                         |     (garment_type, color,        |    {shirt: red, ...}
                         |      pattern) via zero-shot        |
                         |      CLIP classification            |
                         |  3. Global CLIP image embedding    |──▶ scene/context vector
                         +----------------┬--------------------+
                                          ▼
                         Chroma vector DB (embedding + attrs as metadata)

                         +-------------------------------+
                         |           RETRIEVER            |
 query text ───────────▶ |  1. Parse into structured        |
                         |     (garment, color) pairs +      |
                         |     free-text context phrase       |
                         |  2. Stage 1: CLIP text embed  →     |
                         |     ANN top-N from vector DB          |
                         |  3. Stage 2: rerank top-N by            |
                         |     attribute-overlap score blended       |
                         |     with CLIP similarity                   |
                         +----------------┬--------------------------+
                                          ▼
                                      top-k images
```

## Layout

```
indexer/
  attribute_extractor.py   # garment detection + zero-shot color/type tagging
  feature_extractor.py     # CLIP embedding wrapper
  build_index.py           # orchestrates indexing, writes to a Chroma collection
retriever/
  query_parser.py          # NL query -> structured (garment, color) slots + context text
  search.py                # two-stage retrieve-then-rerank
  cli.py                   # `python -m retriever.cli --query "..."`
utils/
  vocab.py                 # shared color / garment vocabulary + CLIP prompt templates
  scoring.py                # attribute-overlap and score-blending functions
scripts/
  run_eval_queries.py       # runs the assignment's 5 evaluation queries end to end
```

## Setup

```bash
pip install -r requirements.txt
```

A CUDA GPU makes indexing 500-1000+ images practical; it also runs on CPU (slower).
First run needs internet access to pull the CLIP and detector checkpoints from
HuggingFace/OpenAI.

## Usage

```bash
# 1. Build the index (one-time, or whenever the dataset changes)
python -m indexer.build_index --images_dir ./data/images --db_path ./chroma_db

# 2. Query it
python -m retriever.cli --db_path ./chroma_db \
  --query "A red tie and a white shirt in a formal setting" --k 5

# 3. Run the assignment's 5 evaluation queries in one go
python scripts/run_eval_queries.py --db_path ./chroma_db
```

## Scaling to ~1M images

- The vector store (Chroma here — swap for FAISS/Qdrant/Milvus behind the same
  interface in `indexer/build_index.py` / `retriever/search.py`) uses an HNSW ANN
  index, so stage-1 retrieval stays sub-linear as the corpus grows.
- Stage-2 reranking (the more expensive per-image attribute comparison) only ever
  runs on the top-N candidates from stage 1 (N defaults to 100) — not the full
  corpus — so its cost is O(N), independent of total dataset size.
- Attribute extraction and CLIP embedding both happen once, offline, at index time.
  Query-time cost is one CLIP text-embed + one ANN lookup + a cheap rerank over N
  candidates, which is what actually needs to be fast for a live product.

## Notes on this submission

This code was written and reviewed for correctness but not executed end-to-end in
the authoring environment (no network/GPU access there to pull CLIP/detector
checkpoints or run against a live image corpus). Each stage
(`attribute_extractor`, `feature_extractor`, `query_parser`, `search`) is written
to be independently testable — see the `if __name__ == "__main__"` smoke tests in
each file — so wiring in real checkpoints and a dataset should be a drop-in step
rather than a rewrite.
