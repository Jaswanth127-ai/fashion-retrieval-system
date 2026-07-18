---
title: "Multimodal Fashion & Context Retrieval"
subtitle: "Glance ML Internship Assignment — Submission Write-up"
author: ""
date: "July 2026"
geometry: margin=2.2cm
fontsize: 11pt
---

# 1. Approaches Considered

The task is a text-to-image retrieval problem with two hard sub-problems layered
on top of standard retrieval: **compositional attribute binding** (color must
attach to the correct garment, not just co-occur in the image) and **context/scene
understanding** (location and "vibe," which are holistic rather than object-level).
Five approaches were considered.

| # | Approach | How it works | Strengths | Weaknesses |
|---|---|---|---|---|
| A | Vanilla CLIP zero-shot | Whole-image and whole-text embeddings from off-the-shelf CLIP, cosine similarity, ANN index | Zero setup, genuinely zero-shot, fast | Poor fashion vocabulary recall (not fine-tuned on fashion data); pools the whole image into one vector, so it cannot distinguish attribute bindings — exactly the failure mode the assignment calls out |
| B | Fine-tuned fashion CLIP (e.g. FashionCLIP) | Same as A, backbone fine-tuned on fashion image-text pairs (Fashionpedia, FarFetch) | Much better garment/style vocabulary; still zero-shot for descriptions outside its fine-tuning label set | Still a single global embedding per image — the compositionality problem is *reduced* but not solved |
| C | Multi-label attribute classifiers + tag search | Train per-attribute classifiers (garment type, color) on labeled data, retrieve via boolean/tag filtering | Fully interpretable, precise compositional binding by construction | Needs labeled training data per attribute; brittle to attributes/adjectives never seen in training (breaks the zero-shot requirement badly on queries like "professional" or "weekend casual") |
| D | **Region-grounded structured retrieval (chosen)** | Detect garment regions (open-vocab detector), zero-shot classify color *per region*, keep a global embedding for scene/style; two-stage recall + rerank | Solves compositional binding without training an attribute classifier; keeps CLIP's zero-shot flexibility for scene/style text; scales because stage 2 only touches top-N candidates | Extra inference cost per image at index time (detector + N crops); detector quality is a bottleneck for small/occluded garments |
| E | Vision-language reranker (e.g. BLIP-2/LLaVA-style) over top-K | Ask a VLM directly "does this image match the query?" for a small candidate set | Highest ceiling on accuracy — reasons jointly about composition, scene, and relations ("sitting on a bench") | Too slow/expensive to run over a full corpus; only viable as an optional final-stage reranker on ~10-20 candidates, not a full solution by itself |

Approaches A and C sit at opposite ends of a precision/generalization trade-off,
and B only partially closes the gap A leaves. D was chosen because it keeps
CLIP-style zero-shot generalization where it works well (scene, style,
"vibe") and adds a lightweight, *training-free* structured layer exactly
where global embeddings fail (attribute binding). E is noted as a natural
future-work extension rather than the core system, since it doesn't scale to
the indexing side of the problem.

# 2. Chosen Approach — Architecture & Fashion-Query Handling

## 2.1 Two stages

**Stage 1 — dense recall (FAISS + FashionCLIP).** Every image gets one global
embedding from FashionCLIP's image encoder; every query gets one embedding
from FashionCLIP's text encoder. A flat inner-product FAISS index returns the
top ~200 candidates. This stage carries scene and style signal well because
"an office," "a park bench," or "casual weekend vibe" are properties of the
whole frame — global pooling is the *right* tool here, not the wrong one.

**Stage 2 — compositional rerank (region-grounded attributes).** At index
time, an open-vocabulary detector (OWL-ViT, used zero-shot with a garment
category prompt list — no fine-tuning) proposes garment regions per image.
Each crop is zero-shot color-classified independently, producing a structured
per-image attribute list, e.g.:

```
[{"garment": "tie", "color": "red"}, {"garment": "shirt", "color": "white"}]
```

At query time, a lightweight dependency-parse rule extracts the same
`(color, garment)` structure from the query text. Stage 2 rescores the
stage-1 candidates by how well their structured attribute list matches the
query's, and fuses that with the stage-1 global similarity:

```
final_score = 0.45 * global_similarity + 0.55 * attribute_match_score
```

Because reranking only touches the ~200 stage-1 candidates, not the full
corpus, this stays cheap regardless of corpus size.

## 2.2 Why this handles the five evaluation queries

1. **"A person in a bright yellow raincoat."** Single garment + color — stage
   1 alone already ranks this well; stage 2's attribute match confirms
   `(yellow, raincoat)` is bound correctly rather than "yellow" appearing
   incidentally elsewhere in the frame.
2. **"Professional business attire inside a modern office."** No explicit
   `(color, garment)` pair — the query parser returns an empty attribute
   list, so `attribute_match_score` is defined to default to 1.0 and the
   score collapses to stage 1's global similarity, which is exactly what a
   fashion-tuned CLIP embedding is good at (style + scene, holistically).
3. **"Someone wearing a blue shirt sitting on a park bench."** Attribute
   layer binds `(blue, shirt)`; scene/action ("sitting on a park bench") is
   carried by the global embedding. Future work (Section 3) covers extending
   this to explicit relation grounding.
4. **"Casual weekend outfit for a city walk."** Pure style/vibe query, no
   structured attributes — handled entirely by stage 1, which is where
   FashionCLIP's fine-tuning on real fashion captions pays off over vanilla
   CLIP.
5. **"A red tie and a white shirt in a formal setting."** The compositional
   case the assignment specifically flags. `attribute_match_score` requires
   *both* `(red, tie)` and `(white, shirt)` to be correctly bound in the
   image's structured attributes; an image with the colors swapped scores
   at most 0.4 per mismatched pair instead of 1.0, which is the concrete
   fix over a bag-of-attributes global embedding. This is unit-tested in
   `tests/test_rerank_logic.py` independent of any model weights.

## 2.3 Design principles satisfied

- **Modularity.** `indexer/` and `retriever/` never share state except
  through the FAISS index + JSON metadata files on disk; the query parser,
  detector, embedder, and reranker are each swappable in isolation.
- **Scalability.** Stage 1 is a standard ANN index (`IndexFlatIP` for now;
  a one-line swap to `IVF+PQ` for >1M vectors, see `build_index.py`). Stage
  2's cost is bounded by `STAGE1_TOP_N`, not corpus size, so reranking cost
  stays flat as the corpus grows.
- **Zero-shot capability.** No component is trained on a fixed label set.
  The detector, embedder, and color/scene classifiers are all used
  zero-shot with editable text prompts — the system generalizes to
  attribute words never seen at index-build time, unlike approach C.

# 3. Future Work

## 3a. Extending to locations (cities, places) and weather

- Add a scene/place branch at index time using a dedicated place-recognition
  model (e.g. a Places365-pretrained classifier) or CLIP zero-shot against a
  curated prompt bank (`"a photo taken in Tokyo"`, `"a rainy day"`,
  `"a sunny afternoon"`), stored as additional structured metadata alongside
  the garment attributes.
- Where available, fuse in EXIF geotags/timestamps for real (non-synthetic)
  photos as a free, exact signal rather than a visual inference.
- Weather is largely inferable from visual cues (wet pavement/reflections,
  umbrellas, shadow length, overcast sky) — a small zero-shot CLIP prompt
  bank can bootstrap weak labels without manual annotation, then a cheap
  classifier can be distilled from those weak labels if precision needs to
  improve.
- Extend `query_parser.py` to pull out location/weather entities (spaCy NER
  plus a small gazetteer) and add a third fusion term,
  `W_LOCATION * location_match_score`, alongside the existing two.

## 3b. Improving precision

- **Hard-negative fine-tuning.** Fine-tune FashionCLIP contrastively using
  *swap-attribute negatives* — same two garments, colors swapped — which
  directly targets the exact failure mode the assignment's hint describes,
  rather than relying solely on the training-free detector pipeline.
- **VLM reranking on the final shortlist.** Add approach E (Section 1) as an
  optional stage 3: run a vision-language model over only the top ~10-20
  stage-2 results to verify compositional and relational claims ("sitting
  on," "next to") that the current pairwise attribute matcher doesn't model.
- **Learned score fusion.** Replace the fixed `W_GLOBAL`/`W_ATTR` weights
  with a small logistic regression trained on a labeled validation set of
  query-image relevance judgments, rather than hand-set constants.
- **Scene-graph queries.** For relational queries beyond simple attribute
  pairs, generate a lightweight scene graph per image (objects + spatial
  relations) so queries like "shirt tucked into pants" can be matched
  structurally rather than via co-occurrence.
- **Active learning loop.** Mine the lowest-confidence or most-disagreed-upon
  rerank decisions for human labeling, and use them to grow the garment and
  color vocabularies in `config.py` over time.

# 4. Codebase

Full source for both pipelines (indexer + retriever), a README with setup
instructions, and an offline-runnable unit test suite for the compositional
reranking logic are included in the accompanying `fashion-retrieval` archive.
*(Push this folder to a GitHub repo and paste the link here before final
submission — see the note in the archive's README about the sandbox this was
authored in having no internet access to push directly.)*

**GitHub repo link:** `<ADD LINK HERE>`

# 5. What Was Not Run End-to-End

This submission was authored in an offline sandbox (no internet access to
download model weights or a live dataset). The code is complete and
internally consistent — the compositional-matching logic in
`retriever/rerank.py` is independently unit-tested and passes without any
model dependency — but the full pipeline (FashionCLIP + OWL-ViT downloads,
indexing a real ~800-1000 image subset, and running the five evaluation
queries against real results) still needs to be executed once on a machine
with internet + GPU access. Recommended before final submission:

1. `pip install -r requirements.txt`
2. Download and stratify a Fashionpedia subset per `data/DATA.md`
3. `python scripts/run_indexer.py --images_dir data/images --out_dir data/index`
4. Run all 5 evaluation queries with `scripts/run_query.py` and paste a
   results table + a couple of screenshots into this section
