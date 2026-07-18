"""
Scoring functions used at query time to rerank stage-1 CLIP candidates against
the structured attributes stored at index time.
"""
from typing import List, Dict


def attribute_overlap_score(query_pairs: List[Dict], image_attrs: List[Dict]) -> float:
    """
    Score how well an image's detected (garment_type, color) pairs satisfy the
    query's requested pairs. This is the piece that actually solves
    compositionality: matching happens per-pair, not on a pooled representation,
    so "red shirt + blue pants" and "blue shirt + red pants" produce different
    scores against the same image.

    query_pairs / image_attrs: [{"garment_type": "shirt", "color": "red"}, ...]

    Scoring, per query pair, against the best-matching image attribute:
      - exact garment_type + color match  -> 1.0
      - garment_type matches, color doesn't (or is unspecified) -> 0.5
      - color matches, garment_type doesn't -> 0.2
      - no match -> 0.0
    Final score is the mean over query pairs (0 if the query had no pairs at all,
    e.g. a pure context/vibe query -- in which case stage 1's CLIP score should
    dominate, see `blend_scores`).
    """
    if not query_pairs:
        return 0.0

    pair_scores = []
    for q in query_pairs:
        best = 0.0
        for a in image_attrs:
            garment_match = q.get("garment_type") and q["garment_type"] == a.get("garment_type")
            color_match = q.get("color") and q["color"] == a.get("color")
            if garment_match and color_match:
                score = 1.0
            elif garment_match:
                score = 0.5
            elif color_match:
                score = 0.2
            else:
                score = 0.0
            best = max(best, score)
        pair_scores.append(best)

    return sum(pair_scores) / len(pair_scores)


def blend_scores(clip_sim: float, attr_score: float, has_attribute_query: bool,
                  alpha: float = 0.5, beta: float = 0.5) -> float:
    """
    Combine stage-1 CLIP similarity with the stage-2 attribute-overlap score.

    If the query had no parseable (garment, color) pairs at all (a pure context
    query like "professional business attire inside a modern office"), attribute
    score is meaningless -- fall back to CLIP similarity alone rather than
    penalizing every candidate equally with a 0.
    """
    if not has_attribute_query:
        return clip_sim
    return alpha * clip_sim + beta * attr_score
