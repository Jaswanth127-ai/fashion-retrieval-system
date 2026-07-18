"""
Parses a natural-language query into:
  - structured (garment_type, color) pairs, matched against the same vocabulary
    the indexer used, so they're directly comparable to stored attributes.
  - the raw query text, always kept as-is and sent to CLIP's text encoder for
    stage-1 retrieval (this is what carries scene/context/vibe -- "modern
    office", "casual weekend outfit for a city walk" -- language CLIP already
    handles well and that we don't try to force into rigid slots).

This is intentionally a light rule-based parser (regex over the shared
vocabulary), not a trained NER model -- it only has to recognize a fixed,
known vocabulary of colors and garment types, which a small LLM prompt or
spaCy matcher could equally replace as a drop-in without changing anything
downstream. See "Future work" for a learned/LLM-based version.
"""
import re
from dataclasses import dataclass, field
from typing import List, Dict

from utils.vocab import COLORS, ALL_GARMENTS


@dataclass
class ParsedQuery:
    raw_text: str
    garment_color_pairs: List[Dict] = field(default_factory=list)


# Longest-first so "denim jacket" matches before a hypothetical shorter overlap.
_GARMENT_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, ALL_GARMENTS), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_COLOR_PATTERN = re.compile(r"\b(" + "|".join(map(re.escape, COLORS)) + r")\b", re.IGNORECASE)

# Max character distance between a garment mention and a color mention for the
# two to be paired -- keeps "red tie and a white shirt" from letting "red"
# leak onto "shirt" just because it appears earlier in the sentence; each
# garment pairs with whichever color is *nearest* to it, before or after.
_MAX_PAIR_DISTANCE = 20


def parse_query(text: str) -> ParsedQuery:
    garment_matches = list(_GARMENT_PATTERN.finditer(text))
    color_matches = list(_COLOR_PATTERN.finditer(text))

    pairs = []
    used_color_spans = set()
    for gm in garment_matches:
        garment = gm.group(1).lower()
        best_color, best_dist, best_span = None, None, None
        for cm in color_matches:
            if cm.span() in used_color_spans:
                continue
            # distance between the end of one match and the start of the other,
            # whichever ordering applies
            if cm.end() <= gm.start():
                dist = gm.start() - cm.end()
            elif cm.start() >= gm.end():
                dist = cm.start() - gm.end()
            else:
                continue  # overlapping, shouldn't happen given disjoint vocabularies
            if dist <= _MAX_PAIR_DISTANCE and (best_dist is None or dist < best_dist):
                best_color, best_dist, best_span = cm.group(1).lower(), dist, cm.span()

        if best_span is not None:
            used_color_spans.add(best_span)  # each color is consumed by its nearest garment only
        pairs.append({"garment_type": garment, "color": best_color})

    return ParsedQuery(raw_text=text, garment_color_pairs=pairs)


if __name__ == "__main__":
    examples = [
        "A person in a bright yellow raincoat.",
        "Professional business attire inside a modern office.",
        "Someone wearing a blue shirt sitting on a park bench.",
        "Casual weekend outfit for a city walk.",
        "A red tie and a white shirt in a formal setting.",
    ]
    for ex in examples:
        print(ex, "->", parse_query(ex))
