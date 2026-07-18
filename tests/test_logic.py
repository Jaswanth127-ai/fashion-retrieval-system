"""
Tests for the pure-Python pieces of the pipeline (no CLIP/detector/network
needed): query parsing and the attribute-overlap scoring that solves
compositionality. Run with: python -m pytest tests/ -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retriever.query_parser import parse_query
from utils.scoring import attribute_overlap_score, blend_scores


def test_parses_single_garment_color_pair():
    parsed = parse_query("A person in a bright yellow raincoat.")
    assert {"garment_type": "raincoat", "color": "yellow"} in parsed.garment_color_pairs


def test_parses_compositional_query_with_two_pairs():
    parsed = parse_query("A red tie and a white shirt in a formal setting.")
    pairs = parsed.garment_color_pairs
    assert {"garment_type": "tie", "color": "red"} in pairs
    assert {"garment_type": "shirt", "color": "white"} in pairs


def test_pure_context_query_has_no_pairs():
    parsed = parse_query("Professional business attire inside a modern office.")
    assert parsed.garment_color_pairs == []


def test_compositionality_disambiguation():
    """
    This is the core claim of the design: an image with {shirt:red, pants:blue}
    should score higher against the query "red shirt blue pants" than an image
    with the colors swapped, {shirt:blue, pants:red} -- even though a pooled
    CLIP embedding might not distinguish them.
    """
    query = parse_query("a red shirt and blue pants")
    correct_image_attrs = [{"garment_type": "shirt", "color": "red"}, {"garment_type": "pants", "color": "blue"}]
    swapped_image_attrs = [{"garment_type": "shirt", "color": "blue"}, {"garment_type": "pants", "color": "red"}]

    correct_score = attribute_overlap_score(query.garment_color_pairs, correct_image_attrs)
    swapped_score = attribute_overlap_score(query.garment_color_pairs, swapped_image_attrs)

    assert correct_score == 1.0
    assert swapped_score < correct_score


def test_blend_falls_back_to_clip_for_pure_context_queries():
    # no attribute pairs -> attribute score is meaningless, should not drag down final score
    score = blend_scores(clip_sim=0.8, attr_score=0.0, has_attribute_query=False)
    assert score == 0.8


def test_blend_combines_both_signals_when_attributes_present():
    score = blend_scores(clip_sim=0.6, attr_score=1.0, has_attribute_query=True, alpha=0.5, beta=0.5)
    assert score == 0.8


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS: {t.__name__}")
    print(f"\n{len(tests)} tests passed.")
