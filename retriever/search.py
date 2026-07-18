"""
Part B (The Retriever): two-stage search.

Stage 1 (recall): embed the full query with CLIP's text encoder, do an ANN
lookup against the vector DB. This is where "modern office", "casual weekend",
"park bench" -- scene/vibe language CLIP is already good at -- does the work of
narrowing millions of images down to a candidate shortlist.

Stage 2 (precision): rerank that shortlist using the structured attribute
overlap between the parsed query and each candidate's stored per-garment
attributes. This is where compositional queries ("red tie and white shirt")
get disambiguated from their color-swapped counterparts, which stage 1 alone
cannot do.
"""
import json
from dataclasses import dataclass
from typing import List

from indexer.feature_extractor import ClipEncoder
from indexer.build_index import get_collection
from retriever.query_parser import parse_query
from utils.scoring import attribute_overlap_score, blend_scores


@dataclass
class SearchResult:
    path: str
    final_score: float
    clip_similarity: float
    attribute_score: float
    attributes: list


class FashionRetriever:
    def __init__(self, db_path: str, stage1_n: int = 100):
        self.collection = get_collection(db_path)
        self.encoder = ClipEncoder()
        self.stage1_n = stage1_n

    def search(self, query_text: str, k: int = 5) -> List[SearchResult]:
        parsed = parse_query(query_text)
        has_attribute_query = len(parsed.garment_color_pairs) > 0

        # ---- Stage 1: CLIP ANN recall ----
        query_vec = self.encoder.embed_text(query_text)
        raw = self.collection.query(
            query_embeddings=[query_vec.tolist()],
            n_results=self.stage1_n,
            include=["metadatas", "distances"],
        )

        candidates = []
        for path_id, metadata, distance in zip(raw["ids"][0], raw["metadatas"][0], raw["distances"][0]):
            clip_sim = 1.0 - distance  # cosine distance -> similarity
            image_attrs = json.loads(metadata.get("attributes", "[]"))
            candidates.append((metadata["path"], clip_sim, image_attrs))

        # ---- Stage 2: attribute-aware rerank ----
        results = []
        for path, clip_sim, image_attrs in candidates:
            attr_score = attribute_overlap_score(parsed.garment_color_pairs, image_attrs)
            final = blend_scores(clip_sim, attr_score, has_attribute_query)
            results.append(SearchResult(
                path=path, final_score=final, clip_similarity=clip_sim,
                attribute_score=attr_score, attributes=image_attrs,
            ))

        results.sort(key=lambda r: r.final_score, reverse=True)
        return results[:k]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", default="./chroma_db")
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    retriever = FashionRetriever(args.db_path)
    for r in retriever.search(args.query, k=args.k):
        print(f"{r.final_score:.3f}  {r.path}  (clip={r.clip_similarity:.3f}, attr={r.attribute_score:.3f})")
