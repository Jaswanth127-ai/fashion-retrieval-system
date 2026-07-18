"""
Runs the 5 evaluation queries from the assignment brief against a built index
and prints the top-5 results for each, so results can be eyeballed / dropped
into the write-up.

    python scripts/run_eval_queries.py --db_path ./chroma_db
"""
import argparse
from retriever.search import FashionRetriever

EVAL_QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting.",
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", default="./chroma_db")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    retriever = FashionRetriever(args.db_path)
    for q in EVAL_QUERIES:
        print(f'\n=== "{q}" ===')
        for rank, r in enumerate(retriever.search(q, k=args.k), 1):
            print(f"{rank}. {r.path}  final={r.final_score:.3f} clip={r.clip_similarity:.3f} attr={r.attribute_score:.3f}")
