"""python -m retriever.cli --db_path ./chroma_db --query "..." --k 5"""
import argparse
from retriever.search import FashionRetriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", default="./chroma_db")
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    retriever = FashionRetriever(args.db_path)
    results = retriever.search(args.query, k=args.k)

    print(f'\nQuery: "{args.query}"\n')
    for rank, r in enumerate(results, 1):
        print(f"{rank}. {r.path}")
        print(f"   final={r.final_score:.3f}  clip={r.clip_similarity:.3f}  attr={r.attribute_score:.3f}")
        print(f"   detected attributes: {r.attributes}")


if __name__ == "__main__":
    main()
