"""
Command-line entry point.

  python main.py ingest                      # build the FAISS index from ./data
  python main.py ask "What is overfitting?"  # one question
  python main.py chat                        # interactive Q&A loop
  python main.py demo                        # run a set of sample questions
"""
import argparse

from rag.pipeline import NaiveRAG

DEMO_QUESTIONS = [
    "What is the difference between precision and recall?",
    "How does k-means clustering work?",
    "What techniques reduce overfitting?",
    "What are the two phases of a RAG pipeline?",
    "Who introduced the Transformer architecture and when?",
]


def show(result, verbose=True):
    print("\n" + "=" * 80)
    print(f"Q: {result['question']}")
    if verbose:
        print("\nRetrieved chunks:")
        for i, h in enumerate(result["sources"], 1):
            preview = h["text"][:110].replace("\n", " ")
            print(f"  [{i}] score={h['score']:.3f}  {h['source']}#{h['chunk_index']}  {preview}...")
    print(f"\nA: {result['answer']}")


def main():
    p = argparse.ArgumentParser(description="Naive (dense vector) RAG with FAISS")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="load, chunk, embed and index documents")
    pi.add_argument("--data", default="data")
    pi.add_argument("--chunk-size", type=int, default=500)
    pi.add_argument("--overlap", type=int, default=120)

    pa = sub.add_parser("ask", help="ask one question")
    pa.add_argument("question")
    pa.add_argument("-k", type=int, default=4)

    sub.add_parser("chat", help="interactive question loop")
    sub.add_parser("demo", help="run sample questions")

    args = p.parse_args()
    rag = NaiveRAG(index_dir="index")

    if args.cmd == "ingest":
        stats = rag.ingest(args.data, args.chunk_size, args.overlap)
        print(f"Indexed {stats['documents']} documents -> {stats['chunks']} chunks "
              f"(embedding dim {stats['dim']}). Saved to ./index/")
    elif args.cmd == "ask":
        show(rag.ask(args.question, args.k))
    elif args.cmd == "demo":
        for q in DEMO_QUESTIONS:
            show(rag.ask(q))
    else:
        print("Type a question (or 'exit').")
        while True:
            q = input("\n> ").strip()
            if q.lower() in {"exit", "quit", ""}:
                break
            show(rag.ask(q))


if __name__ == "__main__":
    main()
