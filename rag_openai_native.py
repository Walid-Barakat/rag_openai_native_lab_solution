from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import RAGConfig
from src.rag_pipeline import NativeOpenAIRAG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Native OpenAI RAG lab: build an index and ask document-grounded questions."
    )
    parser.add_argument("--build", action="store_true", help="Build or rebuild the vector store.")
    parser.add_argument("--ask", type=str, help="Ask one question against the vector store.")
    parser.add_argument("--top-k", type=int, default=None, help="Number of retrieved chunks to use.")
    parser.add_argument("--interactive", action="store_true", help="Ask questions in a loop.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override document folder.")
    parser.add_argument("--store-dir", type=Path, default=None, help="Override vector store folder.")
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> RAGConfig:
    base = RAGConfig()
    return RAGConfig(
        data_dir=args.data_dir or base.data_dir,
        store_dir=args.store_dir or base.store_dir,
        outputs_dir=base.outputs_dir,
        embedding_model=base.embedding_model,
        chat_model=base.chat_model,
        chunk_size=base.chunk_size,
        chunk_overlap=base.chunk_overlap,
        top_k=base.top_k,
        embed_batch_size=base.embed_batch_size,
    )


def print_result(result: dict) -> None:
    print("\nANSWER\n" + "-" * 72)
    print(result["answer"])
    print("\nSOURCES\n" + "-" * 72)
    for source in result["sources"]:
        page = f", page {source['page']}" if source["page"] is not None else ""
        print(f"[{source['label']}] {source['source']}{page}, chunk {source['chunk_index']}, score={source['score']:.3f}")


def main() -> int:
    args = parse_args()
    config = make_config(args)

    try:
        rag = NativeOpenAIRAG(config=config)

        if args.build:
            rag.build_index()

        if args.ask:
            result = rag.answer(args.ask, top_k=args.top_k)
            rag.save_answer(result)
            print_result(result)

        if args.interactive:
            if rag.vector_store is None:
                rag.load_index()
            print("Type a question, or type 'exit' to stop.")
            while True:
                question = input("\nQuestion: ").strip()
                if question.lower() in {"exit", "quit"}:
                    break
                if not question:
                    continue
                result = rag.answer(question, top_k=args.top_k)
                print_result(result)

        if not args.build and not args.ask and not args.interactive:
            print("Nothing to do. Try: python rag_openai_native.py --build")
            print("Then ask:     python rag_openai_native.py --ask \"What is RAG?\"")

        return 0

    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
