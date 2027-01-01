"""Mini Project 3: Chat with Your Notes — Grounded PDF Question-Answering Tool.

Load any text-based PDF, retrieve the most relevant passages using dense LSA
(TF-IDF + Truncated SVD) + sparse TF-IDF hybrid embeddings, generate a grounded
answer with source page numbers, and return:
    "I could not find this in the document"
whenever retrieved evidence is insufficient.

Usage:
    # Interactive chat session (default sample PDF)
    python chat_with_notes.py

    # Interactive chat on your own PDF
    python chat_with_notes.py --pdf path/to/your_notes.pdf

    # Ask a single question (scriptable)
    python chat_with_notes.py --question "What are the default values for Adam?" --show-sources

    # Run the built-in demo (10 in-document + 5 out-of-document questions)
    python chat_with_notes.py --demo

    # Optional: plug in a Hugging Face generator (e.g. google/flan-t5-base) if installed
    python chat_with_notes.py --question "..." --llm-model google/flan-t5-base
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

from retrieval_eval import (
    ABSTENTION_MESSAGE,
    DEFAULT_PDF,
    EVAL_QUESTIONS,
    OUT_OF_DOCUMENT_QUESTIONS,
    EmbeddingIndex,
    answer_question,
    create_chunks,
    extract_text_from_pdf,
)


def _generate_with_optional_llm(
    question: str,
    qa_result: Dict[str, object],
    model_name: str,
) -> str:
    """Optionally synthesize a fluent answer from retrieved passages using Hugging Face transformers."""
    if qa_result["abstained"]:
        return ABSTENTION_MESSAGE
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The optional --llm-model feature requires `transformers` and `torch`. "
            "Omit --llm-model to use the zero-dependency grounded extractive generator."
        ) from exc

    context_blocks: List[str] = []
    for src in qa_result["sources"]:  # type: ignore[misc]
        context_blocks.append(f"[Page {src['page']}] {src['excerpt']}")
    prompt = (
        "Answer the question strictly using ONLY the provided study notes context. "
        "Cite page numbers in brackets like [Page 2]. "
        f'If the context does not contain the answer, respond exactly with: "{ABSTENTION_MESSAGE}".\n\n'
        "Context:\n" + "\n".join(context_blocks) + f"\n\nQuestion: {question}\nAnswer:"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    outputs = model.generate(**inputs, max_new_tokens=160)
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    if not generated:
        return ABSTENTION_MESSAGE
    return generated


def format_qa_output(result: Dict[str, object], show_sources: bool = False) -> str:
    """Format a grounded answer with explicit source page references."""
    lines: List[str] = []
    lines.append(f"Answer: {result['answer']}")
    if result["abstained"]:
        lines.append(
            f"Status: Abstained (insufficient evidence — {result['reason']})"
        )
    else:
        pages_str = ", ".join(str(p) for p in result["source_pages"])  # type: ignore[arg-type]
        lines.append(f"Source Page(s): {pages_str}")
        lines.append(
            f"Confidence Signals: hybrid={result['top_combined_score']:.3f} | "
            f"dense={result['top_dense_score']:.3f} | tfidf={result['top_tfidf_score']:.3f} | "
            f"token_overlap={result['best_token_overlap']:.2f}"
        )

    if show_sources and result["sources"]:
        lines.append("Retrieved Passages:")
        for src in result["sources"]:  # type: ignore[misc]
            lines.append(
                f"  #{src['rank']} [Page {src['page']}, {src['chunk_id']}] "
                f"(hybrid={src['combined_score']:.3f}, dense={src['dense_score']:.3f}, tfidf={src['tfidf_score']:.3f})"
            )
            lines.append(f"      {src['excerpt']}")
    return "\n".join(lines)


def build_index(
    pdf_path: Path,
    chunk_size: int = 150,
    overlap: int = 30,
    embedding_dim: int = 16,
    embedding_backend: str = "tfidf-svd",
) -> tuple[EmbeddingIndex, int, int, str]:
    """Load a PDF, chunk with page references, and construct the embedding index."""
    pages, pdf_backend = extract_text_from_pdf(pdf_path, backend="auto", strip_running_headers=True)
    chunks = create_chunks(pages, chunk_size=chunk_size, overlap=overlap, prefix="c")
    # Clamp embedding dimension to safe rank for very small user PDFs
    safe_dim = min(embedding_dim, max(1, len(chunks) - 1))
    index = EmbeddingIndex(chunks, embedding_dim=safe_dim, backend=embedding_backend)
    return index, len(pages), len(chunks), pdf_backend


def run_demo(index: EmbeddingIndex, top_k: int, show_sources: bool) -> None:
    """Run all 10 study-guide questions plus 5 out-of-document abstention checks."""
    print("\n=== Demo: 10 In-Document Test Questions ===")
    answered = 0
    for q in EVAL_QUESTIONS:
        res = answer_question(q.question, index, top_k=top_k)
        if not res["abstained"]:
            answered += 1
        print(f"\n[{q.id}] Q: {q.question}")
        print(format_qa_output(res, show_sources=show_sources))

    print("\n=== Demo: 5 Out-of-Document Abstention Checks ===")
    abstained = 0
    for i, q_text in enumerate(OUT_OF_DOCUMENT_QUESTIONS, start=1):
        res = answer_question(q_text, index, top_k=top_k)
        if res["abstained"]:
            abstained += 1
        print(f"\n[OOD{i}] Q: {q_text}")
        print(format_qa_output(res, show_sources=False))

    print(
        f"\nDemo Summary: Answered {answered}/{len(EVAL_QUESTIONS)} in-document questions | "
        f"Abstained on {abstained}/{len(OUT_OF_DOCUMENT_QUESTIONS)} out-of-document questions."
    )


def interactive_loop(
    index: EmbeddingIndex,
    top_k: int,
    show_sources: bool,
    llm_model: Optional[str],
) -> None:
    """Interactive terminal Q&A session."""
    print("\nReady! Ask a question about your notes (type 'sources on/off' or 'quit' to exit).")
    while True:
        try:
            user_q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Chat with Your Notes.")
            break
        if not user_q:
            continue
        low = user_q.lower()
        if low in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        if low == "sources on":
            show_sources = True
            print("Source passage excerpts enabled.")
            continue
        if low == "sources off":
            show_sources = False
            print("Source passage excerpts hidden.")
            continue

        res = answer_question(user_q, index, top_k=top_k)
        if llm_model and not res["abstained"]:
            res["answer"] = _generate_with_optional_llm(user_q, res, llm_model)
        print(format_qa_output(res, show_sources=show_sources))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mini Project 3: Chat with Your Notes")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to a text-based PDF file.")
    parser.add_argument("--question", type=str, default=None, help="Ask a single question and exit.")
    parser.add_argument("--demo", action="store_true", help="Run 10 test questions + 5 OOD checks.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of passages to retrieve (default: 3).")
    parser.add_argument("--chunk-size", type=int, default=150, help="Chunk size in words (default: 150).")
    parser.add_argument("--overlap", type=int, default=30, help="Overlap in words (default: 30).")
    parser.add_argument("--embedding-dim", type=int, default=16, help="Dense SVD embedding dimension (default: 16).")
    parser.add_argument(
        "--embedding-backend",
        choices=["tfidf-svd", "sentence-transformers"],
        default="tfidf-svd",
        help="Embedding backend (default: zero-dependency tfidf-svd).",
    )
    parser.add_argument("--show-sources", action="store_true", help="Print retrieved passage excerpts.")
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Optional Hugging Face seq2seq model (e.g. google/flan-t5-base) for generative answers.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading PDF: {args.pdf}")
    index, n_pages, n_chunks, pdf_backend = build_index(
        pdf_path=args.pdf,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        embedding_dim=args.embedding_dim,
        embedding_backend=args.embedding_backend,
    )
    print(
        f"Indexed {n_pages} pages into {n_chunks} chunks "
        f"(pdf={pdf_backend}, embeddings={index.backend}, dim={index.embedding_dim}, "
        f"chunk_size={args.chunk_size}w, overlap={args.overlap}w)."
    )

    if args.demo:
        run_demo(index, top_k=args.top_k, show_sources=args.show_sources)
        return

    if args.question is not None:
        res = answer_question(args.question, index, top_k=args.top_k)
        if args.llm_model and not res["abstained"]:
            res["answer"] = _generate_with_optional_llm(args.question, res, args.llm_model)
        print()
        print(format_qa_output(res, show_sources=args.show_sources))
        return

    interactive_loop(index, top_k=args.top_k, show_sources=args.show_sources, llm_model=args.llm_model)


if __name__ == "__main__":
    main()
