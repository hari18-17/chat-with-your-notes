# Assignment 3 & Mini Project 3: Document Retrieval Evaluation & Chat with Your Notes

Complete deliverables for:
- **Assignment 3: Document Retrieval Evaluation** — Extract text from a PDF, create overlapping chunks with page references, generate dense vector embeddings (`TF-IDF + Truncated SVD / LSA`), retrieve top-*k* passages for 10 questions, compare two chunk sizes (`60w/15o` vs. `150w/30o`), and record whether retrieved passages contain the answer.
- **Mini Project 3: Chat with Your Notes** — Interactive question-answering tool for a study PDF with grounded answers, explicit source page citations, and strict abstention (`"I could not find this in the document"`) when evidence is insufficient.

## Files

- [`assignment_3_document_retrieval_evaluation.md`](assignment_3_document_retrieval_evaluation.md) — Complete report covering all 6 steps of Assignment 3, chunk-size comparison, per-question answer containment log, and Mini Project 3 abstention analysis.
- [`mini_project_3_chat_with_your_notes.ipynb`](mini_project_3_chat_with_your_notes.ipynb) — Executed, self-contained Jupyter notebook (Python standard library only) with inline SVG comparison chart, all 10 Q&A answers with page references, and 5 out-of-document abstention checks.
- [`generate_sample_pdf.py`](generate_sample_pdf.py) & [`data/machine_learning_study_notes.pdf`](data/machine_learning_study_notes.pdf) — Reproducible 8-page text-based sample study guide PDF (2,449 extracted words).
- [`retrieval_eval.py`](retrieval_eval.py) — Standalone evaluation script and reusable RAG core (pure-Python PDF parser with optional `pypdf` backend, 16D TF-IDF + Truncated SVD embeddings with optional `sentence-transformers` backend, hybrid retrieval, and SVG chart builder).
- [`chat_with_notes.py`](chat_with_notes.py) — Interactive CLI and single-shot Q&A tool (`--pdf`, `--question`, `--show-sources`, `--demo`, and optional `--llm-model google/flan-t5-base`).
- [`results/retrieval_comparison.csv`](results/retrieval_comparison.csv) & [`results/retrieval_evaluation.json`](results/retrieval_evaluation.json) — Side-by-side retrieval and answer-containment logs across both chunk sizes.
- [`results/sample_qa_results.json`](results/sample_qa_results.json) — Sample answers with page references for all 10 in-document questions and 5 out-of-document abstention checks.
- [`results/chunk_size_comparison.svg`](results/chunk_size_comparison.svg) — Two-panel vector chart comparing chunk sizes and hybrid similarity vs. out-of-document scores.

## Highlights

| Metric | Small (`60w / 15o`) | Large (`150w / 30o`) |
| :--- | ---: | ---: |
| Total chunks | 55 | 24 |
| Page Hit@1 / Hit@3 | 10/10 / 10/10 | 10/10 / 10/10 |
| **Full Answer in Top-1** | 5/10 | **9/10** |
| **Full Answer in Top-3** | **10/10** | **10/10** |
| **MRR** (page + ≥50% evidence) | 0.8833 | **1.0000** |

- **In-document Q&A:** `10/10` answered with exact source page numbers.
- **Out-of-document abstention:** `5/5` cleanly returned `"I could not find this in the document"`.

## How to Run (Zero Dependencies — Python 3.10–3.14 & Google Colab)

```powershell
python generate_sample_pdf.py
python retrieval_eval.py
python chat_with_notes.py --demo --show-sources
python chat_with_notes.py --question "What are the default values for Adam?" --show-sources
python chat_with_notes.py   # interactive Q&A (add --pdf path/to/notes.pdf for your own PDF)
```

Or open [`mini_project_3_chat_with_your_notes.ipynb`](mini_project_3_chat_with_your_notes.ipynb) directly in Jupyter, VS Code, or Google Colab (already executed with saved outputs).
