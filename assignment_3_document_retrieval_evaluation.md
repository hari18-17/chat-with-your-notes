# Assignment 3: Document Retrieval Evaluation

This report documents all six steps of **Assignment 3: Document Retrieval Evaluation** and summarizes the companion deliverables for **Mini Project 3: Chat with Your Notes**. All numbers, tables, charts, and sample answers below were produced directly by running [`generate_sample_pdf.py`](generate_sample_pdf.py), [`retrieval_eval.py`](retrieval_eval.py), [`chat_with_notes.py`](chat_with_notes.py), and [`mini_project_3_chat_with_your_notes.ipynb`](mini_project_3_chat_with_your_notes.ipynb) on Python 3.14.3 with zero external ML dependencies.

---

## 1. Sample PDF & Text Extraction

- **Sample PDF:** [`data/machine_learning_study_notes.pdf`](data/machine_learning_study_notes.pdf) (8 pages, 14.4 KB, generated reproducibly via [`generate_sample_pdf.py`](generate_sample_pdf.py) as PDF 1.4 with Type1 Helvetica fonts and FlateDecode streams).
- **Extractor:** `extract_text_from_pdf()` in [`retrieval_eval.py`](retrieval_eval.py) — pure-Python PDF parser (automatically delegates to `pypdf` if installed) that follows the `/Pages` tree in reading order, decompresses FlateDecode streams, decodes `BT`/`ET` text operators (`Tj`, `TJ`, `'`, `"`), and strips repeated running headers/footers (`Page X of Y` and module banners).
- **Total extracted text:** **8 pages**, **2,449 words** (after stripping repeated running headers/footers).

| Page | Module Topic | Words | Characters |
| :---: | :--- | ---: | ---: |
| 1 | Foundations of Machine Learning | 307 | 2,085 |
| 2 | Linear and Logistic Regression | 316 | 2,078 |
| 3 | Decision Trees and Ensemble Methods | 307 | 2,130 |
| 4 | Bias-Variance Tradeoff and Overfitting | 306 | 2,068 |
| 5 | Regularization and Optimization | 307 | 2,043 |
| 6 | Model Evaluation Metrics | 304 | 1,981 |
| 7 | Neural Networks and Backpropagation | 299 | 2,043 |
| 8 | Embeddings and Retrieval-Augmented Generation | 303 | 2,047 |

---

## 2. Page-Preserving Chunking

`create_chunks()` partitions each page independently using an overlapping sliding word window, ensuring every chunk carries an exact single-page citation (`page`), unique identifier (`chunk_id`), and word-offset span (`start_word`, `end_word`).

| Configuration | `chunk_size` (words) | `overlap` (words) | Stride | Total Chunks | Avg Words / Chunk |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Small** (`s_pXX_cYY`) | 60 | 15 | 45 | **55** | 57.3 |
| **Large** (`l_pXX_cYY`) | 150 | 30 | 120 | **24** | 122.0 |

---

## 3. Embeddings & Hybrid Retrieval

Each chunk and query is encoded into **two complementary representations** inside `EmbeddingIndex` (zero external dependencies):
1. **Dense Vector Embeddings (`tfidf-svd` / LSA, `dim = 16`):** Sublinear TF-IDF over stemmed unigrams + adjacent phrase bigrams (`vocab_size = 2,314`), compressed to 16 dimensions via exact **Jacobi symmetric eigendecomposition** of the chunk Gram matrix (`explained_variance = 43.8%` for Small, `81.8%` for Large), then L2-normalized to unit vectors.
2. **Sparse Lexical TF-IDF Vector:** L2-normalized TF-IDF vector retained to keep exact technical identifiers (`beta1`, `1e-8`, `0.50`, `L1`, `L2`, `k = 5`) sharp and to guard against out-of-document false positives.

**Ranking score:** `hybrid_score = 0.5 * dense_lsa_cosine + 0.5 * sparse_tfidf_cosine`.

> **Optional Neural Upgrade:** When running in Google Colab or a Python 3.10–3.12 environment with `sentence-transformers` installed, passing `--embedding-backend sentence-transformers` switches seamlessly to `all-MiniLM-L6-v2` neural embeddings.

---

## 4–6. Retrieval Results, Chunk Size Comparison & Answer Containment Audit

![Chunk Size Comparison Chart](results/chunk_size_comparison.svg)

### Aggregate Comparison (10 Test Questions)

| Metric | Small (`60w / 15o`) | Large (`150w / 30o`) | Key Observation |
| :--- | ---: | ---: | :--- |
| Total chunks | 55 | 24 | Small produces 2.3x more chunks |
| Page Hit@1 | **10/10** | **10/10** | Both retrieve the exact ground-truth page at rank 1 |
| Page Hit@3 | **10/10** | **10/10** | Perfect page recall in top 3 |
| **Full Answer in Top-1** | 5/10 | **9/10** | Small chunks split multi-sentence answers across boundaries |
| **Full Answer in Top-3** | **10/10** | **10/10** | Overlap enables top-3 context to recover all facts |
| **MRR** (page + ≥50% evidence) | 0.8833 | **1.0000** | Large always puts a rich supporting passage at rank 1 |
| Mean Top-1 Hybrid Sim | 0.5862 | **0.6095** | Slightly higher overall hybrid confidence for Large |
| Mean Top-1 Dense Sim | 0.8389 | **0.9269** | Higher variance retained in 16D LSA for 24 chunks |
| Mean Top-1 TF-IDF Sim | **0.3336** | 0.2920 | Small chunks achieve sharper lexical focus per chunk |

### Per-Question Retrieval & Answer Containment Log

Full tabular output is exported to [`results/retrieval_comparison.csv`](results/retrieval_comparison.csv) and [`results/retrieval_evaluation.json`](results/retrieval_evaluation.json).

| ID | Category | Exp | Small Top-1 (Hybrid) | Small Ans@1 | Small Ans@3 | Large Top-1 (Hybrid) | Large Ans@1 | Large Ans@3 |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1** | Factual / Numeric | p.1 | `s_p01_c05` (p.1, 0.481) | Yes (Full) | Yes (Full) | `l_p01_c02` (p.1, 0.571) | Yes (Full) | Yes (Full) |
| **Q2** | Formula / Mechanism | p.2 | `s_p02_c04` (p.2, 0.604) | Yes (Full) | Yes (Full) | `l_p02_c02` (p.2, 0.567) | Yes (Full) | Yes (Full) |
| **Q3** | Conceptual / Why | p.2 | `s_p02_c02` (p.2, 0.616) | **No** | Yes (Full) | `l_p02_c01` (p.2, 0.650) | Yes (Full) | Yes (Full) |
| **Q4** | Comparison | p.3 | `s_p03_c05` (p.3, 0.702) | Yes (Full) | Yes (Full) | `l_p03_c02` (p.3, 0.655) | Yes (Full) | Yes (Full) |
| **Q5** | Factual / Multi-part | p.4 | `s_p04_c05` (p.4, 0.693) | **No** | Yes (Full) | `l_p04_c02` (p.4, 0.674) | Yes (Full) | Yes (Full) |
| **Q6** | Comparison | p.5 | `s_p05_c02` (p.5, 0.526) | Partial (1/2) | Yes (Full) | `l_p05_c01` (p.5, 0.542) | Yes (Full) | Yes (Full) |
| **Q7** | Factual / Numeric | p.5 | `s_p05_c05` (p.5, 0.558) | Yes (Full) | Yes (Full) | `l_p05_c03` (p.5, 0.606) | Yes (Full) | Yes (Full) |
| **Q8** | Multi-sentence | p.6 | `s_p06_c02` (p.6, 0.621) | Yes (Full) | Yes (Full) | `l_p06_c01` (p.6, 0.609) | Yes (Full) | Yes (Full) |
| **Q9** | List / Multi-fact | p.7 | `s_p07_c06` (p.7, 0.565) | Partial (3/4) | Yes (Full) | `l_p07_c02` (p.7, 0.604) | Yes (Full) | Yes (Full) |
| **Q10** | Multi-part / Process | p.8 | `s_p08_c05` (p.8, 0.496) | Partial (4/5) | Yes (Full) | `l_p08_c02` (p.8, 0.618) | Partial (4/5) | Yes (Full) |

**Takeaway on Chunk Size Trade-off:**
- **Small chunks (`60w/15o`)** concentrate keywords into tighter vectors, yielding higher per-chunk TF-IDF cosine (`0.3336` vs. `0.2920`). However, they frequently cut multi-sentence explanations in half (`Q3`, `Q5`, `Q6`, `Q9`, `Q10`), dropping Top-1 full answer containment to **5/10**.
- **Large chunks (`150w/30o`)** preserve surrounding context and formulas together, boosting Top-1 full answer containment to **9/10** and MRR to **1.0000**. Both configurations reach **10/10** full answer containment when passing the **top 3** overlapping chunks into the generator.

---

## 7. Mini Project 3: Chat with Your Notes

[`chat_with_notes.py`](chat_with_notes.py) wraps the evaluated pipeline (using the winning **Large 150w/30o** chunking configuration) into an interactive Q&A tool that satisfies every required feature:
- Loads any text-based PDF (`--pdf path/to/file.pdf`) and accepts interactive or single-shot questions (`--question "..."`).
- Retrieves the top-*k* relevant passages with scores and chunk IDs (`--show-sources`).
- Generates grounded answers strictly from retrieved passages (zero-dependency extractive sentence selector by default; optional `--llm-model google/flan-t5-base` seq2seq hook when `transformers` is installed).
- Displays explicit inline and summary source page references (`[Page X]`).
- Returns exact abstention message `"I could not find this in the document"` whenever evidence fails the calibrated multi-signal guardrail (`hybrid >= 0.40`, `tfidf >= 0.14`, `token_overlap >= 0.35`, and `matched_tokens >= 2` for queries with 3+ content tokens).

### Important Insight: Why Hybrid Guardrails Matter for LSA Embeddings

During out-of-document testing, we observed a classic **LSA L2-renormalization pitfall**:
- `OOD5` (*"Which programming language was invented by Guido van Rossum for scripting?"*) shared a single word (`"language"`) with `"language model"` on Page 8.
- After projecting that tiny single-word vector into 16D LSA space and L2-normalizing it, the **dense cosine jumped to `0.997`**, even though **sparse TF-IDF cosine was only `0.074`** and **content-token overlap was `0.14` (1/7 words)**.
- Requiring both semantic **and** lexical grounding caught all **5/5** out-of-document queries with zero false refusals on the **10/10** in-document questions!

### Out-of-Document Abstention Verification

| ID | Unanswerable Question | Hybrid | Dense | TF-IDF | Overlap | Output |
| :---: | :--- | ---: | ---: | ---: | ---: | :--- |
| **OOD1** | What is the capital city of France? | 0.000 | 0.000 | 0.000 | 0.00 | `I could not find this in the document` |
| **OOD2** | Who won the 2022 FIFA World Cup final? | 0.413 | 0.749 | 0.077 | 0.33 | `I could not find this in the document` |
| **OOD3** | How many minutes does it take to bake sourdough bread at 230 degrees Celsius? | 0.000 | 0.000 | 0.000 | 0.00 | `I could not find this in the document` |
| **OOD4** | What were the main economic causes of the French Revolution in 1789? | 0.454 | 0.844 | 0.065 | 0.20 | `I could not find this in the document` |
| **OOD5** | Which programming language was invented by Guido van Rossum for scripting? | 0.535 | 0.997 | 0.074 | 0.14 | `I could not find this in the document` |

Complete sample answers with page references for all 10 in-document questions and 5 out-of-document questions are saved in [`results/sample_qa_results.json`](results/sample_qa_results.json) and rendered inside [`mini_project_3_chat_with_your_notes.ipynb`](mini_project_3_chat_with_your_notes.ipynb).
