"""Generate a clean, multi-page, text-based sample PDF for Assignment 3 & Mini Project 3.

Uses pure Python (standard library only, PDF 1.4 with Type1 Helvetica fonts and
FlateDecode-compressed content streams) so the output is compact, spec-compliant,
searchable, and readable by Adobe Reader, Chrome, pypdf, pdfplumber, PyMuPDF, and
the built-in pure-Python extractor in retrieval_eval.py.

Usage:
    python generate_sample_pdf.py
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Dict, List, Tuple

OUTPUT_PATH = Path(__file__).parent / "data" / "machine_learning_study_notes.pdf"

# US Letter dimensions in points (72 pt = 1 inch)
PAGE_W = 612
PAGE_H = 792
MARGIN_X = 54
CONTENT_W = PAGE_W - 2 * MARGIN_X

# Color palette (RGB normalized 0..1)
TEAL = (0.04, 0.45, 0.47)
TEAL_LIGHT = (0.91, 0.96, 0.96)
SLATE_DARK = (0.12, 0.16, 0.22)
SLATE_MID = (0.35, 0.41, 0.49)
BORDER = (0.78, 0.85, 0.86)
WHITE = (1.0, 1.0, 1.0)

# Study guide content: 8 focused pages covering ML & RAG fundamentals.
# Strictly WinAnsi-safe ASCII text ensures exact rendering and extraction across all PDF readers.
STUDY_PAGES: List[Dict[str, object]] = [
    {
        "page": 1,
        "section": "Module 1",
        "title": "Foundations of Machine Learning",
        "blocks": [
            ("h2", "1.1 Core Learning Paradigms"),
            (
                "p",
                "Machine learning builds mathematical models that infer patterns directly from data "
                "rather than relying on hand-coded rules. Three primary paradigms cover most modern "
                "applications. In supervised learning, every training example contains input features "
                "paired with a ground-truth label; tasks include classification (predicting discrete "
                "categories such as spam or legitimate email) and regression (predicting continuous "
                "values such as house prices). In unsupervised learning, the dataset has no labels, "
                "and algorithms uncover hidden structure through clustering (such as k-means) or "
                "dimensionality reduction (such as PCA). In reinforcement learning, an agent interacts "
                "with an environment, chooses actions, and maximizes cumulative reward over time.",
            ),
            ("h2", "1.2 Features, Labels, and Data Hygiene"),
            (
                "p",
                "An observation is typically represented as a feature vector x containing numeric or "
                "encoded categorical measurements, paired with a target label y. Before training begins, "
                "practitioners inspect missing values, duplicate rows, outliers, and unit mismatches. "
                "A critical pitfall is target leakage, which occurs when information unavailable at "
                "prediction time accidentally enters the training features, causing artificially high "
                "offline scores that collapse in production.",
            ),
            ("h2", "1.3 Dataset Splits and Generalization"),
            (
                "p",
                "To measure how well a model generalizes to unseen data, datasets are partitioned into "
                "three disjoint subsets. A common dataset split ratio is 70% training, 15% validation, "
                "and 15% testing for small-to-medium datasets, while very large datasets may use 90/5/5 "
                "or 98/1/1 splits. The training set fits model parameters such as weights and tree "
                "thresholds. The validation set guides hyperparameter tuning, architecture choices, and "
                "early stopping. The test set stays strictly locked until the very end to produce an "
                "unbiased final evaluation score.",
            ),
            (
                "box",
                "Key Takeaway: Always separate training, validation, and test data before scaling, "
                "imputation, or feature selection so preprocessing statistics never leak from evaluation sets.",
            ),
        ],
    },
    {
        "page": 2,
        "section": "Module 2",
        "title": "Linear and Logistic Regression",
        "blocks": [
            ("h2", "2.1 Linear Regression and Gradient Descent"),
            (
                "p",
                "Linear regression models a continuous target as a weighted sum of input features plus "
                "an intercept term: y_hat = w*x + b. Model fit is commonly evaluated using Mean Squared "
                "Error (MSE), which averages the squared differences between predictions and true targets. "
                "Small tabular problems can be solved analytically using Ordinary Least Squares (OLS) via "
                "the normal equation. For high-dimensional datasets, practitioners use iterative gradient "
                "descent, updating parameters opposite the loss gradient multiplied by a learning rate eta. "
                "Feature scaling (standardization or min-max normalization) is critical before running "
                "gradient descent because features with wildly different numeric scales create elongated "
                "loss contours that cause slow, oscillating, or unstable convergence.",
            ),
            ("h2", "2.2 Logistic Regression for Classification"),
            (
                "p",
                "Despite its name, logistic regression solves binary classification problems. It computes "
                "a linear score z = w*x + b and converts that unbounded score into a probability between "
                "0 and 1 using the sigmoid function: sigma(z) = 1 / (1 + e^(-z)). Large positive scores "
                "approach probability 1, large negative scores approach 0, and z = 0 maps exactly to 0.5. "
                "By default, logistic regression applies a decision threshold of 0.50: predictions at or "
                "above 0.50 map to the positive class, and values below 0.50 map to the negative class.",
            ),
            ("h2", "2.3 Binary Cross-Entropy and Threshold Tuning"),
            (
                "p",
                "Instead of MSE, logistic regression optimizes binary cross-entropy loss (log loss), which "
                "strongly penalizes confident wrong predictions and keeps the objective convex. When false "
                "negatives carry a higher real-world cost than false positives (for example, cancer screening "
                "or fraud detection), teams lower the probability threshold below 0.50 to raise recall at the "
                "expense of some precision. Multiclass problems extend this formulation with the softmax "
                "function and categorical cross-entropy loss.",
            ),
            (
                "box",
                "Key Formulas: MSE = (1/n) * sum((y_i - y_hat_i)^2)  |  "
                "Sigmoid: sigma(z) = 1 / (1 + e^(-z))  |  Default Threshold = 0.50",
            ),
        ],
    },
    {
        "page": 3,
        "section": "Module 3",
        "title": "Decision Trees and Ensemble Methods",
        "blocks": [
            ("h2", "3.1 Recursive Splitting and Impurity Criteria"),
            (
                "p",
                "Decision trees partition feature space through a hierarchy of axis-aligned if-else rules. "
                "At each internal node, the algorithm searches for the feature and threshold that produce "
                "the largest reduction in node impurity. Classification trees typically minimize either Gini "
                "impurity (G = 1 - sum(p_k^2)) or Shannon entropy (H = -sum(p_k * log2(p_k))), where p_k is "
                "the proportion of class k in the node. Regression trees choose splits that minimize variance "
                "or squared error inside each child branch. Unconstrained trees easily memorize noise, so "
                "hyperparameters such as max_depth, min_samples_leaf, and cost-complexity pruning limit depth.",
            ),
            ("h2", "3.2 Bagging and Random Forests"),
            (
                "p",
                "Single decision trees suffer from high variance: small changes in the training set can "
                "produce completely different splits. Bagging (bootstrap aggregating) trains many independent "
                "trees in parallel on random bootstrap samples drawn with replacement and averages their "
                "predictions (or takes a majority vote). Random Forest improves bagging further by "
                "considering only a random subset of features at each split, which decorrelates individual "
                "trees and substantially lowers variance without increasing bias.",
            ),
            ("h2", "3.3 Boosting and Sequential Error Correction"),
            (
                "p",
                "The key difference between Random Forest and Gradient Boosting lies in how trees are built "
                "and combined. Random Forest builds deep, independent trees in parallel using bagging to "
                "reduce variance, whereas Gradient Boosting builds shallow trees sequentially so each new "
                "tree fits the residual errors left by the preceding ensemble, primarily reducing bias. "
                "Modern gradient boosting libraries such as XGBoost, LightGBM, and CatBoost add learning-rate "
                "shrinkage, regularization penalties, and histogram-based split finding for strong accuracy "
                "and speed on structured tabular data.",
            ),
            (
                "box",
                "Comparison: Random Forest = parallel independent trees (bagging, variance reduction)  |  "
                "Gradient Boosting = sequential residual-fitting trees (boosting, bias reduction).",
            ),
        ],
    },
    {
        "page": 4,
        "section": "Module 4",
        "title": "Bias-Variance Tradeoff and Overfitting",
        "blocks": [
            ("h2", "4.1 Decomposing Prediction Error"),
            (
                "p",
                "Expected prediction error decomposes into three components: squared bias, variance, and "
                "irreducible noise. Bias measures systematic error caused by overly rigid model assumptions, "
                "such as fitting a straight line to curved data. Variance measures how sensitive a model's "
                "predictions are to fluctuations in the specific training sample. Irreducible noise stems "
                "from unmeasured variables or inherent randomness in the data and cannot be eliminated by "
                "any algorithm.",
            ),
            ("h2", "4.2 Underfitting Versus Overfitting"),
            (
                "p",
                "Underfitting occurs when a model has high bias and fails to capture the underlying trend; "
                "both training error and validation error remain high. Overfitting occurs when a model has "
                "high variance and memorizes training noise alongside genuine signal; training error is "
                "very low while validation error rises sharply. Plotting learning curves against training "
                "size or model complexity reveals this gap clearly: adding more training data primarily "
                "helps reduce high variance, whereas richer features or greater model capacity help reduce "
                "high bias.",
            ),
            ("h2", "4.3 Cross-Validation and Stratified Splitting"),
            (
                "p",
                "A single train-validation split can yield noisy performance estimates on small datasets. "
                "In k-fold cross-validation, the dataset is divided into k equal folds; the model trains k "
                "times using k - 1 folds and validates on the remaining held-out fold, averaging the final "
                "scores. Standard values are k = 5 or k = 10 folds, balancing compute cost against estimate "
                "stability. When class proportions are imbalanced (such as rare disease detection or fraud), "
                "stratified k-fold splitting should be used so every fold preserves the original class ratio "
                "instead of accidentally omitting minority examples.",
            ),
            (
                "box",
                "Diagnostic Rule: High train + high val error = Underfitting (High Bias)  |  "
                "Low train + high val error = Overfitting (High Variance)  |  Use k = 5 or k = 10 folds.",
            ),
        ],
    },
    {
        "page": 5,
        "section": "Module 5",
        "title": "Regularization and Optimization",
        "blocks": [
            ("h2", "5.1 L1, L2, and Elastic Net Regularization"),
            (
                "p",
                "Regularization discourages overly complex models by adding a penalty term scaled by a "
                "hyperparameter lambda to the training loss. L1 regularization (Lasso) adds the sum of "
                "absolute weight magnitudes (lambda * sum(|w_j|)), which encourages exact sparsity by "
                "driving unimportant feature weights all the way to zero and performing automatic feature "
                "selection. L2 regularization (Ridge) adds the sum of squared weights (lambda * sum(w_j^2)), "
                "which shrinks large weights smoothly toward zero without forcing them exactly to zero. "
                "Elastic Net combines both L1 and L2 penalties to handle correlated feature groups stably.",
            ),
            ("h2", "5.2 Gradient-Based Optimization Algorithms"),
            (
                "p",
                "Stochastic Gradient Descent (SGD) updates parameters using mini-batches rather than the "
                "entire dataset, enabling scalable training. Adding Momentum accumulates an exponentially "
                "weighted average of past gradients to smooth oscillations across steep ravines. RMSProp "
                "adapts each parameter's learning rate by dividing by a running root-mean-square of recent "
                "squared gradients. The Adam optimizer combines momentum and RMSProp adaptive scaling; its "
                "typical default hyperparameters are beta1 = 0.9, beta2 = 0.999, and epsilon = 1e-8 for "
                "numerical stability.",
            ),
            ("h2", "5.3 Dropout and Early Stopping"),
            (
                "p",
                "Deep neural networks also rely on implicit and structural regularizers. Dropout randomly "
                "sets a fraction p of layer activations to zero during each training step, preventing neurons "
                "from co-adapting and acting like an approximate ensemble of thinned sub-networks. Early "
                "stopping monitors validation loss after each epoch and halts training when no improvement "
                "occurs for a configured patience window, restoring the best checkpoint observed so far.",
            ),
            (
                "box",
                "Adam Defaults: beta1 = 0.9  |  beta2 = 0.999  |  epsilon = 1e-8  |  "
                "L1 (Lasso) = exact zero sparsity  |  L2 (Ridge) = smooth weight shrinkage.",
            ),
        ],
    },
    {
        "page": 6,
        "section": "Module 6",
        "title": "Model Evaluation Metrics",
        "blocks": [
            ("h2", "6.1 Confusion Matrix and Accuracy Pitfalls"),
            (
                "p",
                "Classification predictions fall into four counts inside a confusion matrix: True Positives "
                "(TP), False Positives (FP), True Negatives (TN), and False Negatives (FN). Overall accuracy "
                "equals (TP + TN) / total, which is intuitive when classes are balanced. However, accuracy "
                "can be seriously misleading on imbalanced classification datasets. For example, if only 1% "
                "of transactions are fraudulent, a naive model that predicts legitimate for every transaction "
                "still achieves 99% accuracy while catching zero fraud cases.",
            ),
            ("h2", "6.2 Precision, Recall, F1, and Curve Metrics"),
            (
                "p",
                "Instead of relying solely on accuracy for imbalanced problems, practitioners prefer "
                "Precision, Recall, F1-score, and Precision-Recall AUC (PR-AUC). Precision = TP / (TP + FP) "
                "measures how often positive predictions are truly correct, which matters when false alarms "
                "are costly. Recall = TP / (TP + FN) measures what fraction of actual positives the model "
                "successfully finds. The F1-score is the harmonic mean of precision and recall: "
                "F1 = 2 * (P * R) / (P + R). ROC-AUC tracks true positive rate against false positive rate "
                "across all thresholds, whereas PR-AUC focuses specifically on positive-class quality and "
                "remains informative under severe class skew.",
            ),
            ("h2", "6.3 Regression Metrics"),
            (
                "p",
                "Continuous predictions use error magnitudes rather than class counts. Mean Absolute Error "
                "(MAE) averages |y - y_hat| and treats all errors linearly, making it robust to outliers. "
                "Root Mean Squared Error (RMSE) takes the square root of MSE, keeping the original target "
                "units while penalizing large errors more heavily. R-squared (coefficient of determination) "
                "measures the proportion of target variance explained by the model compared with a constant "
                "mean baseline, where 1.0 indicates a perfect fit and 0.0 matches the mean baseline.",
            ),
            (
                "box",
                "Metric Guide: Imbalanced classes -> Precision, Recall, F1, PR-AUC (avoid raw accuracy).  |  "
                "Regression -> MAE (outlier-robust), RMSE (penalizes big errors), R-squared.",
            ),
        ],
    },
    {
        "page": 7,
        "section": "Module 7",
        "title": "Neural Networks and Backpropagation",
        "blocks": [
            ("h2", "7.1 Layers and Nonlinear Activation Functions"),
            (
                "p",
                "A multilayer perceptron (MLP) stacks dense linear layers separated by nonlinear activation "
                "functions. Without nonlinear activations, stacking linear layers collapses algebraically "
                "into a single linear transformation. ReLU (f(x) = max(0, x)) is the default hidden-layer "
                "activation because it computes quickly and reduces saturation on positive inputs; Leaky "
                "ReLU introduces a small negative slope (such as 0.01) to prevent permanently dead neurons. "
                "Sigmoid outputs values in (0, 1) for binary output heads, Tanh outputs values in (-1, 1), "
                "and Softmax converts output logits into a normalized probability distribution summing to 1.",
            ),
            ("h2", "7.2 Forward Pass and Backpropagation"),
            (
                "p",
                "During the forward pass, inputs flow layer by layer to compute predictions and a scalar "
                "loss value. Backpropagation then applies the calculus chain rule backward from the output "
                "loss to every weight and bias in the network, computing exact partial derivatives in a "
                "single reverse sweep. An optimizer such as SGD or Adam consumes these gradients to update "
                "network parameters iteratively across mini-batches and epochs.",
            ),
            ("h2", "7.3 Stabilizing Deep Gradient Flow"),
            (
                "p",
                "Deep networks face two classic optimization hazards: vanishing gradients, where repeated "
                "multiplication by small derivatives shrinks early-layer updates toward zero, and exploding "
                "gradients, where large derivatives blow up weights to NaN values. Key techniques that help "
                "prevent vanishing or exploding gradients include using ReLU-family activations instead of "
                "saturating sigmoids, Xavier (Glorot) or He weight initialization, batch normalization or "
                "layer normalization, residual skip connections, and gradient clipping (capping gradient "
                "norms above a fixed threshold such as 1.0 or 5.0).",
            ),
            (
                "box",
                "Gradient Stability Checklist: ReLU/Leaky ReLU + He/Xavier initialization + "
                "Batch/Layer Normalization + Residual skip connections + Gradient clipping.",
            ),
        ],
    },
    {
        "page": 8,
        "section": "Module 8",
        "title": "Embeddings and Retrieval-Augmented Generation",
        "blocks": [
            ("h2", "8.1 Dense Embeddings and Cosine Similarity"),
            (
                "p",
                "Information retrieval transforms text passages and user queries into numerical vector "
                "embeddings that represent meaning and topical similarity. Two vectors u and v are commonly "
                "compared using cosine similarity: cos(u, v) = (u dot v) / (||u|| * ||v||), which ranges from "
                "-1 to 1 (or 0 to 1 for non-negative sparse weights). Because cosine similarity compares "
                "angle rather than raw length, it prevents long passages from dominating short relevant "
                "passages purely because they contain more words.",
            ),
            ("h2", "8.2 Chunking Strategies and Retrieval Evaluation"),
            (
                "p",
                "Long documents must be split into smaller chunks before embedding so the retriever can "
                "pinpoint exact supporting facts and keep page references accurate. Overlapping sliding "
                "windows preserve context when an explanation spans chunk boundaries. Small chunks increase "
                "precision for narrow facts but may split multi-sentence answers, whereas larger chunks keep "
                "broader context but can dilute keyword specificity. Retrieval quality is measured using "
                "Hit@k (whether at least one relevant passage appears in the top k results), Recall@k, and "
                "Mean Reciprocal Rank (MRR = average of 1 / rank of the first relevant result).",
            ),
            ("h2", "8.3 RAG Pipeline and Grounded Abstention"),
            (
                "p",
                "Retrieval-Augmented Generation (RAG) grounds language model answers in external documents "
                "rather than relying solely on memorized parameters. A RAG pipeline consists of four main "
                "stages: (1) index the source document into embedded chunks with metadata, (2) retrieve the "
                "most relevant passages for a query, (3) augment the prompt or answer context with those "
                "retrieved passages, and (4) generate a grounded response citing source page numbers. When "
                "retrieved evidence is insufficient or falls below the similarity threshold, the system must "
                "abstain from guessing and explicitly return: I could not find this in the document.",
            ),
            (
                "box",
                "Four RAG Stages: 1. Index  ->  2. Retrieve  ->  3. Augment  ->  4. Generate (with page "
                "citations)  |  Low evidence -> Return: \"I could not find this in the document\"",
            ),
        ],
    },
]


def _escape_pdf_text(text: str) -> str:
    """Escape special characters for PDF literal strings."""
    return (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def _approx_char_width(ch: str, bold: bool = False) -> float:
    """Approximate Helvetica glyph width in em units for clean line wrapping."""
    if ch == " ":
        return 0.28
    if ch in "ilIj|.,:;'!":
        return 0.28
    if ch in "frt()[]{}-/\"":
        return 0.36
    if ch in "mwMW":
        return 0.86 if not bold else 0.90
    if ch.isupper():
        return 0.68 if not bold else 0.72
    if ch.isdigit():
        return 0.56
    return 0.52 if not bold else 0.56


def _measure_text(text: str, font_size: float, bold: bool = False) -> float:
    return sum(_approx_char_width(c, bold=bold) for c in text) * font_size


def _wrap_text(text: str, max_width: float, font_size: float, bold: bool = False) -> List[str]:
    """Greedy word wrapper tuned for Helvetica font metrics."""
    words = text.split()
    lines: List[str] = []
    current: List[str] = []
    for word in words:
        candidate = " ".join(current + [word])
        if not current or _measure_text(candidate, font_size, bold=bold) <= max_width:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines


def _render_page_stream(page_data: Dict[str, object], total_pages: int) -> bytes:
    """Build a styled PDF content stream for a single study guide page."""
    cmds: List[str] = []
    page_num = int(page_data["page"])
    section = str(page_data["section"])
    title = str(page_data["title"])
    blocks = page_data["blocks"]

    def set_fill_rgb(rgb: Tuple[float, float, float]) -> None:
        cmds.append(f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg")

    def set_stroke_rgb(rgb: Tuple[float, float, float]) -> None:
        cmds.append(f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} RG")

    def draw_text(font: str, size: float, x: float, y: float, text: str, rgb: Tuple[float, float, float]) -> None:
        set_fill_rgb(rgb)
        cmds.append(
            f"BT /{font} {size:.1f} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm ({_escape_pdf_text(text)}) Tj ET"
        )

    # Top accent banner
    set_fill_rgb(TEAL)
    cmds.append(f"0 {PAGE_H - 12:.2f} {PAGE_W:.2f} 12 re f")

    # Section tag & document subtitle
    draw_text("F2", 9.5, MARGIN_X, PAGE_H - 42, f"MACHINE LEARNING STUDY NOTES  |  {section.upper()}", TEAL)
    draw_text("F2", 20.0, MARGIN_X, PAGE_H - 68, title, SLATE_DARK)

    # Rule under title
    set_stroke_rgb(BORDER)
    cmds.append(f"1 w {MARGIN_X:.2f} {PAGE_H - 80:.2f} m {PAGE_W - MARGIN_X:.2f} {PAGE_H - 80:.2f} l S")

    y = PAGE_H - 110.0

    for kind, text in blocks:  # type: ignore[misc]
        if kind == "h2":
            y -= 8.0
            draw_text("F2", 12.5, MARGIN_X, y, text, TEAL)
            y -= 18.0
        elif kind == "p":
            lines = _wrap_text(text, CONTENT_W, 10.2, bold=False)
            for line in lines:
                draw_text("F1", 10.2, MARGIN_X, y, line, SLATE_DARK)
                y -= 14.8
            y -= 10.0
        elif kind == "box":
            y -= 6.0
            pad_x = 12.0
            pad_y = 10.0
            lines = _wrap_text(text, CONTENT_W - 2 * pad_x, 9.6, bold=False)
            line_h = 13.8
            box_h = len(lines) * line_h + 2 * pad_y
            box_bottom = y - box_h + 10.0
            set_fill_rgb(TEAL_LIGHT)
            cmds.append(f"{MARGIN_X:.2f} {box_bottom:.2f} {CONTENT_W:.2f} {box_h:.2f} re f")
            set_fill_rgb(TEAL)
            cmds.append(f"{MARGIN_X:.2f} {box_bottom:.2f} 3.5 {box_h:.2f} re f")
            ty = box_bottom + box_h - pad_y - 9.0
            for line in lines:
                draw_text("F2", 9.4, MARGIN_X + pad_x, ty, line, SLATE_DARK)
                ty -= line_h
            y = box_bottom - 14.0

    # Footer separator and page number
    set_stroke_rgb(BORDER)
    cmds.append(f"0.7 w {MARGIN_X:.2f} 46 m {PAGE_W - MARGIN_X:.2f} 46 l S")
    draw_text("F1", 8.5, MARGIN_X, 30, "Assignment 3 & Mini Project 3  |  Sample Study Document", SLATE_MID)
    page_label = f"Page {page_num} of {total_pages}"
    label_w = _measure_text(page_label, 8.5, bold=False)
    draw_text("F2", 8.5, PAGE_W - MARGIN_X - label_w, 30, page_label, SLATE_MID)

    return ("\n".join(cmds) + "\n").encode("latin-1")


def build_pdf(pages: List[Dict[str, object]], output_path: Path) -> Path:
    """Assemble a valid PDF 1.4 file with cross-reference table and FlateDecode streams."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    objects: List[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)  # 1-indexed PDF object number

    # Object 1: Catalog, Object 2: Pages (placeholders patched below)
    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")

    # Standard Type1 fonts (built into every PDF viewer)
    font_regular_id = add_obj(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )
    font_bold_id = add_obj(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
    )

    page_ids: List[int] = []
    total_pages = len(pages)

    for page_data in pages:
        raw_stream = _render_page_stream(page_data, total_pages=total_pages)
        compressed = zlib.compress(raw_stream, level=9)
        content_body = (
            f"<< /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + compressed
            + b"\nendstream"
        )
        content_id = add_obj(content_body)
        page_body = (
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 {PAGE_W} {PAGE_H}] "
            f"/Resources << /Font << /F1 {font_regular_id} 0 R /F2 {font_bold_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(add_obj(page_body))

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [ {kids_str} ] /Count {len(page_ids)} >>".encode("ascii")
    )

    # Document metadata info dictionary
    info_id = add_obj(
        b"<< /Title (Machine Learning Study Notes) "
        b"/Author (Assignment 3 & Mini Project 3) "
        b"/Subject (Document Retrieval Evaluation and RAG Sample PDF) >>"
    )

    # Write PDF header, objects, xref table, and trailer
    buf = bytearray()
    buf.extend(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]  # object 0 free entry

    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R /Info {info_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )

    output_path.write_bytes(bytes(buf))
    return output_path


if __name__ == "__main__":
    pdf_path = build_pdf(STUDY_PAGES, OUTPUT_PATH)
    size_kb = pdf_path.stat().st_size / 1024
    print(f"Generated sample PDF: {pdf_path} ({len(STUDY_PAGES)} pages, {size_kb:.1f} KB)")
