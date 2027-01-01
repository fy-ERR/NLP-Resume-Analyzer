"""
Module 2: Resume Industry / Job Category Classifier
Course: BAXI 3413 Natural Language Processing
Description:
    Trains and compares TF-IDF + LogisticRegression vs. calibrated LinearSVC
    models on snehaanbhawal/resume-dataset (Resume.csv), saves the best model
    and evaluation artifacts (metrics JSON + confusion matrix PNG), and exposes
    a cached predict_category() helper returning top-K predictions with
    confidence percentages.
"""

import pandas as pd
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

# Support both package imports (from src.classifier import ...) and direct runs
try:
    from src.parser import clean_text_for_ml
except ImportError:
    from parser import clean_text_for_ml

DEFAULT_MODEL_PATH = os.path.join("models", "resume_classifier.joblib")
DEFAULT_METRICS_PATH = os.path.join("models", "classifier_metrics.json")
DEFAULT_CM_PATH = os.path.join("models", "confusion_matrix.png")

_ARTIFACT_CACHE: dict = {}


def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    """Loads Resume.csv, drops invalid rows, and applies parser.clean_text_for_ml."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {"Resume_str", "Category"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns {required_cols}. Found: {list(df.columns)}")

    df = df.dropna(subset=["Resume_str", "Category"]).copy()
    df["Category"] = df["Category"].astype(str).str.strip()
    df["Resume_str"] = df["Resume_str"].astype(str)

    # Remove exact duplicate resume texts to reduce inflated validation scores
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Resume_str"]).copy()
    if len(df) < before_dedup:
        print(f"Dropped {before_dedup - len(df)} duplicate resume rows.")

    print(f"Cleaning {len(df)} resumes with clean_text_for_ml()...")
    df["clean_text"] = df["Resume_str"].apply(clean_text_for_ml)
    df = df[df["clean_text"].str.len() > 0].copy()

    print(f"Prepared {len(df)} resumes across {df['Category'].nunique()} categories.")
    return df


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Creates TF-IDF pipelines for LogisticRegression and calibrated LinearSVC."""
    tfidf_params = dict(
        max_features=15000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )

    return {
        "LogisticRegression": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "CalibratedLinearSVC": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", CalibratedClassifierCV(
                estimator=LinearSVC(
                    class_weight="balanced",
                    random_state=42,
                ),
                cv=5,
            )),
        ]),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: list[str],
    output_path: str,
    model_name: str,
) -> None:
    """Saves a labeled confusion matrix PNG (headless-safe for presentations)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Info] matplotlib not installed; skipping confusion matrix PNG.")
        return

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=f"Resume Classifier Confusion Matrix ({model_name})",
        ylabel="Actual Category",
        xlabel="Predicted Category",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    fontsize=6,
                    color="white" if cm[i, j] > thresh else "black",
                )

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"Saved confusion matrix plot to: {output_path}")


def print_top_confused_pairs(
    cm: np.ndarray,
    class_names: list[str],
    top_n: int = 8,
) -> list[dict]:
    """Prints and returns the most frequent off-diagonal misclassifications."""
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append({
                    "actual": class_names[i],
                    "predicted": class_names[j],
                    "count": int(cm[i, j]),
                })

    pairs.sort(key=lambda x: x["count"], reverse=True)
    print(f"\nTop {min(top_n, len(pairs))} Confused Pairs:")
    for item in pairs[:top_n]:
        print(f"  {item['actual']} -> {item['predicted']}: {item['count']}")
    return pairs[:top_n]


def train_and_evaluate(
    csv_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
    metrics_path: str = DEFAULT_METRICS_PATH,
    cm_path: str = DEFAULT_CM_PATH,
) -> dict:
    """Trains candidate models, evaluates on a stratified holdout set, and saves the winner."""
    df = load_and_prepare_data(csv_path)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Category"])
    class_names = [str(c) for c in label_encoder.classes_]

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    print(f"Split: {len(X_train)} train | {len(X_test)} test\n")

    pipelines = build_candidate_pipelines()
    comparison = {}
    best_name = None
    best_score = -1.0
    best_pipeline = None
    best_preds = None

    for name, pipe in pipelines.items():
        print(f"Training {name}...")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro")
        weighted_f1 = f1_score(y_test, preds, average="weighted")

        comparison[name] = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
        }
        print(
            f"  Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f}"
        )

        if macro_f1 > best_score:
            best_score = macro_f1
            best_name = name
            best_pipeline = pipe
            best_preds = preds

    print(f"\nSelected best model (by Macro-F1): {best_name}")
    print("\nClassification Report:")
    print(classification_report(y_test, best_preds, target_names=class_names, digits=3))

    cm = confusion_matrix(y_test, best_preds)
    top_confused = print_top_confused_pairs(cm, class_names, top_n=8)
    save_confusion_matrix_plot(cm, class_names, cm_path, best_name)

    report_dict = classification_report(
        y_test, best_preds, target_names=class_names, output_dict=True
    )

    metrics_payload = {
        "best_model": best_name,
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "num_categories": len(class_names),
        "categories": class_names,
        "model_comparison": comparison,
        "top_confused_pairs": top_confused,
        "classification_report": report_dict,
    }

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    artifact = {
        "pipeline": best_pipeline,
        "label_encoder": label_encoder,
        "model_name": best_name,
        "classes": class_names,
        "metrics": comparison[best_name],
    }
    joblib.dump(artifact, model_path)
    _ARTIFACT_CACHE[model_path] = artifact
    print(f"\nSaved best model artifact to: {model_path}")

    os.makedirs(os.path.dirname(metrics_path) or ".", exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved metrics JSON to: {metrics_path}")

    return metrics_payload


def load_classifier(model_path: str = DEFAULT_MODEL_PATH) -> dict:
    """Loads and caches the trained model artifact."""
    if model_path not in _ARTIFACT_CACHE:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Trained model not found at '{model_path}'. "
                "Run classifier.py first to train and save the model."
            )
        _ARTIFACT_CACHE[model_path] = joblib.load(model_path)
    return _ARTIFACT_CACHE[model_path]


def predict_category(
    text: str,
    top_k: int = 3,
    is_cleaned: bool = False,
    model_path: str = DEFAULT_MODEL_PATH,
) -> dict:
    """
    Predicts the top-K industry categories for a resume.

    Args:
        text: Either raw resume text (is_cleaned=False) or
              parsed["ml_clean_text"] from parser.py (is_cleaned=True).
        top_k: Number of top categories to return.
        is_cleaned: Set True if passing parser["ml_clean_text"] directly.
        model_path: Path to saved joblib artifact.

    Returns:
        {
            "predicted_category": str,
            "confidence": float (0-100),
            "top_k": [{"category": str, "confidence": float}, ...],
            "model_name": str,
        }
    """
    if not text or not text.strip():
        raise ValueError("Input resume text is empty.")

    clean_text = text.strip() if is_cleaned else clean_text_for_ml(text)
    if not clean_text:
        raise ValueError("No meaningful words left after text preprocessing.")

    artifact = load_classifier(model_path)
    pipeline = artifact["pipeline"]
    label_encoder = artifact["label_encoder"]

    probs = pipeline.predict_proba([clean_text])[0]
    k = max(1, min(top_k, len(probs)))
    top_indices = np.argsort(probs)[::-1][:k]

    top_predictions = [
        {
            "category": str(label_encoder.inverse_transform([idx])[0]),
            "confidence": round(float(probs[idx]) * 100, 2),
        }
        for idx in top_indices
    ]

    return {
        "predicted_category": top_predictions[0]["category"],
        "confidence": top_predictions[0]["confidence"],
        "top_k": top_predictions,
        "model_name": artifact["model_name"],
    }


# --- Quick Local Train & End-to-End Integration Test ---
if __name__ == "__main__":
    csv_path = "Resume.csv"  # Update path if stored under data/Resume.csv
    train_and_evaluate(csv_path)

    # Integration check: parser.py -> classifier.py using 81761658.pdf if present
    sample_pdf = "sample_resume_data_analyst.pdf"
    if os.path.exists(sample_pdf):
        try:
            from src.parser import parse_resume
        except ImportError:
            from parser import parse_resume

        parsed = parse_resume(sample_pdf)
        pred = predict_category(parsed["ml_clean_text"], top_k=3, is_cleaned=True)
        print(f"\n=== Integration Test: {sample_pdf} ===")
        print(f"Predicted: {pred['predicted_category']} ({pred['confidence']:.2f}%)")
        print("Top 3:", pred["top_k"])