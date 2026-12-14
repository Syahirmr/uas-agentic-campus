"""Offline 4-domain thesis classifier trainer and evaluator.

Trains TF-IDF + Calibrated LinearSVC strictly on the 200 ground-truth labeled
rows (Kelas 1-4) with SEED=42 and class_weight='balanced'. Never trains on the
936 unlabeled rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.text_utils import clean_text_for_classifier, clean_text_for_embedding

SEED = 42
MACRO_F1_MARGIN = 0.02

CLASS_LABELS: dict[int, str] = {
    1: "Sistem Cerdas, SPK, & Data Mining Terapan",
    2: "Keamanan Informasi, Kriptografi, & Jaringan Mobile",
    3: "Pemrosesan Bahasa Alami (NLP) & Text Mining",
    4: "Computer Vision, Grafika Citra, & Sistem Informasi",
}


def load_aligned_datasets(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw and cleaned CSVs and assert strict 1,136-row alignment."""
    raw_path = root / "data" / "raw" / "data_gabungan.csv"
    clean_path = root / "data" / "processed" / "data_clean.csv"
    raw_df = pd.read_csv(raw_path)
    clean_df = pd.read_csv(clean_path)

    if len(raw_df) != 1136 or len(clean_df) != 1136:
        raise ValueError(
            f"Expected 1136 rows in both CSVs, got raw={len(raw_df)}, clean={len(clean_df)}"
        )

    cols = ["No", "Judul", "Abstrak", "Kelas"]
    if not raw_df[cols].equals(clean_df[cols]):
        raise ValueError("Row/column misalignment detected between raw and processed CSVs")

    return raw_df, clean_df


def evaluate_candidate(
    texts: list[str], y: np.ndarray, skf: StratifiedKFold
) -> dict[str, object]:
    """Run 5-fold Stratified CV for TF-IDF + LinearSVC(class_weight='balanced')."""
    base_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("svc", LinearSVC(class_weight="balanced", random_state=SEED)),
        ]
    )
    cv_res = cross_validate(
        base_pipe, texts, y, cv=skf, scoring=["accuracy", "f1_macro"]
    )
    oof_preds = cross_val_predict(base_pipe, texts, y, cv=skf)
    report = classification_report(y, oof_preds, output_dict=True, zero_division=0)

    per_class_f1 = {
        str(k): {
            "domain": CLASS_LABELS[int(k)],
            "precision": round(float(report[str(k)]["precision"]), 4),
            "recall": round(float(report[str(k)]["recall"]), 4),
            "f1": round(float(report[str(k)]["f1-score"]), 4),
            "support": int(report[str(k)]["support"]),
        }
        for k in sorted(CLASS_LABELS)
    }

    return {
        "cv_accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
        "cv_accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
        "cv_macro_f1_mean": round(float(np.mean(cv_res["test_f1_macro"])), 4),
        "cv_macro_f1_std": round(float(np.std(cv_res["test_f1_macro"])), 4),
        "oof_accuracy": round(float(accuracy_score(y, oof_preds)), 4),
        "oof_macro_f1": round(float(f1_score(y, oof_preds, average="macro")), 4),
        "per_class": per_class_f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build calibrated 4-domain LinearSVC.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-train and overwrite existing artifacts (default behavior).",
    )
    _ = parser.parse_args()

    raw_df, clean_df = load_aligned_datasets(PROJECT_ROOT)

    labeled_mask = clean_df["Kelas"].notna()
    labeled_df = clean_df.loc[labeled_mask].copy()
    if len(labeled_df) != 200:
        raise ValueError(f"Expected 200 ground-truth labeled rows, found {len(labeled_df)}")

    y = labeled_df["Kelas"].astype(int).to_numpy()
    if set(np.unique(y).tolist()) != {1, 2, 3, 4}:
        raise ValueError(f"Unexpected class set: {np.unique(y).tolist()}")

    # Candidate A: Light-cleaned natural text (Judul + Abstrak)
    texts_a = [
        clean_text_for_classifier(
            clean_text_for_embedding(title, abstract), use_stemming=False
        )
        for title, abstract in zip(
            raw_df.loc[labeled_mask, "Judul"].tolist(),
            raw_df.loc[labeled_mask, "Abstrak"].tolist(),
        )
    ]

    # Candidate B: Pre-cleaned teks_bersih from data_clean.csv
    texts_b = labeled_df["teks_bersih"].fillna("").astype(str).tolist()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    metrics_a = evaluate_candidate(texts_a, y, skf)
    metrics_b = evaluate_candidate(texts_b, y, skf)

    f1_a = float(metrics_a["cv_macro_f1_mean"])
    f1_b = float(metrics_b["cv_macro_f1_mean"])
    f1_diff = round(f1_b - f1_a, 4)

    if f1_a >= f1_b - MACRO_F1_MARGIN:
        chosen_mode = "light_clean_natural"
        chosen_texts = texts_a
        chosen_metrics = metrics_a
        use_stemming = False
        selection_reason = (
            f"Candidate A (light_clean_natural) Macro-F1={f1_a:.4f} is within "
            f"{MACRO_F1_MARGIN:.2f} of Candidate B (teks_bersih) Macro-F1={f1_b:.4f} "
            f"(diff={f1_diff:+.4f}); chosen to eliminate train-serve skew and stemming overhead."
        )
    else:
        chosen_mode = "teks_bersih_cleaned"
        chosen_texts = texts_b
        chosen_metrics = metrics_b
        use_stemming = True
        selection_reason = (
            f"Candidate B (teks_bersih) outperformed Candidate A by {f1_diff:+.4f} (> {MACRO_F1_MARGIN:.2f})."
        )

    final_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(class_weight="balanced", random_state=SEED),
                    cv=5,
                    method="sigmoid",
                ),
            ),
        ]
    )
    final_pipeline.fit(chosen_texts, y)

    # Sanity check calibrated probabilities on a tiny slice
    probs = final_pipeline.predict_proba(chosen_texts[:3])
    if probs.shape != (3, 4) or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError(f"Unexpected predict_proba output shape/sum: {probs.shape}")

    artifacts_dir = PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "domain_classifier.joblib"
    metrics_path = artifacts_dir / "classifier_metrics.json"

    joblib.dump(final_pipeline, model_path)

    metrics_payload = {
        "seed": SEED,
        "total_corpus_rows": int(len(clean_df)),
        "trained_rows_ground_truth": int(len(labeled_df)),
        "unlabeled_rows_excluded": int(clean_df["Kelas"].isna().sum()),
        "cv_folds": 5,
        "chosen_text_mode": chosen_mode,
        "use_stemming": use_stemming,
        "selection_rule": f"Pick (A) if Macro-F1(A) >= Macro-F1(B) - {MACRO_F1_MARGIN:.2f}",
        "selection_reason": selection_reason,
        "pipeline_steps": [
            "TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)",
            "CalibratedClassifierCV(LinearSVC(class_weight='balanced', random_state=42), cv=5, method='sigmoid')",
        ],
        "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
        "chosen_metrics": chosen_metrics,
        "comparison": {
            "A_light_clean_natural": metrics_a,
            "B_teks_bersih": metrics_b,
            "macro_f1_diff_b_minus_a": f1_diff,
        },
    }
    metrics_path.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("=== CLASSIFIER BUILD COMPLETE ===")
    print(f"Chosen mode : {chosen_mode}")
    print(f"Reason      : {selection_reason}")
    print(f"Candidate A : acc={metrics_a['cv_accuracy_mean']:.4f}, macro_f1={metrics_a['cv_macro_f1_mean']:.4f}")
    print(f"Candidate B : acc={metrics_b['cv_accuracy_mean']:.4f}, macro_f1={metrics_b['cv_macro_f1_mean']:.4f}")
    print(f"Saved model : {model_path}")
    print(f"Saved report: {metrics_path}")


if __name__ == "__main__":
    main()
