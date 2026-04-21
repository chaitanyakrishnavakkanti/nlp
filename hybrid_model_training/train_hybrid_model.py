import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from data_generation import DATA_DIR
from data_generation import save_datasets


BASE_DIR = Path(__file__).resolve().parent
SAVE_PATH = BASE_DIR
TABULAR_DATASET_PATH = DATA_DIR / "clinical_tabular_dataset.csv"


def load_or_create_tabular_dataset():
    if not TABULAR_DATASET_PATH.exists():
        save_datasets()
    return pd.read_csv(TABULAR_DATASET_PATH)


def main():
    df = load_or_create_tabular_dataset()
    feature_columns = [column for column in df.columns if column not in ["Disease", "Urgency"]]
    X = df[feature_columns]
    y = df["Disease"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )

    svm_model = SVC(kernel="rbf", probability=True, random_state=42)
    svm_model.fit(X_train, y_train)
    y_pred_svm = svm_model.predict(X_test)
    svm_acc = accuracy_score(y_test, y_pred_svm)

    rf_model = RandomForestClassifier(n_estimators=160, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, y_pred_rf)

    hybrid_model = VotingClassifier(
        estimators=[("svm", svm_model), ("rf", rf_model)],
        voting="soft",
        weights=[1, 2],
    )
    hybrid_model.fit(X_train, y_train)
    y_pred_hybrid = hybrid_model.predict(X_test)
    hybrid_acc = accuracy_score(y_test, y_pred_hybrid)

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Tracked symptoms: {len(feature_columns)}")
    print(f"Model 1 (SVM) Accuracy: {svm_acc:.4f}")
    print(f"Model 2 (Random Forest) Accuracy: {rf_acc:.4f}")
    print(f"Hybrid Model (Weighted Voting SVM + RF) Accuracy: {hybrid_acc:.4f}")
    print("\nHybrid classification report:")
    print(classification_report(y_test, y_pred_hybrid, target_names=label_encoder.classes_, zero_division=0))

    comparison_text = f"""
### Classical Hybrid Model Comparison Results
- Dataset: `clinical_tabular_dataset.csv`
- Disease classes: {len(label_encoder.classes_)}
- Training samples: {len(X_train)}
- Test samples: {len(X_test)}
- Model 1 (SVM): {svm_acc:.4f}
- Model 2 (Random Forest): {rf_acc:.4f}
- Hybrid Model (Weighted Voting SVM + RF): {hybrid_acc:.4f}

Project Positioning:
- This classical hybrid model is the lightweight baseline for structured symptom-to-disease prediction.
- It now trains on a larger generated medical dataset shared across the project.
- The advanced transformer pipeline in `train_transformer_hybrid.py` extends this with:
  - `bert-base-uncased` for general symptom semantics
  - Clinical RoBERTa (`allenai/biomed_roberta_base`) for domain-aware medical language
  - A fusion classifier that combines both embeddings into one hybrid clinical model

Presentation takeaway:
The project now contains both:
1. A classical machine learning hybrid baseline (SVM + Random Forest)
2. A transformer hybrid architecture (BERT + Clinical RoBERTa)

This makes the project stronger academically because it compares traditional ensembling
with a richer hybrid transformer workflow on a larger shared clinical dataset.
"""

    with open(os.path.join(SAVE_PATH, "classical_hybrid_comparison.txt"), "w", encoding="utf-8") as file:
        file.write(comparison_text.strip() + "\n")

    print("\nClassical hybrid baseline developed successfully and results saved.")


if __name__ == "__main__":
    main()
