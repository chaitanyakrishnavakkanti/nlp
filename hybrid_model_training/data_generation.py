import os
import random
from pathlib import Path

import pandas as pd


RANDOM_SEED = 42
random.seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


DISEASE_PROFILES = {
    "Bronchial Asthma": {
        "core_symptoms": ["cough", "chest_tightness", "breathlessness", "wheezing"],
        "optional_symptoms": ["fatigue", "high_fever"],
        "history": ["mild asthma", "seasonal asthma", "dust-triggered asthma"],
        "lifestyle": ["occasionally skips sleep", "exposed to dust", "low exercise tolerance"],
        "urgency": "Moderate",
    },
    "Diabetes": {
        "core_symptoms": ["fatigue", "weight_loss", "excessive_hunger", "frequent_urination"],
        "optional_symptoms": ["blurred_vision", "slow_healing_wounds"],
        "history": ["family history of diabetes", "prediabetes", "high blood sugar episodes"],
        "lifestyle": ["high sugar diet", "sedentary routine", "irregular meals"],
        "urgency": "Moderate",
    },
    "GERD": {
        "core_symptoms": ["stomach_pain", "acidity", "chest_burning", "nausea"],
        "optional_symptoms": ["ulcers_on_tongue", "bloating"],
        "history": ["acid reflux", "late-night meals", "gastritis"],
        "lifestyle": ["spicy diet", "frequent fast food", "late dinner habit"],
        "urgency": "Low",
    },
    "Chronic Cholestasis": {
        "core_symptoms": ["yellowish_skin", "dark_urine", "nausea", "loss_of_appetite"],
        "optional_symptoms": ["vomiting", "abdominal_pain"],
        "history": ["liver dysfunction", "bile duct issue", "recurrent jaundice"],
        "lifestyle": ["fat-heavy diet", "limited hydration", "low mobility"],
        "urgency": "High",
    },
    "Gastroenteritis": {
        "core_symptoms": ["vomiting", "nausea", "abdominal_pain", "diarrhea"],
        "optional_symptoms": ["fatigue", "fever"],
        "history": ["recent food poisoning", "sensitive stomach", "recent travel"],
        "lifestyle": ["ate street food", "poor hydration", "irregular eating schedule"],
        "urgency": "Moderate",
    },
    "Allergy": {
        "core_symptoms": ["continuous_sneezing", "chills", "watery_eyes", "skin_rash"],
        "optional_symptoms": ["itching", "cough"],
        "history": ["dust allergy", "pollen allergy", "allergic rhinitis"],
        "lifestyle": ["exposed to dust", "pet exposure", "seasonal pollen exposure"],
        "urgency": "Low",
    },
    "Fungal Infection": {
        "core_symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"],
        "optional_symptoms": ["redness", "burning_sensation"],
        "history": ["previous skin infection", "sweaty skin folds", "humid environment exposure"],
        "lifestyle": ["humid living conditions", "tight clothing", "poor skin dryness control"],
        "urgency": "Low",
    },
    "Drug Reaction": {
        "core_symptoms": ["skin_rash", "stomach_pain", "itching"],
        "optional_symptoms": ["vomiting", "swelling"],
        "history": ["recent antibiotic use", "history of medication sensitivity", "new painkiller use"],
        "lifestyle": ["self-medicates often", "inconsistent prescription use", "poor medication tracking"],
        "urgency": "Moderate",
    },
    "Peptic Ulcer Disease": {
        "core_symptoms": ["abdominal_pain", "vomiting", "loss_of_appetite", "acidity"],
        "optional_symptoms": ["nausea", "weight_loss"],
        "history": ["gastric ulcer", "long-term NSAID use", "chronic acidity"],
        "lifestyle": ["skips meals", "high tea intake", "spicy diet"],
        "urgency": "Moderate",
    },
    "Viral Fever": {
        "core_symptoms": ["high_fever", "fatigue", "headache", "body_pain"],
        "optional_symptoms": ["cough", "nausea"],
        "history": ["recent infection exposure", "weak immunity", "recent travel"],
        "lifestyle": ["poor sleep", "crowded commute", "low fluid intake"],
        "urgency": "Moderate",
    },
    "Migraine": {
        "core_symptoms": ["headache", "nausea", "light_sensitivity", "fatigue"],
        "optional_symptoms": ["vomiting", "blurred_vision"],
        "history": ["migraine history", "stress-related headaches", "family history of migraine"],
        "lifestyle": ["high screen time", "poor sleep", "stressful routine"],
        "urgency": "Low",
    },
    "Hypertension": {
        "core_symptoms": ["headache", "fatigue", "chest_pain", "dizziness"],
        "optional_symptoms": ["blurred_vision", "breathlessness"],
        "history": ["high blood pressure", "family history of hypertension", "cardiovascular risk"],
        "lifestyle": ["high salt diet", "sedentary routine", "chronic stress"],
        "urgency": "High",
    },
}


ALL_SYMPTOMS = sorted(
    {
        symptom
        for profile in DISEASE_PROFILES.values()
        for symptom in profile["core_symptoms"] + profile["optional_symptoms"]
    }
)


def _build_case_text(disease, profile):
    severity = random.choice(["mild", "moderate", "severe"])
    duration = random.choice(["1 day", "3 days", "1 week", "2 weeks"])
    history = random.choice(profile["history"])
    lifestyle = random.choice(profile["lifestyle"])

    selected_symptoms = list(profile["core_symptoms"])
    selected_symptoms += random.sample(
        profile["optional_symptoms"],
        k=random.randint(0, min(2, len(profile["optional_symptoms"]))),
    )
    random.shuffle(selected_symptoms)

    symptom_sentence = ", ".join(selected_symptoms[:-1]) + f", and {selected_symptoms[-1]}" if len(selected_symptoms) > 1 else selected_symptoms[0]
    text = (
        f"Patient reports {symptom_sentence}. "
        f"The symptoms are {severity} and have continued for {duration}. "
        f"Relevant history includes {history}. "
        f"Lifestyle context: {lifestyle}. "
        f"Expected urgency pattern: {profile['urgency']}."
    )

    return {
        "disease": disease,
        "text": text,
        "severity_label": severity,
        "duration_label": duration,
        "medical_history": history,
        "lifestyle": lifestyle,
        "urgency_label": profile["urgency"],
        "symptom_list": ", ".join(selected_symptoms),
    }


def generate_text_dataset(n_samples=6000):
    rows = []
    disease_names = list(DISEASE_PROFILES.keys())
    for _ in range(n_samples):
        disease = random.choice(disease_names)
        rows.append(_build_case_text(disease, DISEASE_PROFILES[disease]))
    return pd.DataFrame(rows)


def generate_tabular_dataset(n_samples=8000):
    rows = []
    disease_names = list(DISEASE_PROFILES.keys())
    for _ in range(n_samples):
        disease = random.choice(disease_names)
        profile = DISEASE_PROFILES[disease]
        selected_symptoms = set(profile["core_symptoms"])
        selected_symptoms.update(
            random.sample(
                profile["optional_symptoms"],
                k=random.randint(0, min(2, len(profile["optional_symptoms"]))),
            )
        )
        row = {symptom: 1 if symptom in selected_symptoms else 0 for symptom in ALL_SYMPTOMS}
        row["Disease"] = disease
        row["Urgency"] = profile["urgency"]
        rows.append(row)
    return pd.DataFrame(rows)


def save_datasets(text_samples=6000, tabular_samples=8000, output_dir=DATA_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text_df = generate_text_dataset(text_samples)
    tabular_df = generate_tabular_dataset(tabular_samples)

    text_path = output_dir / "clinical_text_dataset.csv"
    tabular_path = output_dir / "clinical_tabular_dataset.csv"
    text_df.to_csv(text_path, index=False)
    tabular_df.to_csv(tabular_path, index=False)

    summary_path = output_dir / "dataset_summary.txt"
    summary_path.write_text(
        "\n".join(
            [
                "Hybrid Training Dataset Summary",
                f"Text samples: {len(text_df)}",
                f"Tabular samples: {len(tabular_df)}",
                f"Disease classes: {len(DISEASE_PROFILES)}",
                f"Symptoms tracked: {len(ALL_SYMPTOMS)}",
                "Model architecture target: BERT + Clinical RoBERTa fusion",
            ]
        ),
        encoding="utf-8",
    )

    return {"text_path": str(text_path), "tabular_path": str(tabular_path), "summary_path": str(summary_path)}


if __name__ == "__main__":
    saved = save_datasets()
    for name, path in saved.items():
        print(f"{name}: {path}")
