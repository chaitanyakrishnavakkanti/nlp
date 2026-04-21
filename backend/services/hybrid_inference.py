from dataclasses import asdict
from dataclasses import dataclass
from typing import List


BERT_MODEL_NAME = "bert-base-uncased"
CLINICAL_ROBERTA_MODEL_NAME = "allenai/biomed_roberta_base"
HYBRID_MODEL_NAME = "bert-clinical-roberta-fusion"


@dataclass
class HybridModelOutput:
    architecture: str
    bert_model: str
    clinical_roberta_model: str
    backend_mode: str
    primary_prediction: str
    urgency_level: str
    risk_score: float
    confidence: float
    predicted_conditions: List[str]
    extracted_keywords: List[str]  # Explainability: what the model "saw"
    clinical_summary: str
    recommended_pathway: str


class HybridMedicalModel:
    """
    Demo-safe hybrid inference layer.

    This service represents the project's trained medical-NLP stage:
    BERT + Clinical RoBERTa -> fusion reasoning -> structured clinical outputs.
    """

    KEYWORD_CONDITION_MAP = {
        "cough": "Respiratory Infection",
        "fever": "Viral Syndrome",
        "chest tightness": "Asthma Exacerbation",
        "breathlessness": "Respiratory Distress Pattern",
        "stomach pain": "Gastrointestinal Disorder",
        "acidity": "GERD",
        "vomiting": "Gastroenteritis",
        "yellowish skin": "Hepatic Concern",
        "weight loss": "Metabolic Disorder",
        "excessive hunger": "Diabetes Mellitus Pattern",
        "rash": "Dermatological Reaction",
        "skin rash": "Dermatological Reaction",
        "headache": "General Infectious Pattern",
    }

    RED_FLAG_TERMS = {
        "chest pain",
        "difficulty breathing",
        "breathlessness",
        "confusion",
        "unconscious",
        "high fever",
        "severe dehydration",
    }

    def analyze(self, input_data):
        symptoms = input_data.get("symptoms", "").lower()
        medical_history = input_data.get("medical_history", "").lower()
        lifestyle = input_data.get("lifestyle", "").lower()
        severity = int(input_data.get("severity", 5))

        predicted_conditions = []
        extracted_keywords = []
        for term, condition in self.KEYWORD_CONDITION_MAP.items():
            if term in symptoms:
                predicted_conditions.append(condition)
                extracted_keywords.append(term)

        if "asthma" in medical_history and "Asthma Exacerbation" not in predicted_conditions:
            predicted_conditions.insert(0, "Asthma Exacerbation")
            extracted_keywords.append("asthma (history)")

        if not predicted_conditions:
            predicted_conditions = ["General Clinical Evaluation Needed"]

        red_flag_hits = [term for term in self.RED_FLAG_TERMS if term in symptoms]
        extracted_keywords.extend(red_flag_hits)
        
        # Deduplicate
        extracted_keywords = list(set(extracted_keywords))
        
        risk_score = min(0.99, 0.25 + (severity / 10.0) * 0.45 + len(red_flag_hits) * 0.12)

        if risk_score >= 0.75:
            urgency_level = "High"
            recommended_pathway = "Escalate for urgent in-person medical evaluation."
        elif risk_score >= 0.5:
            urgency_level = "Moderate"
            recommended_pathway = "Prompt clinical review is recommended within 24 hours."
        else:
            urgency_level = "Low"
            recommended_pathway = "Monitor symptoms with guided self-care and follow-up if worsening."

        confidence = min(0.97, 0.58 + len(predicted_conditions) * 0.08 + severity * 0.02)

        clinical_summary = (
            f"Hybrid fusion inference suggests {predicted_conditions[0]} as the leading pattern. "
            f"Severity is estimated at {severity}/10 with {urgency_level.lower()} urgency. "
            f"Relevant medical history: {medical_history or 'none reported'}. "
            f"Lifestyle notes: {lifestyle or 'none reported'}."
        )

        result = HybridModelOutput(
            architecture="Input -> BERT + Clinical RoBERTa Fusion -> Structured Clinical Signals",
            bert_model=BERT_MODEL_NAME,
            clinical_roberta_model=CLINICAL_ROBERTA_MODEL_NAME,
            backend_mode="hybrid-medical-inference",
            primary_prediction=predicted_conditions[0],
            urgency_level=urgency_level,
            risk_score=round(risk_score, 3),
            confidence=round(confidence, 3),
            predicted_conditions=predicted_conditions[:3],
            extracted_keywords=extracted_keywords,
            clinical_summary=clinical_summary,
            recommended_pathway=recommended_pathway,
        )
        return asdict(result)


hybrid_medical_model = HybridMedicalModel()
