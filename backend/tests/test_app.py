import sys
from pathlib import Path

from fastapi.testclient import TestClient


BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as app_module


client = TestClient(app_module.app)


def test_root_reports_backend_status(monkeypatch):
    async def fake_status():
        return {
            "reachable": True,
            "configured_model": "gemma:2b",
            "available_models": ["gemma:2b"],
            "configured_model_available": True,
        }

    monkeypatch.setattr(app_module, "get_ollama_status", fake_status)
    response = client.get("/")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "online"
    assert payload["framework"] == "Clinical Assistant"
    assert payload["ollama"]["reachable"] is True


def test_health_reports_degraded_when_ollama_unreachable(monkeypatch):
    async def fake_status():
        return {
            "reachable": False,
            "configured_model": "gemma:2b",
            "available_models": [],
            "configured_model_available": False,
            "error": "connection failed",
        }

    monkeypatch.setattr(app_module, "get_ollama_status", fake_status)
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["ollama"]["reachable"] is False


def test_assess_health_returns_assessment(monkeypatch):
    async def fake_run_framework(payload):
        assert payload["symptoms"] == "cough"
        return {
            "assessment": "Hydrate and monitor symptoms.",
            "hybrid_model": {
                "architecture": "Input -> BERT + Clinical RoBERTa Fusion -> Structured Clinical Signals",
                "bert_model": "bert-base-uncased",
                "clinical_roberta_model": "allenai/biomed_roberta_base",
                "backend_mode": "hybrid-medical-inference",
                "primary_prediction": "Respiratory Infection",
                "urgency_level": "Low",
                "risk_score": 0.42,
                "confidence": 0.76,
                "predicted_conditions": ["Respiratory Infection"],
                "clinical_summary": "Hybrid model indicates a mild respiratory pattern.",
                "recommended_pathway": "Monitor symptoms with self-care.",
            },
            "agents": [
                {
                    "id": "intake_agent",
                    "title": "Symptom Intake Agent",
                    "icon": "fa-notes-medical",
                    "content": "Primary complaint is cough with mild severity.",
                },
                {
                    "id": "summary_agent",
                    "title": "Final Clinical Summary Agent",
                    "icon": "fa-user-doctor",
                    "content": "Hydrate and monitor symptoms.",
                },
            ],
            "workflow": {
                "mode": "hybrid-model-plus-multi-agent-demo",
                "pipeline": [
                    "input",
                    "hybrid_medical_model",
                    "multi_agent_reasoning",
                    "ollama_synthesis",
                ],
                "agent_count": 2,
                "model": "gemma:2b",
            },
        }

    monkeypatch.setattr(app_module.framework, "run_framework", fake_run_framework)
    response = client.post(
        "/assess-health",
        json={
            "symptoms": "cough",
            "medical_history": "none",
            "lifestyle": "non-smoker",
            "severity": 3,
            "duration": "Started today",
            "detail_level": "Concise",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["assessment"] == "Hydrate and monitor symptoms."
    assert payload["hybrid_model"]["bert_model"] == "bert-base-uncased"
    assert payload["workflow"]["agent_count"] == 2
    assert payload["agents"][0]["title"] == "Symptom Intake Agent"
    assert payload["metadata"]["model"] == "Ollama"
