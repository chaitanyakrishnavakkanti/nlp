
import logging
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

logger = logging.getLogger("nlpify")

class ClinicalSemanticRAG:
    """
    Retrieval-Augmented Generation (RAG) Service for Clinical Intelligence.
    Uses semantic similarity to retrieve the most relevant medical evidence.
    """
    def __init__(self):
        # Using a compact medical-friendly model for embeddings
        self.model_name = "sentence-transformers/all-MiniLM-L6-v2"
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            logger.info("Semantic RAG Embedding Model loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading RAG model: {e}")
            self.tokenizer = None
            self.model = None

        # Extensive Local Clinical Knowledge Base (Evidence Pool)
        self.evidence_pool = [
            "Chest pain with radiation to the left arm is a classic indicator of Myocardial Infarction. Immediate EKG and Troponin are required.",
            "Chest pain that is pleuritic and localized may indicate Pericarditis or Musculoskeletal strain.",
            "Cough with purulent sputum and high fever suggests bacterial Pneumonia. Consider antibiotics like Amoxicillin or Azithromycin.",
            "Dry cough with wheezing often indicates Asthma or COPD exacerbation. Beta-agonists and steroids are primary treatments.",
            "Sudden severe headache described as 'thunderclap' is a hallmark of Subarachnoid Hemorrhage (SAH). CT head is mandatory.",
            "Mild tension headaches are typically managed with NSAIDs (Ibuprofen) and stress management. No imaging needed for primary headaches.",
            "Abdominal pain in the right lower quadrant with rebound tenderness is highly suggestive of Appendicitis.",
            "Diabetes management: A1C > 7.0% requires medication adjustment. First-line is Metformin unless contraindicated by renal function.",
            "Pediatric fever: Paracetamol (Acetaminophen) is safe for infants. Avoid Aspirin due to risk of Reye's Syndrome.",
            "Sore throat with white exudates on tonsils suggests Streptococcal Pharyngitis. Rapid Strep Test recommended."
        ]
        
        # Pre-compute embeddings for the evidence pool
        self.evidence_embeddings = self._embed_texts(self.evidence_pool)

    def _embed_texts(self, texts):
        if not self.model or not self.tokenizer:
            return None
        
        embeddings = []
        for text in texts:
            inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
            with torch.no_grad():
                outputs = self.model(**inputs)
            # Use mean pooling for sentence embeddings
            embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
            embeddings.append(embedding / np.linalg.norm(embedding)) # Normalize
        return np.array(embeddings)

    def retrieve_evidence(self, query: str, top_k=2) -> str:
        """
        Performs semantic search to find the most relevant clinical evidence.
        """
        if self.evidence_embeddings is None or not query:
            return "No semantic evidence available."

        # Embed query
        inputs = self.tokenizer(query, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            outputs = self.model(**inputs)
        query_embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
        query_embedding = query_embedding / np.linalg.norm(query_embedding)

        # Calculate cosine similarity
        similarities = np.dot(self.evidence_embeddings, query_embedding)
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Filter by threshold (e.g., 0.5)
        results = [self.evidence_pool[i] for i in top_indices if similarities[i] > 0.4]
        
        if not results:
            return "No highly relevant clinical evidence found in the local semantic index."
            
        return "\n".join([f"- [Clinical Evidence]: {r}" for r in results])

clinical_rag = ClinicalSemanticRAG()
