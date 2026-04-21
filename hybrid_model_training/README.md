# Hybrid Model Training

This folder contains the project's medical-model training pipeline.

## Architecture

The complete project flow is:

`Input -> Hybrid Medical Model -> Agents -> Ollama`

The training side supports that architecture with:

- `data_generation.py`
  Builds larger shared clinical datasets for both classical and transformer pipelines.
- `train_hybrid_model.py`
  Trains the classical baseline using tabular symptom data with SVM + Random Forest.
- `train_transformer_hybrid.py`
  Defines the hybrid transformer architecture:
  `BERT + Clinical RoBERTa -> fusion layer -> disease classifier`

## Generated Data

The `data/` folder is generated automatically and stores:

- `clinical_tabular_dataset.csv`
- `clinical_text_dataset.csv`
- `dataset_summary.txt`

## Presentation Angle

You can explain the project as:

1. A larger generated medical dataset is prepared
2. A hybrid medical model is trained from that data
3. The backend consumes the hybrid-model stage before running the multi-agent reasoning layer
4. Ollama produces the final explainable response
