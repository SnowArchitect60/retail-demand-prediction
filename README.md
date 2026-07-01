# Retail Demand Prediction — NAIRA FL Model

An LSTM + fully-connected binary classifier predicting high/low product demand in retail stores using the Store Sales dataset from HuggingFace (`t4tiana/store-sales-time-series-forecasting`). Built for federated learning via `naira-fl-sdk`.

## Overview

The model predicts whether a retail product will have high demand (above median sales for its category) using a hybrid LSTM + FC architecture. The LSTM branch processes 28 days of past sales history to capture temporal patterns (trends, seasonality), while the FC branch handles store, temporal, and promotional features. The two branches are concatenated and passed through fully-connected layers for binary classification.

**Architecture:** 2-layer LSTM (hidden=64) on sales sequences + FC layers on tabular features → concatenation → FC head → 2-class output.

**Dataset:** 200k sampled rows from the HuggingFace Store Sales dataset, split 70/15/15 into train/val/test with ~49% balanced classes.

**Results after 2 FL rounds:** 81% accuracy, 0.89 AUC-ROC.

## Features Used

**Tabular features (FC branch):**
- StoreNbr (store identifier)
- DayOfWeek, Month, Year, DayOfMonth, WeekOfYear (temporal)
- FamilyCode (product category, numerically encoded)
- OnPromotion (whether the product is on promotion)

**Sequence features (LSTM branch):**
- Sales_t1 through Sales_t28 — log1p-transformed sales from the past 28 days (t1 = yesterday, t28 = 28 days ago), grouped by store and product family.

## File Descriptions

### `retail-demand-prediction/` (model profile)

- **`model.yaml`** — Manifest defining the model name, description, framework, data schema, hyperparameters, and metrics per training phase. This is what the NAIRA platform reads to understand the model.
- **`model.py`** — Defines `RetailHybridNet`, a PyTorch hybrid model: 2-layer LSTM (input_size=1, hidden=64) processes sales sequences; output hidden state is concatenated with 8 tabular features and passed through FC layers (64 → 32 → 2) with BatchNorm, ReLU, and Dropout.
- **`trainer.py`** — Implements `RetailDemandTrainer` (subclass of `FLTrainer`). Handles data validation (including 28 sequence columns), setup (loading/normalizing both tabular features and sales sequences, creating 3-tensor dataloaders, initializing model/optimizer/loss), training (local SGD epochs with dual inputs), and evaluation (accuracy, precision, recall, F1, AUC-ROC via scikit-learn).
- **`requirements.txt`** — Extra pip dependencies for the model profile (scikit-learn, pandas).

## Setup

```bash
uv sync
```

## Workflow

```bash
# 1. Download and prepare data from HuggingFace
uv run python prepare_data.py

# 2. Validate the model profile
uv run naira-fl-sdk validate ./retail-demand-prediction

# 3. Run local FL simulation
uv run naira-fl-sdk test ./retail-demand-prediction --rounds 2 --data ./sample-data

# 4. Package for upload
uv run naira-fl-sdk package ./retail-demand-prediction
```