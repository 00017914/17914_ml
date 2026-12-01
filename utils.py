
from pathlib import Path
from collections import Counter

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from scipy.sparse import csr_matrix, hstack


# Define project directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


@st.cache_data
def load_csv(filename, index_col=None):
    """Load exported experimental results."""

    return pd.read_csv(
        RESULTS_DIR / filename,
        index_col=index_col
    )


@st.cache_data
def load_metadata():
    """Load general information about the trained model."""

    with open(
        RESULTS_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


@st.cache_resource
def load_model():
    """Load the trained model once and cache it."""

    return joblib.load(
        MODELS_DIR / "final_malware_model.pkl"
    )


def extract_api_features(api_sequence, bundle):
    """Reproduce the feature extraction used during training."""

    # Preserve the original API-call capitalisation
    api_calls = api_sequence.split()

    if not api_calls:
        raise ValueError("API sequence cannot be empty.")

    # Extract unigram frequencies
    api_counts = Counter(api_calls)

    unigram_features = bundle[
        "unigram_hasher"
    ].transform([dict(api_counts)])

    # Extract consecutive API-call pairs
    bigram_counts = Counter(
        f"{first}__{second}"
        for first, second in zip(
            api_calls, api_calls[1:]
        )
    )

    bigram_features = bundle[
        "bigram_hasher"
    ].transform([dict(bigram_counts)])

    # Calculate behavioural characteristics
    sequence_length = len(api_calls)
    unique_api_count = len(api_counts)

    behavioural_values = {
        "sequence_length": sequence_length,
        "unique_api_count": unique_api_count,
        "api_diversity": unique_api_count / sequence_length,
        "repetition_ratio": 1 - unique_api_count / sequence_length,
        "max_api_frequency": max(api_counts.values())
    }

    # Preserve the feature order used during training
    behaviour_features = csr_matrix(
        [[
            behavioural_values[name]
            for name in bundle["behavioural_features"]
        ]],
        dtype=np.float32
    )

    # Combine all feature groups
    features = hstack([
        unigram_features,
        bigram_features,
        behaviour_features
    ], format="csr").astype(np.float32)

    # Verify the number of generated features
    if features.shape[1] != bundle["n_features"]:
        raise ValueError("Feature dimension mismatch.")

    return features


def predict_malware(api_sequence):
    """Predict a malware family and its estimated probabilities."""

    bundle = load_model()
    model = bundle["model"]

    features = extract_api_features(
        api_sequence,
        bundle
    )

    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    probability_df = pd.DataFrame({
        "Malware Family": model.classes_,
        "Probability": probabilities
    })

    probability_df = probability_df.sort_values(
        "Probability",
        ascending=False
    ).reset_index(drop=True)

    return prediction, probability_df
