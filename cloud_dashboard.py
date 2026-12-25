
from collections import Counter
from pathlib import Path
import json
import base64

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import joblib
import sklearn

from scipy.sparse import csr_matrix, hstack


# =========================================================
# FILE PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODEL = ROOT / "models" / "coursework_model.joblib"

FAMILIES = [
    "Adware",
    "Backdoor",
    "Downloader",
    "Dropper",
    "Spyware",
    "Trojan",
    "Virus",
    "Worms"
]


# =========================================================
# LOAD SAVED RESULTS
# =========================================================

@st.cache_data
def table(name, index_col=None):
    return pd.read_csv(
        RESULTS / name,
        index_col=index_col
    )


@st.cache_data
def metadata():
    return json.loads(
        (RESULTS / "coursework_metadata.json")
        .read_text(encoding="utf-8")
    )


def validation():
    return table("coursework_validation_results.csv", 0)


def testing():
    return table("coursework_test_results.csv", 0)


def download(label, filename):
    st.download_button(
        label=label,
        data=(RESULTS / filename).read_bytes(),
        file_name=filename,
        mime="text/csv"
    )


# =========================================================
# LOAD ORIGINAL NOTEBOOK OUTPUTS
# =========================================================

@st.cache_data
def notebook_outputs(cell):
    notebook = json.loads(
        (ROOT / "malware_analysis.ipynb")
        .read_text(encoding="utf-8")
    )

    return notebook["cells"][cell].get("outputs", [])


def notebook_images(cell):
    return [
        base64.b64decode(output["data"]["image/png"])
        for output in notebook_outputs(cell)
        if "image/png" in output.get("data", {})
    ]


def original_plot(cell, index, caption):
    images = notebook_images(cell)

    if index >= len(images):
        st.info("This plot was not saved in the notebook.")
        return

    st.image(
        images[index],
        caption=f"{caption} | Saved notebook output"
    )


def original_table(cell, index=0):
    values = [
        output["data"]["text/plain"]
        for output in notebook_outputs(cell)
        if "text/plain" in output.get("data", {})
        and "image/png" not in output["data"]
    ]

    if index < len(values):
        st.code("".join(values[index]), language=None)


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model():

    expected = metadata()["sklearn_version"]

    if sklearn.__version__ != expected:
        raise RuntimeError(
            f"Model requires scikit-learn {expected}; "
            f"installed version: {sklearn.__version__}"
        )

    # Load only the trusted model stored in the repository.
    bundle = joblib.load(MODEL)

    if bundle["sklearn_version"] != expected:
        raise RuntimeError(
            "Model and metadata versions differ."
        )

    if bundle["model_name"] != metadata()["model"]:
        raise RuntimeError(
            "Model name does not match metadata."
        )

    if bundle["n_features"] != 9221:
        raise RuntimeError(
            "Unexpected coursework feature count."
        )

    if hasattr(bundle["model"], "n_features_in_"):

        if bundle["model"].n_features_in_ != bundle["n_features"]:
            raise RuntimeError(
                "Saved pipeline and feature metadata differ."
            )

    return bundle


# =========================================================
# FEATURE EXTRACTION FOR PREDICTION
# =========================================================

def extract(trace, bundle):

    calls = trace.split()

    if not calls:
        raise ValueError("Enter at least one API call.")

    counts = Counter(calls)

    n = len(calls)
    u = len(counts)

    # Behavioural features
    raw = {
        "sequence_length": n,
        "unique_api_count": u,
        "api_diversity": u / n,
        "repetition_ratio": 1 - u / n,
        "max_api_frequency": max(counts.values())
    }

    # Apply the same log transformation used during training.
    vals = [
        np.log1p(raw[k])
        if k in bundle["log_columns"]
        else raw[k]
        for k in bundle["behavioural_features"]
    ]

    # Extract API unigrams
    unigram_features = bundle[
        "unigram_hasher"
    ].transform([counts])

    # Extract API bigrams
    bigram_counts = Counter(
        f"{a}__{b}"
        for a, b in zip(calls, calls[1:])
    )

    bigram_features = bundle[
        "bigram_hasher"
    ].transform([bigram_counts])

    # Convert behavioural features into sparse format
    behavioural_features = csr_matrix(
        np.asarray(
            vals,
            dtype=np.float32
        ).reshape(1, -1)
    )

    # Combine all feature groups
    row = hstack(
        [
            unigram_features,
            bigram_features,
            behavioural_features
        ],
        format="csr"
    )

    if row.shape[1] != bundle["n_features"]:
        raise ValueError(
            "Feature dimension does not match saved model."
        )

    return row, raw


# =========================================================
# PAGE 1 — HOME
# =========================================================

def home():

    st.title("Malware Behaviour Lab")

    st.write(
        "Machine learning-based malware family "
        "classification using Windows API-call sequences."
    )

    m = metadata()

    clean = table(
        "coursework_cleaning_summary.csv",
        0
    ).iloc[:, 0]

    final = testing().loc[m["model"]]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Original traces",
        f"{int(clean['Original']):,}"
    )

    c2.metric(
        "Cleaned traces",
        f"{int(clean['Unique']):,}"
    )

    c3.metric(
        "Test accuracy",
        f"{final['Accuracy']:.2%}"
    )

    c4.metric(
        "Test Macro F1",
        f"{final['F1']:.2%}"
    )

    st.subheader("Project workflow")

    st.write(
        "Data exploration → Data preparation → "
        "Model training → Prediction → Evaluation"
    )

    st.info(
        "Cloud mode uses saved coursework results "
        "and the trained model. No raw dataset download "
        "or retraining is required."
    )

    st.caption(
        f"Selected model: {m['model']} | "
        f"Random seed: {m['seed']} | "
        f"Test samples: {m['split_sizes']['Test']}"
    )


# =========================================================
# PAGE 2 — DATA EXPLORATION
# =========================================================

def explore():

    st.title("Data Exploration")

    df = table("eda_data.csv")

    st.caption(
        "Source: saved EDA results from the original dataset."
    )

    families = sorted(df.family.unique())

    selected = st.multiselect(
        "Filter malware families",
        families,
        default=families
    )

    df = df[df.family.isin(selected)]

    if df.empty:
        st.info("Select at least one malware family.")
        return

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Traces",
        f"{len(df):,}"
    )

    c2.metric(
        "Median API calls",
        f"{df.sequence_length.median():,.0f}"
    )

    c3.metric(
        "Mean API calls",
        f"{df.sequence_length.mean():,.0f}"
    )

    st.subheader("Malware family distribution")

    st.bar_chart(
        df.family.value_counts().rename("Samples")
    )

    st.subheader("API sequence length distribution")

    fig = px.histogram(
        df.assign(
            log_length=np.log1p(df.sequence_length)
        ),
        x="log_length",
        color="family",
        nbins=50,
        title="Log-transformed trace lengths",
        labels={
            "log_length": "log(1 + API calls)"
        }
    )

    st.plotly_chart(fig)

    fig = px.box(
        df,
        x="family",
        y="sequence_length",
        log_y=True,
        title="Trace length by malware family"
    )

    st.plotly_chart(fig)

    st.subheader("Statistical summary")

    st.dataframe(
        df.groupby("family")
        .sequence_length.describe()
    )

    st.subheader("Dataset preview")

    st.dataframe(
        df.head(50),
        hide_index=True
    )

    with st.expander(
        "Behavioural statistics and correlation analysis",
        expanded=True
    ):

        st.caption(
            "These original notebook outputs describe "
            "the full dataset, independently of the filter."
        )

        original_table(6)
        original_table(6, 1)

        original_plot(
            12,
            1,
            "Behavioural feature correlation heatmap"
        )

        original_plot(
            10,
            0,
            "Log transformation and outliers"
        )


# =========================================================
# PAGE 3 — DATA PREPARATION
# =========================================================

def prepare():

    st.title("Data Preparation")

    clean = table(
        "coursework_cleaning_summary.csv",
        0
    ).rename(columns={"0": "Samples"})

    st.subheader("Data cleaning")

    st.bar_chart(clean)
    st.dataframe(clean)

    st.write(
        "Empty traces and missing labels are removed. "
        "Conflicting trace groups are excluded, and "
        "exact duplicates are reduced to one representative."
    )

    st.subheader("Stratified train-validation-test split")

    splits = pd.DataFrame.from_dict(
        metadata()["split_sizes"],
        orient="index",
        columns=["Samples"]
    )

    st.bar_chart(splits)
    st.dataframe(splits)

    st.subheader("Feature engineering")

    feature_dimensions = pd.Series(
        {
            "API unigrams": 1024,
            "API bigrams": 8192,
            "Behavioural features": 5
        },
        name="Dimensions"
    )

    st.bar_chart(feature_dimensions)

    st.write(
        "The saved pipeline uses hashed API unigrams "
        "and bigrams, five behavioural features, "
        "log1p transformations, TF-IDF and MaxAbsScaler."
    )

    with st.expander(
        "Original preprocessing visualisations",
        expanded=True
    ):

        original_plot(
            16, 0,
            "Stratified dataset partitions"
        )

        original_plot(
            19, 0,
            "Most frequent API calls"
        )

        original_plot(
            23, 0,
            "API preprocessing comparison"
        )

        original_plot(
            24, 0,
            "Behavioural feature scaling"
        )

    st.caption(
        "Interactive preprocessing is available "
        "in the original local application."
    )


# =========================================================
# PAGE 4 — MODEL TRAINING
# =========================================================

def training():

    st.title("Model Training and Comparison")

    v = validation()

    st.subheader("Default vs selected model configurations")

    fig = px.bar(
        v.reset_index(names="Model"),
        x="Model",
        y=["Default", "Selected"],
        barmode="group",
        range_y=[0, 1],
        labels={
            "value": "Macro F1",
            "variable": "Configuration"
        }
    )

    st.plotly_chart(fig)

    st.dataframe(
        v.style.format("{:.4f}")
    )

    st.write(
        "Model selection was performed using "
        "validation Macro F1."
    )

    st.subheader("Selected model")

    st.write(metadata()["model"])

    st.subheader("Selected hyperparameters")

    st.json(metadata()["parameters"])

    st.caption(
        "An empty parameter dictionary indicates "
        "that the default configuration was retained."
    )

    st.subheader(
        "Validation improvement in percentage points"
    )

    improvement = (
        (v.Selected - v.Default) * 100
    ).rename("Improvement (pp)")

    st.bar_chart(improvement)

    download(
        "Download validation scores",
        "coursework_validation_results.csv"
    )

    with st.expander(
        "Original training and hyperparameter tuning results"
    ):

        original_plot(
            28, 0,
            "Training and validation Macro F1"
        )

        original_table(30)

    st.info(
        "Training is not repeated on Streamlit Cloud. "
        "The dashboard displays the actual coursework "
        "training results."
    )


# =========================================================
# PAGE 5 — MALWARE PREDICTION
# =========================================================

def prediction():

    st.title("Malware Prediction")

    st.write(
        "Classify an API-call sequence using the "
        "saved coursework model."
    )

    samples = {
        "Custom": "",
        "File operations":
            "ntopenfile ntreadfile ntreadfile ntclose",

        "Registry operations":
            "regopenkeyexw regqueryvalueexw regclosekey",

        "File writing":
            "createfilew writefile closehandle"
    }

    example = st.selectbox(
        "Select illustrative sample",
        list(samples.keys())
    )

    trace = st.text_area(
        "Whitespace-separated API calls",
        value=samples[example],
        key="trace_" + example,
        height=150
    )

    upload = st.file_uploader(
        "Or upload an API-call trace",
        type=["txt"]
    )

    if upload is not None:

        if upload.size > 5_000_000:
            st.error("Maximum file size is 5 MB.")
            return

        try:
            trace = upload.getvalue().decode("utf-8")

        except UnicodeDecodeError:
            st.error("Use a UTF-8 text file.")
            return

    st.caption(
        "Example sequences demonstrate the interface "
        "and are not verified malware samples."
    )

    if st.button(
        "Predict Malware Family",
        type="primary",
        disabled=not trace.strip()
    ):

        if len(trace) > 5_000_000:
            st.error("Trace is too large.")
            return

        try:

            with st.spinner("Analysing API-call sequence..."):

                bundle = load_model()

                row, raw = extract(
                    trace,
                    bundle
                )

                model = bundle["model"]

                family = str(
                    model.predict(row)[0]
                )

            st.success(
                "Predicted malware family: " + family
            )

            st.subheader("Behavioural features")

            st.dataframe(
                pd.Series(raw, name="Value")
            )

            if hasattr(model, "predict_proba"):

                probabilities = pd.Series(
                    model.predict_proba(row)[0],
                    index=model.classes_,
                    name="Estimated probability"
                )

                st.subheader(
                    "Malware family probabilities"
                )

                st.bar_chart(probabilities)

                st.caption(
                    "Estimated probabilities are not calibrated."
                )

                st.download_button(
                    "Download prediction",
                    probabilities.to_csv(),
                    "prediction.csv",
                    "text/csv"
                )

            if raw["sequence_length"] < 100:

                st.warning(
                    "Very short API sequences may "
                    "produce unreliable predictions."
                )

        except Exception as error:

            st.error(
                f"Prediction unavailable: {error}"
            )

    st.warning(
        "This classifier predicts one of eight known "
        "malware families. It does not distinguish "
        "benign software from malware or reliably "
        "recognise unknown malware families."
    )


# =========================================================
# PAGE 6 — MODEL EVALUATION
# =========================================================

def evaluation():

    st.title("Model Evaluation")

    t = testing()
    v = validation()

    selected = metadata()["model"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected model",
        selected
    )

    c2.metric(
        "Test accuracy",
        f"{t.loc[selected, 'Accuracy']:.2%}"
    )

    c3.metric(
        "Test Macro F1",
        f"{t.loc[selected, 'F1']:.2%}"
    )

    test_size = metadata()["split_sizes"]["Test"]

    st.caption(
        f"Held-out test samples: {test_size}. "
        "Precision, recall and F1 are macro averages."
    )

    st.subheader("Model performance comparison")

    fig = px.bar(
        t.reset_index(),
        x="Model",
        y=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1"
        ],
        barmode="group",
        range_y=[0, 1],
        labels={
            "value": "Score",
            "variable": "Metric"
        }
    )

    st.plotly_chart(fig)

    st.dataframe(
        t.style.format("{:.4f}")
    )

    st.subheader("Performance across development stages")

    stages = v.rename(
        columns={
            "Default": "Default validation F1",
            "Selected": "Selected validation F1"
        }
    ).join(
        t.F1.rename("Held-out test F1")
    )

    fig = px.bar(
        stages.reset_index(names="Model"),
        x="Model",
        y=list(stages.columns),
        barmode="group",
        range_y=[0, 1]
    )

    st.plotly_chart(fig)

    st.subheader("Per-family classification metrics")

    report = table(
        "coursework_classification_report.csv",
        0
    )

    family = report.loc[FAMILIES]

    fig = px.bar(
        family.reset_index(names="Family"),
        x="Family",
        y=["precision", "recall", "f1-score"],
        barmode="group",
        range_y=[0, 1]
    )

    st.plotly_chart(fig)

    st.dataframe(report)

    st.subheader("Confusion matrices")

    models = [
        "Naive Bayes",
        "Logistic Regression",
        "Linear SVM",
        "Extra Trees"
    ]

    matrix_model = st.selectbox(
        "Select classifier",
        models
    )

    original_plot(
        33,
        models.index(matrix_model),
        f"{matrix_model}: test confusion matrix"
    )

    original_plot(
        34,
        1,
        "Extra Trees: normalised confusion matrix"
    )

    with st.expander(
        "Per-family algorithm comparison"
    ):

        for i, metric in enumerate(
            ["Precision", "Recall", "F1"]
        ):

            original_plot(
                42,
                i,
                f"{metric} by malware family"
            )

        original_plot(
            44, 0,
            "Classification difficulty across algorithms"
        )

        original_table(43)

    st.caption(
        "All evaluation figures originate from the "
        "executed coursework notebook and saved CSV files."
    )

    download(
        "Download test scores",
        "coursework_test_results.csv"
    )

    download(
        "Download classification report",
        "coursework_classification_report.csv"
    )


# =========================================================
# MAIN APPLICATION
# =========================================================

def main():

    st.set_page_config(
        page_title="Malware Behaviour Lab",
        layout="wide"
    )

    st.sidebar.title("Malware Behaviour Lab")

    st.sidebar.caption(
        "Cloud mode | Saved coursework results"
    )

    navigation = st.navigation(
        [
            st.Page(
                home,
                title="Home",
                default=True
            ),

            st.Page(
                explore,
                title="Data Exploration"
            ),

            st.Page(
                prepare,
                title="Data Preparation"
            ),

            st.Page(
                training,
                title="Model Training"
            ),

            st.Page(
                prediction,
                title="Malware Prediction"
            ),

            st.Page(
                evaluation,
                title="Model Evaluation"
            )
        ]
    )

    navigation.run()


if __name__ == "__main__":
    main()
