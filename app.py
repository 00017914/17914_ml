
import streamlit as st
import plotly.express as px

from utils import load_metadata, load_csv


# Configure the application
st.set_page_config(
    page_title="Malware Analytics",
    page_icon="🛡️",
    layout="wide"
)

metadata = load_metadata()


# Sidebar
with st.sidebar:

    st.title("🛡️ Malware Analytics")

    st.caption("Machine Learning Coursework")

    st.divider()

    st.write("**Student ID:** 00017914")
    st.write("**Module:** Machine Learning and Data Analytics")
    st.write("**Model:**", metadata["model_name"])

    st.divider()

    st.caption("Educational cybersecurity application")


# Main heading
st.title("🛡️ Malware Behaviour Classification")

st.markdown("""
An interactive machine learning system for analysing Windows
API-call sequences and identifying malware families.
""")

st.divider()


# Display key project metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Cleaned Samples",
    f"{metadata['cleaned_samples']:,}"
)

col2.metric(
    "Malware Families",
    metadata["number_of_classes"]
)

col3.metric(
    "Validation Macro F1",
    f"{metadata['validation_f1']:.2%}"
)

col4.metric(
    "Testing Accuracy",
    f"{metadata['testing_accuracy']:.2%}"
)

st.divider()


# Project information
left, right = st.columns(2)

with left:

    st.subheader("Project Background")

    st.write("""
    Malware classification helps cybersecurity analysts
    understand malicious software behaviour.

    This project analyses dynamic Windows API-call
    sequences using machine learning to identify
    behavioural patterns across malware families.
    """)

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyse malware behavioural characteristics.
    - Identify informative API-call patterns.
    - Compare machine learning algorithms.
    - Investigate overfitting and data leakage.
    - Develop an interactive classification system.
    """)

with right:

    st.subheader("Supported Malware Families")

    family_descriptions = {
        "Adware": "Displays unwanted advertisements.",
        "Backdoor": "Provides unauthorised system access.",
        "Downloader": "Downloads additional malicious files.",
        "Dropper": "Installs or releases malicious payloads.",
        "Spyware": "Collects information without consent.",
        "Trojan": "Disguises itself as legitimate software.",
        "Virus": "Infects other files or programs.",
        "Worms": "Self-propagates between systems."
    }

    for family in metadata["malware_families"]:

        with st.expander(family):

            st.write(family_descriptions.get(family, ""))


st.divider()


# Final model comparison
st.subheader("Final Model Comparison")

comparison = load_csv(
    "final_optimisation_results.csv"
)

fig = px.bar(
    comparison,
    x="Model",
    y="Validation F1",
    color="Model",
    text_auto=".2%",
    color_discrete_sequence=[
        "#38BDF8",
        "#818CF8",
        "#34D399"
    ]
)

fig.update_layout(
    showlegend=False,
    xaxis_title="Classifier",
    yaxis_title="Validation Macro F1",
    yaxis_tickformat=".0%",
    yaxis_range=[0, 1],
    height=400
)

st.plotly_chart(fig, use_container_width=True)


# Selected model information
st.subheader("Selected Machine Learning Model")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Classifier",
    metadata["model_name"]
)

col2.metric(
    "Input Features",
    f"{metadata['number_of_features']:,}"
)

col3.metric(
    "Testing Macro F1",
    f"{metadata['testing_f1']:.2%}"
)

with st.expander("Selected Hyperparameters"):

    st.json(metadata["best_parameters"])


st.divider()


# Application limitations
st.subheader("Important Limitations")

st.warning("""
This application is an educational prototype that classifies
API-call sequences into eight known malware families.

It cannot distinguish benign software from malicious software.
The selected model also demonstrates a substantial
training-validation performance gap.
""")

st.caption(
    "Machine Learning and Data Analytics | Coursework 2026"
)
