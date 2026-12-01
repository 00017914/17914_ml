
import streamlit as st
import pandas as pd
import plotly.express as px

from utils import load_csv, load_metadata


st.set_page_config(
    page_title="Model Comparison",
    page_icon="📈",
    layout="wide"
)

metadata = load_metadata()

st.title("📈 Machine Learning Model Comparison")

st.write("""
Compare machine learning algorithms and investigate
the impact of feature engineering, hyperparameter
optimisation and regularisation.
""")

st.divider()


# Load final optimisation results
final_results = load_csv(
    "final_optimisation_results.csv"
)

best_result = final_results.loc[
    final_results["Validation F1"].idxmax()
]


# Display key metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Selected Model",
    metadata["model_name"]
)

col2.metric(
    "Validation Macro F1",
    f"{best_result['Validation F1']:.2%}"
)

col3.metric(
    "Training Macro F1",
    f"{best_result['Training F1']:.2%}"
)

col4.metric(
    "Overfitting Gap",
    f"{best_result['Overfitting Gap']:.2%}"
)


# Organise experiments into separate tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Initial Experiments",
    "Cleaned Dataset",
    "Feature Engineering",
    "Final Optimisation",
    "Overfitting Analysis"
])


with tab1:

    st.subheader("Initial Machine Learning Experiments")

    original = load_csv(
        "model_comparison_before_cleaning.csv"
    )

    fig = px.bar(
        original,
        x="Model",
        y=["Training F1", "Validation F1"],
        barmode="group",
        color_discrete_sequence=[
            "#64748B",
            "#38BDF8"
        ]
    )

    fig.update_layout(
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1.05],
        yaxis_title="Macro F1",
        xaxis_title="Classifier",
        legend_title="Evaluation",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        original.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.warning("""
    These experiments were conducted before exact
    duplicate removal. Identical sequences were found
    across the original training and testing partitions.

    Therefore, these results should be interpreted as
    preliminary experiments rather than final performance.
    """)


with tab2:

    st.subheader("Experiments After Dataset Cleaning")

    cleaned = load_csv(
        "cleaned_model_comparison.csv"
    )

    # Allow users to select feature representations
    feature_options = cleaned["Features"].unique().tolist()

    selected_features = st.multiselect(
        "Feature Representation",
        options=feature_options,
        default=feature_options
    )

    filtered = cleaned[
        cleaned["Features"].isin(selected_features)
    ]

    if not filtered.empty:

        fig = px.bar(
            filtered,
            x="Model",
            y="Validation F1",
            color="Features",
            barmode="group",
            text_auto=".2%"
        )

        fig.update_layout(
            yaxis_tickformat=".0%",
            yaxis_range=[0, 1],
            height=500
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            filtered.round(4),
            hide_index=True,
            use_container_width=True
        )

    else:

        st.info("Select at least one feature representation.")

    st.caption("""
    These experiments use the cleaned dataset and
    stratified cross-validation.
    """)


with tab3:

    st.subheader("Impact of Feature Engineering")

    features = load_csv(
        "cleaned_feature_comparison.csv",
        index_col=0
    )

    st.dataframe(
        features.round(4),
        use_container_width=True
    )

    # Compare original and enhanced representations
    if {"Original", "Enhanced"}.issubset(features.columns):

        chart_data = features[
            ["Original", "Enhanced"]
        ].dropna().reset_index()

        model_column = chart_data.columns[0]

        fig = px.bar(
            chart_data,
            x=model_column,
            y=["Original", "Enhanced"],
            barmode="group",
            color_discrete_sequence=[
                "#64748B",
                "#38BDF8"
            ]
        )

        fig.update_layout(
            yaxis_tickformat=".0%",
            yaxis_title="Validation Macro F1",
            yaxis_range=[0, 1],
            height=450
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    ### Feature Engineering Methods

    **API Unigrams**

    Represent the frequency of individual API calls.

    **API Bigrams**

    Represent consecutive API-call pairs and capture
    local sequential behaviour.

    **Behavioural Features**

    Describe sequence length, API diversity, unique
    API count and maximum API frequency.

    **Feature Hashing**

    Converts API calls and API-call pairs into
    fixed-dimensional numerical representations.

    **TF-IDF**

    Reduces the influence of frequently occurring
    patterns and emphasises informative patterns.
    """)


with tab4:

    st.subheader("Final Hyperparameter Optimisation")

    optimisation = load_csv(
        "optimisation_comparison.csv"
    )

    fig = px.bar(
        optimisation,
        x="Model",
        y=["Previous F1", "Validation F1"],
        barmode="group",
        text_auto=".2%",
        color_discrete_sequence=[
            "#64748B",
            "#38BDF8"
        ]
    )

    fig.update_layout(
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1],
        yaxis_title="Validation Macro F1",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        optimisation.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Selected Hyperparameters")

    st.json(metadata["best_parameters"])

    st.success(
        f"{metadata['model_name']} achieved the highest "
        f"observed validation Macro F1 of "
        f"{metadata['validation_f1']:.2%}."
    )

    st.caption("""
    The final optimisation also changed the feature
    representation. Improvements cannot be attributed
    exclusively to hyperparameter tuning.
    """)


with tab5:

    st.subheader("Training and Validation Performance")

    fig = px.bar(
        final_results,
        x="Model",
        y=["Training F1", "Validation F1"],
        barmode="group",
        text_auto=".2%",
        color_discrete_sequence=[
            "#818CF8",
            "#38BDF8"
        ]
    )

    fig.update_layout(
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1.1],
        yaxis_title="Macro F1",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Overfitting Gap")

    fig = px.bar(
        final_results,
        x="Model",
        y="Overfitting Gap",
        color="Model",
        text_auto=".2%"
    )

    fig.update_layout(
        showlegend=False,
        yaxis_tickformat=".0%",
        yaxis_title="Training F1 - Validation F1",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    st.warning("""
    Although optimisation reduced overfitting in the
    ensemble classifiers, a substantial performance
    gap remains.

    High training performance does not necessarily
    indicate strong generalisation to unseen samples.
    """)
