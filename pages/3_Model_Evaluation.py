
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils import load_csv, load_metadata


st.set_page_config(
    page_title="Model Evaluation",
    page_icon="🎯",
    layout="wide"
)

metadata = load_metadata()

st.title("🎯 Final Model Evaluation")

st.write("""
Evaluate the selected machine learning classifier
using the cleaned testing partition.
""")

st.divider()


# Load final testing results
results = load_csv("final_test_results.csv")

metrics = results.iloc[0]


# Display evaluation metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Accuracy",
    f"{metrics['Accuracy']:.2%}"
)

col2.metric(
    "Macro Precision",
    f"{metrics['Macro Precision']:.2%}"
)

col3.metric(
    "Macro Recall",
    f"{metrics['Macro Recall']:.2%}"
)

col4.metric(
    "Macro F1",
    f"{metrics['Macro F1']:.2%}"
)

st.caption(
    f"Final classifier: {metadata['model_name']} | "
    f"Testing samples: {metadata['testing_samples']:,}"
)


# Create evaluation tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Performance Overview",
    "Classification Report",
    "Confusion Matrix",
    "Learning Curve",
    "Feature Importance"
])


with tab1:

    st.subheader("Training, Validation and Testing")

    performance = load_csv(
        "final_performance.csv"
    )

    fig = px.bar(
        performance,
        x="Dataset",
        y="Macro F1",
        color="Dataset",
        text_auto=".2%",
        color_discrete_sequence=[
            "#818CF8",
            "#38BDF8",
            "#34D399"
        ]
    )

    fig.update_layout(
        showlegend=False,
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1.1],
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Final Testing Metrics")

    st.dataframe(
        results.round(4),
        hide_index=True,
        use_container_width=True
    )

    # Calculate training-test performance difference
    gap = (
        metadata["training_f1"]
        - metadata["testing_f1"]
    )

    st.metric(
        "Training-Test F1 Gap",
        f"{gap:.2%}"
    )

    st.info("""
    Macro F1 gives equal importance to each malware
    family, making it useful when evaluating
    imbalanced multi-class datasets.
    """)


with tab2:

    st.subheader("Performance by Malware Family")

    report = load_csv(
        "final_classification_report.csv",
        index_col=0
    )

    # Exclude aggregate rows from family-level charts
    family_report = report.loc[
        report.index.isin(metadata["malware_families"])
    ].copy()

    family_report.index.name = "Malware Family"

    chart_data = family_report.reset_index()

    fig = px.bar(
        chart_data,
        x="Malware Family",
        y=["precision", "recall", "f1-score"],
        barmode="group",
        color_discrete_sequence=[
            "#818CF8",
            "#34D399",
            "#38BDF8"
        ]
    )

    fig.update_layout(
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1],
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        report.round(4),
        use_container_width=True
    )

    # Identify the strongest and weakest malware families
    best_family = family_report["f1-score"].idxmax()
    worst_family = family_report["f1-score"].idxmin()

    col1, col2 = st.columns(2)

    with col1:

        st.success(
            f"Best classified family: {best_family} "
            f"({family_report.loc[best_family, 'f1-score']:.2%})"
        )

    with col2:

        st.warning(
            f"Most difficult family: {worst_family} "
            f"({family_report.loc[worst_family, 'f1-score']:.2%})"
        )

    # Allow users to download the report
    st.download_button(
        label="Download Classification Report",
        data=report.to_csv(),
        file_name="classification_report.csv",
        mime="text/csv"
    )


with tab3:

    st.subheader("Confusion Matrix")

    matrix_type = st.radio(
        "Display Mode",
        ["Sample Counts", "Normalised Percentages"],
        horizontal=True
    )

    if matrix_type == "Sample Counts":

        matrix = load_csv(
            "final_confusion_matrix.csv",
            index_col=0
        )

        text_format = "d"

    else:

        matrix = load_csv(
            "final_confusion_matrix_normalised.csv",
            index_col=0
        )

        text_format = ".1%"

    # Create interactive confusion matrix
    fig = px.imshow(
        matrix,
        text_auto=text_format,
        color_continuous_scale="Blues",
        aspect="auto",
        labels={
            "x": "Predicted Malware Family",
            "y": "Actual Malware Family",
            "color": "Value"
        }
    )

    if matrix_type == "Normalised Percentages":

        fig.update_coloraxes(
            cmin=0,
            cmax=1,
            colorbar_tickformat=".0%"
        )

    fig.update_layout(height=600)

    st.plotly_chart(fig, use_container_width=True)

    st.caption("""
    Diagonal cells represent correct classifications.
    Off-diagonal cells represent incorrect predictions.
    Normalised percentages show the distribution of
    predictions within each actual malware family.
    """)

    # Identify the most common classification errors
    counts = load_csv(
        "final_confusion_matrix.csv",
        index_col=0
    )

    errors = []

    for actual in counts.index:

        for predicted in counts.columns:

            if actual != predicted:

                errors.append({
                    "Actual Family": actual,
                    "Predicted Family": predicted,
                    "Incorrect Predictions": counts.loc[
                        actual, predicted
                    ]
                })

    errors_df = pd.DataFrame(errors).sort_values(
        "Incorrect Predictions",
        ascending=False
    )

    st.subheader("Most Common Classification Errors")

    st.dataframe(
        errors_df.head(10),
        hide_index=True,
        use_container_width=True
    )


with tab4:

    st.subheader("Learning Curve Analysis")

    learning = load_csv("learning_curve.csv")

    fig = go.Figure()

    # Plot mean training and validation performance
    for score, std, colour in [
        ("Training F1", "Training Std", "#818CF8"),
        ("Validation F1", "Validation Std", "#38BDF8")
    ]:

        fig.add_trace(go.Scatter(
            x=learning["Training Samples"],
            y=learning[score],
            mode="lines+markers",
            name=score,
            line=dict(color=colour, width=3),
            error_y=dict(
                type="data",
                array=learning[std],
                visible=True
            )
        ))

    fig.update_layout(
        xaxis_title="Number of Training Samples",
        yaxis_title="Macro F1",
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1.1],
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        learning.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.info("""
    Learning curves help identify underfitting,
    overfitting and whether additional training
    data may improve generalisation.

    Error bars represent one standard deviation
    across cross-validation folds.
    """)


with tab5:

    st.subheader("Feature Importance by Category")

    categories = load_csv(
        "feature_category_importance.csv"
    )

    fig = px.pie(
        categories,
        names="Category",
        values="Importance",
        hole=0.5
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Most Important Individual Features")

    importance = load_csv(
        "final_feature_importance.csv"
    )

    top_n = st.slider(
        "Number of Features",
        min_value=5,
        max_value=50,
        value=20,
        step=5
    )

    top_features = importance.nlargest(
        top_n, "Importance"
    ).sort_values("Importance")

    fig = px.bar(
        top_features,
        x="Importance",
        y="Feature",
        orientation="h",
        color_discrete_sequence=["#38BDF8"]
    )

    fig.update_layout(
        height=max(400, top_n * 23)
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption("""
    Unigram and bigram feature names represent hashed
    numerical bins. Multiple API patterns may map to
    the same bin.

    Extra Trees importance is impurity-based and does
    not establish causal relationships.
    """)
