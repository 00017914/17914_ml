
import streamlit as st
import pandas as pd
import plotly.express as px

from utils import load_csv, load_metadata


st.set_page_config(
    page_title="Dataset and EDA",
    page_icon="📊",
    layout="wide"
)

metadata = load_metadata()

st.title("📊 Dataset and Exploratory Data Analysis")

st.write("""
Explore the malware dataset, class distribution,
behavioural characteristics and data cleaning process.
""")

st.divider()


# Dataset overview
st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Original Samples",
    f"{metadata['original_samples']:,}"
)

col2.metric(
    "Cleaned Samples",
    f"{metadata['cleaned_samples']:,}"
)

col3.metric(
    "Removed Samples",
    metadata["removed_samples"]
)

col4.metric(
    "Malware Families",
    metadata["number_of_classes"]
)


# Organise analysis into tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Class Distribution",
    "Data Cleaning",
    "API Behaviour",
    "Dataset Information"
])


with tab1:

    st.subheader("Malware Family Distribution")

    distribution = load_csv(
        "class_distribution_comparison.csv",
        index_col=0
    )

    distribution.index.name = "Malware Family"

    chart_data = distribution.reset_index()

    # Compare class distribution before and after cleaning
    fig = px.bar(
        chart_data,
        x="Malware Family",
        y=["Before Cleaning", "After Cleaning"],
        barmode="group",
        color_discrete_sequence=[
            "#64748B",
            "#38BDF8"
        ]
    )

    fig.update_layout(
        xaxis_title="Malware Family",
        yaxis_title="Number of Samples",
        legend_title="Dataset",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        distribution,
        use_container_width=True
    )

    st.info("""
    The dataset contains unequal numbers of samples across
    malware families. Macro F1 was therefore selected as
    the primary model comparison metric.
    """)


with tab2:

    st.subheader("Duplicate Detection and Data Cleaning")

    cleaning = load_csv(
        "data_cleaning_summary.csv"
    )

    st.dataframe(
        cleaning,
        hide_index=True,
        use_container_width=True
    )

    # Calculate the proportion of removed samples
    removed_percentage = (
        metadata["removed_samples"]
        / metadata["original_samples"]
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Removed Samples",
        f"{removed_percentage:.2%}"
    )

    col2.metric(
        "Exact Duplicate Overlap After Cleaning",
        0
    )

    # Visualise retained and removed samples
    cleaning_chart = pd.DataFrame({
        "Category": [
            "Retained Samples",
            "Removed Samples"
        ],
        "Samples": [
            metadata["cleaned_samples"],
            metadata["removed_samples"]
        ]
    })

    fig = px.pie(
        cleaning_chart,
        names="Category",
        values="Samples",
        hole=0.55,
        color_discrete_sequence=[
            "#38BDF8",
            "#F87171"
        ]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    ### Cleaning Methodology

    1. Generate SHA-256 fingerprints of API-call sequences.
    2. Identify identical sequences.
    3. Remove groups containing conflicting malware labels.
    4. Retain one sample from each remaining duplicate group.
    5. Create a new stratified training and testing split.
    """)

    st.success("""
    No identical sequence hashes overlap between the final
    training and testing partitions.
    """)

    st.caption(
        "Near-duplicate sequences were not independently detected."
    )


with tab3:

    st.subheader("API-call Behaviour")

    # Load exported exploratory analysis results
    try:

        top_api = load_csv("top_api_calls.csv")

        st.write("Most frequent API calls in the original analysis")

        # Use the first two exported columns
        api_column = top_api.columns[0]
        frequency_column = top_api.columns[1]

        fig = px.bar(
            top_api.head(20).sort_values(frequency_column),
            x=frequency_column,
            y=api_column,
            orientation="h",
            color_discrete_sequence=["#38BDF8"]
        )

        fig.update_layout(height=550)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "These frequencies come from the initial "
            "training-data analysis before duplicate removal."
        )

    except FileNotFoundError:

        st.info("API frequency results are not available.")

    st.subheader("API Sequence Lengths")

    try:

        eda_data = load_csv("eda_data.csv")

        if {"family", "sequence_length"}.issubset(
            eda_data.columns
        ):

            fig = px.box(
                eda_data,
                x="family",
                y="sequence_length",
                color="family",
                log_y=True
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="Malware Family",
                yaxis_title="Sequence Length (Log Scale)",
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Sequence length statistics from the original dataset."
            )

    except FileNotFoundError:

        st.info("Sequence length results are not available.")


with tab4:

    st.subheader("Dataset Source")

    st.markdown("""
    **Dataset:** Malware API Call Classification Dataset

    **Data type:** Dynamic Windows API-call sequences

    **Task:** Multi-class malware family classification

    **Target variable:** Malware family

    **Source:**
    [Malware API Classification Repository]
    (https://github.com/ocatak/malware_api_class)
    """)

    st.subheader("Final Dataset Partition")

    split_data = pd.DataFrame({
        "Partition": ["Training", "Testing"],
        "Samples": [
            metadata["training_samples"],
            metadata["testing_samples"]
        ]
    })

    fig = px.pie(
        split_data,
        names="Partition",
        values="Samples",
        hole=0.5,
        color_discrete_sequence=[
            "#38BDF8",
            "#818CF8"
        ]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        split_data,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Stratified 80/20 split after exact duplicate removal."
    )
