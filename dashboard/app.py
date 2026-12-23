from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"

TOTAL = 7902
RESISTANT = 2372
SUSCEPTIBLE = 5530
FEATURE_COUNT = 596
MISSING_VALUES = 0
METADATA_COLUMNS = 7

st.set_page_config(
    page_title="E. coli AMR Research Dashboard",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 E. coli AMR Research Dashboard")
st.caption("Ciprofloxacin Resistance Analysis | Research Project")

st.info(
    "This dashboard presents research findings on E. coli "
    "ciprofloxacin resistance. It is intended for research and "
    "educational purposes, not clinical diagnosis."
)


@st.cache_data
def load_importance():
    return pd.read_csv(DATA / "random_forest_feature_importance.csv")


@st.cache_data
def load_internal():
    return pd.read_csv(DATA / "internal_holdout_metrics.csv")


@st.cache_data
def load_external():
    return pd.read_csv(DATA / "pataki_external_metrics_provisional.csv")


try:
    importance = load_importance()
    internal = load_internal()
    external = load_external()
except Exception as error:
    st.error(f"Could not load project results: {error}")
    st.stop()


st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select section",
    [
        "Project Overview",
        "Dataset Analysis",
        "Model Performance",
        "Important Features",
        "Research Conclusion"
    ]
)

if page == "Project Overview":
    st.header("Project Overview")
    st.write(
        "This project analyses genomic features associated with "
        "ciprofloxacin resistance in Escherichia coli (E. coli). "
        "Machine learning models were developed using genomic "
        "features from CARD, ResFinder and PointFinder."
    )

    a, b, c = st.columns(3)
    a.metric("Genomes analysed", f"{TOTAL:,}")
    b.metric("Genomic features", f"{FEATURE_COUNT}")
    c.metric("Resistance classes", "2")

    st.subheader("Project Workflow")
    st.markdown("""
    1. **Data collection** – E. coli genomic and phenotype data.
    2. **Feature extraction** – CARD, ResFinder and PointFinder.
    3. **Dataset preparation** – 596 genomic features.
    4. **Model development** – Random Forest and Logistic Regression.
    5. **Evaluation** – Internal holdout and external evaluation.
    """)

elif page == "Dataset Analysis":
    st.header("Dataset Analysis")

    a, b, c = st.columns(3)
    a.metric("Total genomes", f"{TOTAL:,}")
    b.metric("Resistant", f"{RESISTANT:,}")
    c.metric("Susceptible", f"{SUSCEPTIBLE:,}")

    counts = pd.DataFrame({
        "Phenotype": ["Resistant", "Susceptible"],
        "Genomes": [RESISTANT, SUSCEPTIBLE]
    })

    fig = px.pie(
        counts,
        names="Phenotype",
        values="Genomes",
        title="Distribution of Resistance Phenotypes",
        hole=0.4
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Information")
    st.write(f"- Total records: {TOTAL:,}")
    st.write(f"- Metadata columns: {METADATA_COLUMNS}")
    st.write(f"- Genomic features: {FEATURE_COUNT}")
    st.write(f"- Missing values in source dataset: {MISSING_VALUES}")

    st.caption(
        "Dataset summary is displayed here; the full genomic dataset "
        "is not distributed with this dashboard."
    )

elif page == "Model Performance":
    st.header("Model Performance")

    st.subheader("Internal Holdout Evaluation")
    st.caption("Evaluation on 1,380 held-out genomes.")

    selected = internal[
        internal["dataset"] == "Primary_596"
    ].copy()

    selected["model"] = selected["model"].replace({
        "Random_Forest": "Random Forest",
        "Logistic_Regression": "Logistic Regression"
    })

    chart_data = selected[
        selected["model"].isin(
            ["Random Forest", "Logistic Regression"]
        )
    ]

    fig = px.bar(
        chart_data,
        x="model",
        y="accuracy",
        title="Internal Holdout Accuracy",
        text=chart_data["accuracy"].map(lambda x: f"{x:.1%}"),
        range_y=[0, 1]
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        chart_data[
            ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
        ].style.format({
            "accuracy": "{:.2%}",
            "precision": "{:.2%}",
            "recall": "{:.2%}",
            "f1": "{:.2%}",
            "roc_auc": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.subheader("External Evaluation — Pataki Dataset")
    st.warning(
        "These external evaluation results are provisional. "
        "The external dataset has assembly availability and "
        "phenotype-selection limitations."
    )

    ext = external.copy()
    ext["model"] = ext["model"].replace({
        "Random_Forest": "Random Forest",
        "Logistic_Regression": "Logistic Regression"
    })

    fig = px.bar(
        ext,
        x="model",
        y="accuracy",
        title="External Dataset Accuracy",
        text=ext["accuracy"].map(lambda x: f"{x:.1%}"),
        range_y=[0, 1]
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        ext[
            ["model", "n", "accuracy", "precision", "recall", "f1", "roc_auc"]
        ].style.format({
            "accuracy": "{:.2%}",
            "precision": "{:.2%}",
            "recall": "{:.2%}",
            "f1": "{:.2%}",
            "roc_auc": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

elif page == "Important Features":
    st.header("Important Resistance-Associated Features")
    st.write(
        "The Random Forest model assigns importance scores to "
        "genomic features. Higher scores indicate greater influence "
        "on the model's predictions."
    )

    top = importance.sort_values(
        "importance", ascending=False
    ).head(10).sort_values("importance")

    fig = px.bar(
        top,
        x="importance",
        y="feature",
        orientation="h",
        title="Top 10 Features — Random Forest"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Feature importance does not establish biological causation."
    )

elif page == "Research Conclusion":
    st.header("Research Conclusion")

    st.write(
        "The project demonstrates the use of genomic features and "
        "machine learning to study ciprofloxacin resistance in "
        "Escherichia coli."
    )

    st.subheader("Key Findings")
    st.markdown("""
    - 7,902 genomes were included in the provisional research dataset.
    - 596 genomic features were used.
    - Random Forest and Logistic Regression were evaluated.
    - Internal holdout performance was stronger than external
      Pataki evaluation performance.
    - PointFinder mutations in gyrA and parC ranked highly in
      Random Forest feature importance.
    """)

    st.subheader("Limitations")
    st.markdown("""
    - Dataset labels and quality-control decisions are provisional.
    - External evaluation has potential selection bias.
    - External performance requires further validation.
    - The dashboard presents research results, not clinical advice.
    """)

st.divider()
st.caption(
    "E. coli Ciprofloxacin AMR Research | "
    "Research visualization only — not for clinical diagnosis."
)
