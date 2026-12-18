import os
import streamlit as st
import pandas as pd
import plotly.express as px
from src.auth import require_role

from src.components import (
    load_custom_css,
    render_sidebar_header,
    render_footer
)

st.set_page_config(
    page_title="Attrition Model Evaluation | FeedbackAI",
    page_icon="🔮",
    layout="wide"
)

load_custom_css()
render_sidebar_header()
require_role(["HR"])

st.title("Attrition Model Evaluation")
st.write(
    "Evaluation of the trained attrition model on the held-out "
    "IBM HR Analytics test dataset."
)

st.warning(
    "Research limitation: these are historical IBM dataset test records, "
    "not live employees or the people in the feedback survey. Risk categories "
    "are provisional threshold-based groupings and should not be used to "
    "make employment decisions."
)

risk_path = "reports/attrition_risk_predictions.csv"
optimization_path = "reports/optimization_comparison.csv"
threshold_path = "reports/threshold_comparison.csv"
shap_path = "reports/shap/shap_grouped_feature_importance.csv"

if not os.path.exists(risk_path):
    st.error(f"Required report not found: {risk_path}")
    st.stop()

risk_df = pd.read_csv(risk_path)

required_columns = {
    "Test_Record_ID",
    "Attrition_Probability_Percent",
    "Risk_Category",
    "Actual_Attrition"
}

if not required_columns.issubset(risk_df.columns):
    st.error(
        "The attrition report does not contain the expected columns. "
        f"Found: {risk_df.columns.tolist()}"
    )
    st.stop()

risk_df["Attrition_Probability_Percent"] = pd.to_numeric(
    risk_df["Attrition_Probability_Percent"], errors="coerce"
)
risk_df["Actual_Attrition"] = pd.to_numeric(
    risk_df["Actual_Attrition"], errors="coerce"
)
risk_df = risk_df.dropna(
    subset=[
        "Attrition_Probability_Percent",
        "Actual_Attrition"
    ]
)

total = len(risk_df)
actual_yes = int((risk_df["Actual_Attrition"] == 1).sum())
actual_no = int((risk_df["Actual_Attrition"] == 0).sum())

c1, c2, c3 = st.columns(3)
c1.metric("Held-out Test Records", total)
c2.metric("Actual Attrition Cases", actual_yes)
c3.metric("Actual Non-Attrition Cases", actual_no)

st.subheader("Predicted Risk Category Distribution")

risk_counts = (
    risk_df["Risk_Category"]
    .value_counts()
    .rename_axis("Risk Category")
    .reset_index(name="Records")
)

fig = px.bar(
    risk_counts,
    x="Risk Category",
    y="Records",
    color="Risk Category"
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Predicted Category vs Actual Outcome")

cross_tab = pd.crosstab(
    risk_df["Risk_Category"],
    risk_df["Actual_Attrition"].map({
        0: "Actual: No Attrition",
        1: "Actual: Attrition"
    }),
    margins=True
)
st.dataframe(cross_tab, use_container_width=True)

st.caption(
    "This table compares provisional probability bands with actual test labels. "
    "It is not a substitute for threshold-specific precision, recall, F1, "
    "ROC-AUC, average precision, or calibration evaluation."
)

st.subheader("Held-out Prediction Records")

st.dataframe(
    risk_df.sort_values(
        "Attrition_Probability_Percent", ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

if os.path.exists(optimization_path):
    st.markdown("---")
    st.subheader("Cross-validation Model Comparison")
    optimization = pd.read_csv(optimization_path)
    st.dataframe(optimization, use_container_width=True, hide_index=True)

if os.path.exists(threshold_path):
    st.markdown("---")
    st.subheader("Classification Threshold Comparison")
    thresholds = pd.read_csv(threshold_path)
    st.dataframe(thresholds, use_container_width=True, hide_index=True)

    st.caption(
        "Lowering a classification threshold can increase recall while "
        "also increasing false positives. Select a threshold using a "
        "predefined validation strategy and the intended application."
    )

if os.path.exists(shap_path):
    st.markdown("---")
    st.subheader("Grouped SHAP Feature Importance")
    shap_df = pd.read_csv(shap_path)

    if {
        "Original_Feature",
        "Mean_Absolute_SHAP_Sum"
    }.issubset(shap_df.columns):
        shap_df = shap_df.sort_values(
            "Mean_Absolute_SHAP_Sum", ascending=False
        )
        st.dataframe(
            shap_df.head(20),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            shap_df.head(15).sort_values(
                "Mean_Absolute_SHAP_Sum"
            ),
            x="Mean_Absolute_SHAP_Sum",
            y="Original_Feature",
            orientation="h",
            labels={
                "Mean_Absolute_SHAP_Sum": "Mean absolute SHAP contribution",
                "Original_Feature": "Feature"
            }
        )
        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "SHAP values describe model contributions for the analyzed data. "
        "They do not establish causal reasons for employee attrition."
    )

render_footer()
