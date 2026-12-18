import os
import shutil
import streamlit as st

from src.components import (
    load_custom_css,
    render_sidebar_header,
    render_footer
)
from src.data_loader import (
    get_feedback_filepath,
    get_template_filepath,
    load_feedback_data
)

st.set_page_config(
    page_title="Settings | FeedbackAI",
    page_icon="⚙️",
    layout="wide"
)

load_custom_css()
render_sidebar_header()

st.title("System Configuration")
st.write("Project status, data storage, and system diagnostics.")

st.subheader("System Information")

project_files = {
    "Calibrated SVM model": "models/calibrated_svm.joblib",
    "Risk prediction report": "reports/attrition_risk_predictions.csv",
    "Optimization report": "reports/optimization_comparison.csv",
    "Threshold report": "reports/threshold_comparison.csv",
    "Grouped SHAP report": "reports/shap/shap_grouped_feature_importance.csv"
}

for label, path in project_files.items():
    exists = os.path.exists(path)
    st.write(
        f"{'✅' if exists else '❌'} **{label}:** "
        f"{'Available' if exists else 'Not found'}"
    )

st.markdown("---")
st.subheader("Feedback Database")

db_path = get_feedback_filepath()
template_path = get_template_filepath()
feedback_df = load_feedback_data()

c1, c2 = st.columns(2)
c1.metric("Feedback Records", len(feedback_df))
c2.metric(
    "Database File",
    "Available" if os.path.exists(db_path) else "Not found"
)

st.write("**Database path:**", db_path)
st.write("**Template path:**", template_path)

st.markdown("---")
st.subheader("Reset Feedback Database")

st.warning(
    "Resetting the database replaces the active feedback CSV with the "
    "template. Existing survey submissions may be lost. Make a backup first."
)

confirm_reset = st.checkbox(
    "I understand that resetting may overwrite submitted feedback."
)

if st.button(
    "Reset Active Database to Template",
    disabled=not confirm_reset
):
    if not os.path.exists(template_path):
        st.error("Template file was not found. Database was not changed.")
    else:
        try:
            backup_path = db_path + ".backup"
            if os.path.exists(db_path):
                shutil.copy2(db_path, backup_path)

            shutil.copy2(template_path, db_path)
            st.success(
                "Database reset successfully. "
                f"Previous data backup: {backup_path}"
                if os.path.exists(backup_path)
                else "Database reset successfully."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Database reset failed: {exc}")

st.markdown("---")
st.subheader("Model and NLP Information")

st.write(
    "**Attrition model:** Calibrated SVM trained using the IBM HR Analytics dataset."
)
st.write(
    "**Feedback sentiment:** Local dictionary-based sentiment scoring."
)
st.write(
    "**Data separation:** Survey feedback records are not used as direct "
    "inputs to the IBM attrition model."
)

render_footer()
