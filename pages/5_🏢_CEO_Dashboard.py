import streamlit as st
import pandas as pd
import plotly.express as px

from src.auth import require_role
from src.components import (
    load_custom_css,
    render_sidebar_header,
    render_footer
)
from src.data_loader import load_feedback_data
from src.sentiment_analyzer import analyze_sentiment

st.set_page_config(
    page_title="CEO Dashboard | FeedbackAI",
    page_icon="🏢",
    layout="wide"
)

load_custom_css()
render_sidebar_header()
require_role(["CEO"])

st.title("Executive Organization Dashboard")
st.write(
    "Aggregated workforce feedback, satisfaction, sentiment, "
    "and department-level indicators."
)

df = load_feedback_data()

if df.empty:
    st.info("No feedback submissions are available yet.")
    render_footer()
    st.stop()

df["feedback_text"] = df["feedback_text"].fillna("").astype(str)
df["sentiment_score"] = df["feedback_text"].apply(analyze_sentiment)

df["sentiment_label"] = df["sentiment_score"].apply(
    lambda x: "Positive" if x > 0.1
    else ("Negative" if x < -0.1 else "Neutral")
)

df["satisfaction_score"] = pd.to_numeric(
    df["satisfaction_score"], errors="coerce"
)
df["work_life_balance"] = pd.to_numeric(
    df["work_life_balance"], errors="coerce"
)

total = len(df)
anonymous_count = int(df["is_anonymous"].sum())
identified_count = total - anonymous_count

avg_satisfaction = df["satisfaction_score"].mean()
avg_wlb = df["work_life_balance"].mean()
negative_pct = (df["sentiment_label"] == "Negative").mean() * 100

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Total Responses", total)
c2.metric("Anonymous Responses", anonymous_count)
c3.metric("Identified Responses", identified_count)
c4.metric(
    "Average Satisfaction",
    f"{avg_satisfaction:.2f}/5" if pd.notna(avg_satisfaction) else "N/A"
)
c5.metric("Negative Sentiment", f"{negative_pct:.1f}%")

st.markdown("---")

left, right = st.columns(2)

with left:
    st.subheader("Department Satisfaction")

    dept = (
        df.dropna(subset=["satisfaction_score"])
        .groupby("department", dropna=False)
        ["satisfaction_score"]
        .mean()
        .reset_index()
    )

    if not dept.empty:
        fig = px.bar(
            dept,
            x="department",
            y="satisfaction_score",
            range_y=[0, 5],
            labels={
                "department": "Department",
                "satisfaction_score": "Average Satisfaction"
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No department satisfaction data available.")

with right:
    st.subheader("Overall Sentiment")

    sentiment = (
        df["sentiment_label"]
        .value_counts()
        .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
        .rename_axis("Sentiment")
        .reset_index(name="Responses")
    )

    fig = px.pie(
        sentiment,
        names="Sentiment",
        values="Responses",
        hole=0.45
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("Feedback Submission Type")

submission_types = pd.DataFrame({
    "Submission Type": ["Anonymous", "Identified"],
    "Responses": [anonymous_count, identified_count]
})

fig = px.bar(
    submission_types,
    x="Submission Type",
    y="Responses"
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Department Response Overview")

department_overview = (
    df.groupby("department", dropna=False)
    .agg(
        Responses=("response_id", "count"),
        Average_Satisfaction=("satisfaction_score", "mean"),
        Average_Work_Life_Balance=("work_life_balance", "mean"),
        Negative_Sentiment=(
            "sentiment_label",
            lambda s: (s == "Negative").mean() * 100
        )
    )
    .reset_index()
)

st.dataframe(
    department_overview.round(2),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Executive view contains aggregated information only. "
    "Individual names, employee IDs, and written feedback comments "
    "are intentionally excluded. Sentiment is estimated using a "
    "dictionary-based method, not a trained language model."
)

st.warning(
    "These indicators describe submitted survey responses only. "
    "They should not be interpreted as representative of all employees "
    "without assessing response coverage and sampling bias."
)

render_footer()