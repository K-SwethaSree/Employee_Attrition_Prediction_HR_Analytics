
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
from src.sentiment_analyzer import (
    analyze_sentiment,
    categorize_feedback,
    extract_keywords
)

st.set_page_config(
    page_title="Feedback Analytics | FeedbackAI",
    page_icon="📊",
    layout="wide"
)

load_custom_css()
render_sidebar_header()
require_role(["HR"])

st.title("Feedback Analytics Portal")
st.write(
    "Explore feedback sentiment, recurring themes, keywords, "
    "and department-level patterns."
)

df = load_feedback_data()

if df.empty:
    st.warning("No feedback records are available yet.")
    render_footer()
    st.stop()

df["feedback_text"] = df["feedback_text"].fillna("").astype(str)
df["sentiment_score"] = df["feedback_text"].apply(analyze_sentiment)
df["sentiment_label"] = df["sentiment_score"].apply(
    lambda x: "Positive" if x > 0.1
    else ("Negative" if x < -0.1 else "Neutral")
)
df["themes"] = df["feedback_text"].apply(categorize_feedback)
df["keywords"] = df["feedback_text"].apply(extract_keywords)

st.sidebar.subheader("Filter Feedback")

departments = ["All"] + sorted(
    df["department"].dropna().astype(str).unique().tolist()
)
selected_dept = st.sidebar.selectbox("Department", departments)

sentiments = ["All", "Positive", "Neutral", "Negative"]
selected_sentiment = st.sidebar.selectbox("Sentiment", sentiments)

filtered = df.copy()

if selected_dept != "All":
    filtered = filtered[filtered["department"] == selected_dept]

if selected_sentiment != "All":
    filtered = filtered[
        filtered["sentiment_label"] == selected_sentiment
    ]

st.caption(f"Showing {len(filtered)} of {len(df)} submissions.")

if filtered.empty:
    st.info("No records match the selected filters.")
    render_footer()
    st.stop()

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Filtered Submissions", len(filtered))
metric2.metric(
    "Positive Sentiment",
    f"{(filtered['sentiment_label'] == 'Positive').mean() * 100:.1f}%"
)
metric3.metric(
    "Negative Sentiment",
    f"{(filtered['sentiment_label'] == 'Negative').mean() * 100:.1f}%"
)

left, right = st.columns(2)

with left:
    st.subheader("Feedback Themes")
    themes = [
        theme
        for theme_list in filtered["themes"]
        for theme in theme_list
    ]

    if themes:
        theme_counts = (
            pd.Series(themes)
            .value_counts()
            .rename_axis("Theme")
            .reset_index(name="Mentions")
        )
        fig = px.bar(
            theme_counts,
            x="Mentions",
            y="Theme",
            orientation="h"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No themes found.")

with right:
    st.subheader("Common Keywords")
    keywords = [
        word
        for keyword_list in filtered["keywords"]
        for word in keyword_list
    ]

    if keywords:
        keyword_counts = (
            pd.Series(keywords)
            .value_counts()
            .head(10)
            .rename_axis("Keyword")
            .reset_index(name="Count")
        )
        fig = px.bar(
            keyword_counts,
            x="Keyword",
            y="Count"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No keywords found.")

st.subheader("Sentiment Review Feed")

for _, row in filtered.sort_values(
    "timestamp", ascending=False
).iterrows():
    with st.expander(
        f"{row.get('employee_id', 'N/A')} | "
        f"{row.get('department', 'N/A')} | "
        f"{row['sentiment_label']}"
    ):
        st.write("**Employee:**", row.get("name", "N/A"))
        st.write("**Date:**", row.get("timestamp", "N/A"))
        st.write("**Sentiment score:**", row["sentiment_score"])
        st.write("**Themes:**", ", ".join(row["themes"]))
        st.write("**Keywords:**", ", ".join(row["keywords"]))
        st.write("**Feedback:**")
        st.write(row["feedback_text"])

st.caption(
    "Sentiment is estimated using a local word-list method. "
    "It is not a trained language model and may miss context, sarcasm, "
    "and complex negation."
)

render_footer()
