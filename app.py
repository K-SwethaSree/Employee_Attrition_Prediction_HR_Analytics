import streamlit as st

from src.components import (
    load_custom_css,
    render_sidebar_header,
    render_footer
)

st.set_page_config(
    page_title="FeedbackAI | Talent Attrition & Sentiment Engine",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_custom_css()
render_sidebar_header()

st.title("FeedbackAI")
st.subheader("Employee Feedback and Attrition Research Platform")

st.write(
    "A platform for collecting workplace feedback, analyzing "
    "employee sentiment, and presenting workforce insights."
)

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Employee Portal")
    st.write(
        "Employees can submit identified or anonymous feedback "
        "about satisfaction, workplace culture, career growth, "
        "and work-life balance."
    )

with col2:
    st.subheader("Authorized Dashboards")
    st.write(
        "HR and CEO users can access their respective dashboards "
        "after signing in with authorized credentials."
    )

st.info(
    "Use the Survey Submission page to share your feedback. "
    "Staff dashboards require authorized login."
)

st.caption(
    "The IBM HR Analytics attrition model is a separate research "
    "component. Survey submissions are not used as its direct inputs."
)

render_footer()
