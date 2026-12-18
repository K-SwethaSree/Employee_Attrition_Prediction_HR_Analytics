import datetime
import streamlit as st

from src.components import (
    load_custom_css,
    render_sidebar_header,
    render_footer
)
from src.data_loader import add_survey_response

st.set_page_config(
    page_title="Employee Feedback | FeedbackAI",
    page_icon="📝",
    layout="wide"
)

load_custom_css()
render_sidebar_header()

st.title("Employee Feedback Portal")
st.write(
    "Share your workplace experience. You may submit feedback "
    "with your identity or anonymously."
)

anonymous = st.toggle(
    "Submit feedback anonymously",
    value=False
)

if anonymous:
    st.info(
        "Your name and employee ID will not be stored with this response. "
        "Avoid including identifying information in your written comments."
    )
else:
    st.info(
        "Your employee ID and name will be stored with your response "
        "and visible to authorized HR users."
    )

with st.form("employee_feedback_form", clear_on_submit=True):
    if not anonymous:
        employee_id = st.text_input("Employee ID")
        employee_name = st.text_input("Full Name")
    else:
        employee_id = ""
        employee_name = ""

    department = st.selectbox(
        "Department (optional)",
        [
            "Prefer not to say",
            "Engineering",
            "Sales",
            "HR",
            "Marketing",
            "Finance",
            "Product",
            "Operations"
        ]
    )

    satisfaction = st.slider(
        "Job Satisfaction",
        1, 5, 3
    )
    work_life_balance = st.slider(
        "Work-Life Balance",
        1, 5, 3
    )

    tenure = st.number_input(
        "Company Tenure (Years)",
        min_value=0.0,
        max_value=40.0,
        value=1.0,
        step=0.5
    )

    promotion = st.number_input(
        "Years Since Last Promotion",
        min_value=0.0,
        max_value=40.0,
        value=1.0,
        step=0.5
    )

    salary_level = st.selectbox(
        "Salary Category (optional)",
        ["Prefer not to say", "Low", "Medium", "High"]
    )

    feedback = st.text_area(
        "Your Feedback",
        placeholder=(
            "Share your experience about workload, career growth, "
            "management, workplace culture, or work-life balance."
        ),
        height=150
    )

    submitted = st.form_submit_button("Submit Feedback")

if submitted:
    employee_id = employee_id.strip().upper()
    employee_name = employee_name.strip()
    feedback = feedback.strip()

    if not anonymous and (not employee_id or not employee_name):
        st.error("Enter your employee ID and name, or choose anonymous submission.")
    elif not feedback:
        st.error("Please enter your feedback.")
    elif promotion > tenure:
        st.error("Years since promotion cannot exceed company tenure.")
    else:
        success = add_survey_response(
            is_anonymous=anonymous,
            employee_id=employee_id,
            name=employee_name,
            department="" if department == "Prefer not to say" else department,
            satisfaction_score=satisfaction,
            tenure_years=tenure,
            last_promotion_years=promotion,
            work_life_balance=work_life_balance,
            salary_level="" if salary_level == "Prefer not to say" else salary_level,
            feedback_text=feedback,
            timestamp=datetime.datetime.now().astimezone().isoformat()
        )

        if success:
            st.success(
                "Your feedback was submitted successfully. "
                + (
                    "Your response was saved without your name or employee ID."
                    if anonymous else
                    "Your identified response was recorded."
                )
            )
        else:
            st.error("The feedback could not be saved. Please contact the administrator.")

st.caption(
    "Survey responses are used for feedback analytics. They are not "
    "direct inputs to the IBM-trained attrition prediction model."
)

render_footer()