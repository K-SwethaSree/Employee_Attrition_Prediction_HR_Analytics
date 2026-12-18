# AI-ENABLED WORKFORCE SENTIMENT ANALYSIS FOR EARLY ATTRITION RISK ASSESSMENT

An intelligent, modular Streamlit-based workforce analytics application designed to analyze employee feedback, understand workplace sentiment, and evaluate historical employee attrition patterns using machine learning.

The system combines text-based sentiment analysis, historical HR data analysis, explainable machine learning, and role-based dashboards to support data-driven workforce insights.

## 🚀 Key Features

### 1. Organization Overview Dashboard (`app.py`)
- Provides an overview of submitted employee feedback.
- Displays feedback statistics and sentiment summaries.
- Presents department-level satisfaction insights.
- Offers a centralized entry point to the application's modules.

### 2. Employee Feedback Analytics (`pages/1_📊_Feedback_Analytics.py`)
- Analyzes written employee comments using lexicon-based sentiment analysis.
- Identifies positive and negative expressions.
- Extracts frequently occurring keywords and feedback themes.
- Provides department-wise and sentiment-based filtering.
- Supports detailed feedback review for authorized HR users.

### 3. Historical Attrition Analysis (`pages/2_🔮_Attrition_Risk.py`)
- Evaluates employee attrition patterns using historical HR data.
- Compares Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine algorithms.
- Displays classification performance metrics, including accuracy, precision, recall, F1-score, and ROC-AUC.
- Presents historical attrition risk assessment results.
- Integrates SHAP-based explainability to examine model feature contributions.

### 4. Employee Survey Submission (`pages/3_📝_Survey_Submission.py`)
- Provides an interactive employee feedback submission form.
- Supports both identified and anonymous feedback submissions.
- Collects satisfaction scores, department information, work-related details, and written comments.
- Stores submitted responses for subsequent feedback analysis.

### 5. System Settings (`pages/4_⚙️_Settings.py`)
- Provides application diagnostics and data-management utilities.
- Supports feedback data inspection and recovery operations.
- Includes system-level configuration and maintenance functionality.

### 6. Role-Based Access Control
- Implements username and password-based authentication.
- Uses password hashing for credential verification.
- Provides separate access for HR and CEO roles.
- HR users can access detailed feedback analytics and historical attrition evaluation.
- CEO users can view organization-level aggregated information.
- Restricts access to protected dashboard pages according to user roles.

---

## 🧠 Machine Learning and Analytical Techniques

| Component | Techniques |
|---|---|
| Sentiment Analysis | Lexicon-based sentiment scoring and keyword extraction |
| Attrition Classification | Logistic Regression |
| Attrition Classification | Decision Tree |
| Attrition Classification | Random Forest |
| Attrition Classification | Support Vector Machine (SVM) |
| Feature Engineering | Promotion Stagnation Ratio and Satisfaction-Tenure Interaction |
| Explainable AI | SHAP (SHapley Additive exPlanations) |
| Data Preprocessing | Missing-value handling, scaling, and categorical encoding |
| Model Evaluation | Stratified train-test split and cross-validation |

## 📂 Project Structure

```text
EmployeeFeedbackAI/
│
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
│
├── .streamlit/
│   └── secrets.toml
│
├── assets/
│   └── custom.css
│
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│   ├── feedback.csv
│   └── feedback_template.csv
│
├── models/
│   ├── calibrated_svm.joblib
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   └── svm.joblib
│
├── reports/
│   ├── optimization_comparison.csv
│   ├── threshold_comparison.csv
│   └── shap/
│       ├── shap_grouped_feature_importance.csv
│       ├── shap_feature_importance.csv
│       ├── shap_bar.png
│       └── shap_beeswarm.png
│
├── pages/
│   ├── 1_📊_Feedback_Analytics.py
│   ├── 2_🔮_Attrition_Risk.py
│   ├── 3_📝_Survey_Submission.py
│   ├── 4_⚙️_Settings.py
│   └── 5_🏢_CEO_Dashboard.py
│
├── scripts/
│   └── create_account_hash.py
│
└── src/
    ├── __init__.py
    ├── components.py
    ├── data_loader.py
    ├── sentiment_analyzer.py
    ├── model_predictor.py
    ├── feature_engineering.py
    ├── model_training.py
    ├── risk_assessment.py
    └── evaluation.py
```

## 🎨 User Interface and Design

The application uses Streamlit with custom CSS styling to provide a consistent dashboard experience.

Design elements include:

- Custom dashboard components and metric cards.
- Consistent typography, spacing, and visual hierarchy.
- Sentiment indicators for feedback interpretation.
- Interactive Plotly visualizations.
- Department-wise analytical summaries.
- Separate HR and CEO dashboard experiences.
- Responsive navigation through Streamlit's multipage structure.

---

## 📊 Dataset

The attrition classification component uses the **IBM HR Analytics Employee Attrition and Performance** dataset.

Dataset characteristics:
- 1,470 employee records.
- 35 original attributes.
- Binary attrition target.
- 1,233 records labelled as No Attrition.
- 237 records labelled as Attrition.

The dataset is used for historical model development and evaluation. It is not a live employee database.

Employee feedback submissions are maintained separately and are used for sentiment analysis.

---

## 🔍 Explainable AI

SHAP is incorporated to improve the interpretability of the historical attrition classification model.

It helps examine:
- Features contributing to model predictions.
- Overall feature importance.
- Individual prediction explanations.
- Relationships between input attributes and model outputs.

SHAP explanations represent model contributions and should not be interpreted as proof of causal relationships.

---

## 🔐 Privacy and Security

The application incorporates basic privacy and access-control measures:

- Anonymous feedback submission.
- Password-hash-based credential verification.
- Role-based access restrictions.
- Separate HR and CEO dashboard views.
- Aggregated information for executive-level reporting.

The current implementation is a research prototype. Production deployment would require additional security measures, database access controls, secure session management, audit logging, and privacy validation.

---

## 🛠️ Technology Stack

- **Programming Language:** Python
- **Frontend and Application Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Data Visualization:** Plotly, Matplotlib
- **Explainable AI:** SHAP
- **Text Analytics:** Lexicon-based sentiment analysis
- **Data Storage:** CSV-based storage
- **Development Environment:** VS Code / WSL Ubuntu

---

## 🎯 Project Objective

The primary objective is to develop an integrated workforce analytics platform that helps organizations understand employee feedback and examine historical attrition patterns through machine learning.

By combining sentiment analysis, predictive modelling, explainability, and role-based dashboards, the system demonstrates how different analytical techniques can support more informed HR decision-making.

---

## Output

<img width="1902" height="1031" alt="Screenshot 2026-12-18 214327" src="https://github.com/user-attachments/assets/eba7d984-6e6f-4960-b4b5-770007085c9d" />

<img width="1911" height="1037" alt="Screenshot 2026-12-18 214352" src="https://github.com/user-attachments/assets/78d43344-40d6-45a9-bdad-767e8826a206" />

<img width="1917" height="1026" alt="Screenshot 2026-12-18 214409" src="https://github.com/user-attachments/assets/a5adf151-0a54-4f47-938d-fd46a0e86903" />

<img width="1906" height="780" alt="Screenshot 2026-12-18 214549" src="https://github.com/user-attachments/assets/b06cc00a-296b-4e87-ba3a-9f7ef1698169" />

<img width="1916" height="1028" alt="Screenshot 2026-12-18 214602" src="https://github.com/user-attachments/assets/352667ae-f0ef-4043-8d44-4644db0833c7" />

---

## 🔮 Future Enhancements

- Multilingual employee feedback sentiment analysis.
- Context-aware NLP models for improved text interpretation.
- Secure relational database integration.
- Temporal attrition analysis using longitudinal HR records.
- Enhanced model calibration and fairness evaluation.
- Advanced privacy and audit mechanisms.
- Research into validated integration of sentiment features with attrition prediction.

---

## 👩‍💻 Author

**K. Swetha Sree**

Department of Computer Science and Engineering (Data Science)  
Malla Reddy Engineering College for Women  
Hyderabad, Telangana, India.

---

**Project Category:** Artificial Intelligence | Machine Learning | Natural Language Processing | Human Resource Analytics
