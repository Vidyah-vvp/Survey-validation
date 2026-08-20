import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import plotly.express as px


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Intelligent Survey Data Validation",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# BASIC STYLING
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 17px;
        color: #555555;
        margin-bottom: 20px;
    }

    .section-title {
        font-size: 24px;
        font-weight: 650;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SESSION STATE
# ============================================================

if "validation_result" not in st.session_state:
    st.session_state["validation_result"] = None

if "audit_trail" not in st.session_state:
    st.session_state["audit_trail"] = []

if "supervisor_name" not in st.session_state:
    st.session_state["supervisor_name"] = ""

if "correction_history" not in st.session_state:
    st.session_state["correction_history"] = []


# ============================================================
# LOAD ML MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load(
        "survey_anomaly_model.pkl"
    )

    preprocessor = joblib.load(
        "survey_preprocessor.pkl"
    )

    return model, preprocessor


try:

    model, preprocessor = load_model()

    model_loaded = True

except Exception as e:

    model_loaded = False
    model_error = str(e)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">'
    '📊 Intelligent Survey Data Validation Platform'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered survey data quality, anomaly detection, '
    'supervisor review and audit management system'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Upload & Validate",
        "Validation Results",
        "Data Quality Dashboard",
        "Supervisor Review",
        "Correct Survey Information",
        "Audit Trail"
    ]
)


# ============================================================
# MODEL STATUS
# ============================================================

if not model_loaded:

    st.sidebar.error(
        "ML Model could not be loaded"
    )

    if page != "Dashboard":

        st.error(
            "The ML model could not be loaded."
        )

        st.code(
            model_error
        )

        st.info(
            "Make sure the model files are compatible "
            "with your installed scikit-learn version."
        )

        st.stop()

else:

    st.sidebar.success(
        "ML Model: Active"
    )


# ============================================================
# REQUIRED COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "Age",
    "Gender",
    "Education",
    "Employment",
    "Monthly_Income",
    "Household_Size"
]


# ============================================================
# RULE VALIDATION
# ============================================================

def validate_record(row):

    errors = []

    # Age

    if row["Age"] < 18 or row["Age"] > 100:

        errors.append(
            "Invalid age"
        )

    # Household size

    if (
        row["Household_Size"] < 1
        or row["Household_Size"] > 20
    ):

        errors.append(
            "Invalid household size"
        )

    # Income

    if row["Monthly_Income"] < 0:

        errors.append(
            "Negative income"
        )

    # Retirement

    if (
        row["Employment"] == "Retired"
        and row["Age"] < 60
    ):

        errors.append(
            "Retired person below retirement age"
        )

    # Unemployment

    if (
        row["Employment"] == "Unemployed"
        and row["Monthly_Income"] > 0
    ):

        errors.append(
            "Unemployed person has income"
        )

    return errors


# ============================================================
# ML PREDICTION
# ============================================================

def run_ml_prediction(data):

    features = [
        "Age",
        "Gender",
        "Education",
        "Employment",
        "Monthly_Income",
        "Household_Size"
    ]

    input_data = data[features]

    processed_data = preprocessor.transform(
        input_data
    )

    predictions = model.predict(
        processed_data
    )

    raw_scores = model.decision_function(
        processed_data
    )

    predictions = np.where(
        predictions == -1,
        1,
        0
    )

    risk = -raw_scores

    min_risk = risk.min()
    max_risk = risk.max()

    if max_risk != min_risk:

        risk_score = (
            (risk - min_risk)
            /
            (max_risk - min_risk)
        ) * 100

    else:

        risk_score = np.zeros(
            len(risk)
        )

    return predictions, risk_score


# ============================================================
# EXPLANATION
# ============================================================

def generate_explanation(row):

    reasons = []

    if row["Age"] < 18 or row["Age"] > 100:

        reasons.append(
            "Age is outside the expected range"
        )

    if (
        row["Household_Size"] < 1
        or row["Household_Size"] > 20
    ):

        reasons.append(
            "Household size is outside the expected range"
        )

    if row["Monthly_Income"] < 0:

        reasons.append(
            "Monthly income is negative"
        )

    if (
        row["Employment"] == "Retired"
        and row["Age"] < 60
    ):

        reasons.append(
            "Retirement status is unusual for the given age"
        )

    if (
        row["Employment"] == "Unemployed"
        and row["Monthly_Income"] > 0
    ):

        reasons.append(
            "Income is reported despite unemployed status"
        )

    if row["ML_Prediction"] == 1:

        reasons.append(
            "The combination of survey attributes "
            "is unusual compared with learned patterns"
        )

    if len(reasons) == 0:

        reasons.append(
            "No significant unusual pattern detected"
        )

    return reasons


# ============================================================
# FEATURE STATISTICS
# ============================================================

def calculate_feature_statistics(data):

    numerical_features = [
        "Age",
        "Monthly_Income",
        "Household_Size"
    ]

    statistics = {}

    for feature in numerical_features:

        statistics[feature] = {

            "mean":
                data[feature].mean(),

            "std":
                data[feature].std(),

            "min":
                data[feature].min(),

            "max":
                data[feature].max()
        }

    return statistics


# ============================================================
# FEATURE DEVIATION
# ============================================================

def calculate_feature_deviation(
    value,
    mean,
    std
):

    if pd.isna(std) or std == 0:

        return 0

    deviation = (
        abs(value - mean)
        /
        std
    )

    return deviation


# ============================================================
# FEATURE LEVEL ANALYSIS
# ============================================================

def feature_level_analysis(
    row,
    statistics
):

    feature_results = []

    numerical_features = [
        "Age",
        "Monthly_Income",
        "Household_Size"
    ]

    feature_names = {

        "Age":
            "Age",

        "Monthly_Income":
            "Monthly Income",

        "Household_Size":
            "Household Size"
    }

    for feature in numerical_features:

        stats = statistics[feature]

        deviation = calculate_feature_deviation(
            row[feature],
            stats["mean"],
            stats["std"]
        )

        if deviation >= 3:

            status = "VERY UNUSUAL"

        elif deviation >= 2:

            status = "UNUSUAL"

        else:

            status = "NORMAL"

        feature_results.append({

            "Feature":
                feature_names[feature],

            "Value":
                row[feature],

            "Deviation":
                round(
                    deviation,
                    2
                ),

            "Status":
                status
        })

    return feature_results


# ============================================================
# FEATURE EXPLANATION
# ============================================================

def generate_feature_explanation(
    feature_results
):

    very_unusual = []

    unusual = []

    for item in feature_results:

        if item["Status"] == "VERY UNUSUAL":

            very_unusual.append(
                item["Feature"]
            )

        elif item["Status"] == "UNUSUAL":

            unusual.append(
                item["Feature"]
            )

    if very_unusual:

        return (
            "Highly unusual attributes: "
            +
            ", ".join(very_unusual)
        )

    if unusual:

        return (
            "Unusual attributes: "
            +
            ", ".join(unusual)
        )

    return (
        "No individual numerical attribute "
        "shows a strong deviation."
    )


# ============================================================
# FINAL VALIDATION
# ============================================================

def calculate_final_result(data):

    statistics = calculate_feature_statistics(
        data
    )

    # Rule validation

    data["Rule_Errors"] = data.apply(
        validate_record,
        axis=1
    )

    data["Rule_Error_Count"] = (
        data["Rule_Errors"].apply(len)
    )

    # Rule risk

    data["Rule_Risk_Score"] = (
        data["Rule_Error_Count"]
        .apply(
            lambda x:
            0 if x == 0
            else 60 if x == 1
            else 90
        )
    )

    # ML

    predictions, ml_risk = run_ml_prediction(
        data
    )

    data["ML_Prediction"] = predictions

    data["ML_Status"] = np.where(
        data["ML_Prediction"] == 1,
        "Anomaly",
        "Normal"
    )

    data["ML_Risk_Score"] = (
        np.round(
            ml_risk,
            2
        )
    )

    # Feature analysis

    data["Feature_Analysis"] = data.apply(

        lambda row:
        feature_level_analysis(
            row,
            statistics
        ),

        axis=1
    )

    data["Feature_Explanation"] = (
        data["Feature_Analysis"]
        .apply(
            generate_feature_explanation
        )
    )

    # Final risk

    data["Final_Risk_Score"] = (

        0.40 *
        data["Rule_Risk_Score"]

        +

        0.60 *
        data["ML_Risk_Score"]
    )

    data["Final_Risk_Score"] = (
        data["Final_Risk_Score"]
        .round(2)
    )

    # Risk level

    def risk_level(score):

        if score < 30:

            return "LOW"

        elif score < 60:

            return "MEDIUM"

        else:

            return "HIGH"

    data["Risk_Level"] = (
        data["Final_Risk_Score"]
        .apply(risk_level)
    )

    # Final status

    data["Final_Status"] = (
        data["Risk_Level"]
        .map({

            "LOW":
                "VALID",

            "MEDIUM":
                "NEEDS REVIEW",

            "HIGH":
                "INVESTIGATE"
        })
    )

    # Explanation

    data["Explanation"] = data.apply(

        lambda row:
        "; ".join(
            generate_explanation(row)
        ),

        axis=1
    )

    return data


# ============================================================
# AUDIT FUNCTION
# ============================================================

def add_audit_entry(
    action,
    record_number,
    supervisor,
    old_values=None,
    new_values=None
):

    entry = {

        "Timestamp":
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

        "Action":
            action,

        "Record":
            record_number,

        "Supervisor":
            supervisor,

        "Old Values":
            str(old_values)
            if old_values is not None
            else "",

        "New Values":
            str(new_values)
            if new_values is not None
            else ""
    }

    st.session_state[
        "audit_trail"
    ].append(entry)


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    st.header(
        "📊 Validation Dashboard"
    )

    st.info(
        "Upload a survey dataset to begin "
        "intelligent validation."
    )

    st.subheader(
        "System Architecture"
    )

    st.markdown(
        """
        **Survey Data**

        ↓

        **Preprocessing**

        ↓

        **Rule Engine + ML Anomaly Detection**

        ↓

        **Risk Scoring**

        ↓

        **Supervisor Review**

        ↓

        **Correction**

        ↓

        **Audit Trail**
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rule Engine",
        "Active"
    )

    col2.metric(
        "ML Model",
        "Isolation Forest"
    )

    col3.metric(
        "Validation",
        "Hybrid"
    )

    st.subheader(
        "Current Dataset Status"
    )

    result = st.session_state[
        "validation_result"
    ]

    if result is None:

        st.warning(
            "No dataset has been validated yet."
        )

    else:

        total = len(result)

        valid = (
            result["Risk_Level"] == "LOW"
        ).sum()

        review = (
            result["Risk_Level"] == "MEDIUM"
        ).sum()

        high = (
            result["Risk_Level"] == "HIGH"
        ).sum()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Records",
            total
        )

        c2.metric(
            "Valid",
            valid
        )

        c3.metric(
            "Needs Review",
            review
        )

        c4.metric(
            "High Risk",
            high
        )


# ============================================================
# UPLOAD & VALIDATE
# ============================================================

elif page == "Upload & Validate":

    st.header(
        "📁 Upload & Validate Survey Data"
    )

    uploaded_file = st.file_uploader(
        "Upload CSV Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(
                uploaded_file
            )

            st.success(
                f"{len(data)} records uploaded successfully."
            )

            st.subheader(
                "Dataset Preview"
            )

            st.dataframe(
                data.head(20),
                use_container_width=True
            )

            missing_columns = [

                column

                for column in REQUIRED_COLUMNS

                if column not in data.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    +
                    ", ".join(
                        missing_columns
                    )
                )

            else:

                if st.button(
                    "🔍 Validate Dataset",
                    type="primary"
                ):

                    with st.spinner(
                        "Running validation..."
                    ):

                        result = calculate_final_result(
                            data.copy()
                        )

                        st.session_state[
                            "validation_result"
                        ] = result

                        st.session_state[
                            "audit_trail"
                        ] = []

                    st.success(
                        "Validation completed successfully!"
                    )

        except Exception as e:

            st.error(
                "Error while reading the dataset."
            )

            st.exception(e)


# ============================================================
# VALIDATION RESULTS
# ============================================================

elif page == "Validation Results":

    st.header(
        "🔍 Validation Results"
    )

    result = st.session_state[
        "validation_result"
    ]

    if result is None:

        st.warning(
            "Please upload and validate a dataset first."
        )

    else:

        total = len(result)

        valid = (
            result["Risk_Level"] == "LOW"
        ).sum()

        review = (
            result["Risk_Level"] == "MEDIUM"
        ).sum()

        high = (
            result["Risk_Level"] == "HIGH"
        ).sum()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Records",
            total
        )

        c2.metric(
            "Valid",
            valid
        )

        c3.metric(
            "Needs Review",
            review
        )

        c4.metric(
            "High Risk",
            high
        )

        st.divider()

        risk_counts = (
            result["Risk_Level"]
            .value_counts()
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Level",
            "Count"
        ]

        fig = px.bar(
            risk_counts,
            x="Risk Level",
            y="Count",
            title="Risk Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        selected_risk = st.selectbox(
            "Filter Results",
            [
                "ALL",
                "LOW",
                "MEDIUM",
                "HIGH"
            ]
        )

        filtered = result.copy()

        if selected_risk != "ALL":

            filtered = filtered[
                filtered["Risk_Level"]
                == selected_risk
            ]

        display_columns = [

            "Age",
            "Gender",
            "Education",
            "Employment",
            "Monthly_Income",
            "Household_Size",
            "Rule_Errors",
            "ML_Status",
            "ML_Risk_Score",
            "Final_Risk_Score",
            "Risk_Level",
            "Final_Status",
            "Explanation",
            "Feature_Explanation"
        ]

        st.dataframe(
            filtered[
                display_columns
            ],
            use_container_width=True
        )

        csv = result.to_csv(
            index=False
        )

        st.download_button(
            "⬇️ Download Validated Dataset",
            data=csv,
            file_name=
            "validated_survey_results.csv",
            mime="text/csv"
        )


# ============================================================
# DATA QUALITY DASHBOARD
# ============================================================

elif page == "Data Quality Dashboard":

    st.header(
        "📈 Data Quality Dashboard"
    )

    result = st.session_state[
        "validation_result"
    ]

    if result is None:

        st.warning(
            "Validate a dataset first."
        )

    else:

        total = len(result)

        valid = (
            result["Risk_Level"] == "LOW"
        ).sum()

        review = (
            result["Risk_Level"] == "MEDIUM"
        ).sum()

        high = (
            result["Risk_Level"] == "HIGH"
        ).sum()

        quality_score = (

            valid / total * 100

            if total > 0

            else 0
        )

        st.subheader(
            "Overall Data Quality"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Records",
            total
        )

        c2.metric(
            "Valid Records",
            valid
        )

        c3.metric(
            "Needs Review",
            review
        )

        c4.metric(
            "High Risk",
            high
        )

        st.metric(
            "Overall Quality Score",
            f"{quality_score:.2f}%"
        )

        st.divider()

        st.subheader(
            "Risk Distribution"
        )

        risk_counts = (
            result["Risk_Level"]
            .value_counts()
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Level",
            "Count"
        ]

        fig = px.pie(
            risk_counts,
            names="Risk Level",
            values="Count",
            title="Survey Record Risk Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader(
            "Rule Violation Analysis"
        )

        rule_counts = {}

        for errors in result[
            "Rule_Errors"
        ]:

            for error in errors:

                rule_counts[error] = (
                    rule_counts.get(
                        error,
                        0
                    ) + 1
                )

        if rule_counts:

            rule_df = pd.DataFrame({

                "Rule Violation":
                    list(
                        rule_counts.keys()
                    ),

                "Count":
                    list(
                        rule_counts.values()
                    )
            })

            fig2 = px.bar(
                rule_df,
                x="Rule Violation",
                y="Count",
                title="Rule Violations"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        else:

            st.success(
                "No rule violations detected."
            )


# ============================================================
# SUPERVISOR REVIEW
# ============================================================

elif page == "Supervisor Review":

    st.header(
        "👨‍💼 Supervisor Review Module"
    )

    result = st.session_state[
        "validation_result"
    ]

    if result is None:

        st.warning(
            "Validate a dataset first."
        )

    else:

        supervisor_name = st.text_input(
            "Supervisor Name",
            value=
            st.session_state[
                "supervisor_name"
            ]
        )

        st.session_state[
            "supervisor_name"
        ] = supervisor_name

        review_records = result[
            result["Risk_Level"].isin(
                [
                    "MEDIUM",
                    "HIGH"
                ]
            )
        ]

        st.subheader(
            "Records Requiring Review"
        )

        if review_records.empty:

            st.success(
                "No records currently require supervisor review."
            )

        else:

            st.dataframe(
                review_records[
                    [
                        "Age",
                        "Gender",
                        "Education",
                        "Employment",
                        "Monthly_Income",
                        "Household_Size",
                        "Final_Risk_Score",
                        "Risk_Level",
                        "Explanation"
                    ]
                ],
                use_container_width=True
            )

            st.info(
                f"{len(review_records)} records require review."
            )

        # ----------------------------------------------------
        # SELECT RECORD
        # ----------------------------------------------------

        st.subheader(
            "🔎 Select Record for Review"
        )

        record_number = st.number_input(
            "Enter Record Number",
            min_value=0,
            max_value=max(
                len(result) - 1,
                0
            ),
            value=0,
            step=1
        )

        selected_record = result.iloc[
            int(record_number)
        ]

        # ----------------------------------------------------
        # SELECTED RECORD - TABLE FORMAT
        # ----------------------------------------------------

        st.subheader(
            "📋 Selected Record"
        )

        selected_record_table = pd.DataFrame({

            "Field": [

                "Age",
                "Gender",
                "Education",
                "Employment",
                "Monthly Income",
                "Household Size",
                "ML Status",
                "ML Risk Score",
                "Final Risk Score",
                "Risk Level",
                "Final Status",
                "Explanation"
            ],

            "Value": [

                str(
                    selected_record["Age"]
                ),

                str(
                    selected_record["Gender"]
                ),

                str(
                    selected_record["Education"]
                ),

                str(
                    selected_record["Employment"]
                ),

                str(
                    selected_record[
                        "Monthly_Income"
                    ]
                ),

                str(
                    selected_record[
                        "Household_Size"
                    ]
                ),

                str(
                    selected_record[
                        "ML_Status"
                    ]
                ),

                f"{float(selected_record['ML_Risk_Score']):.2f}",

                f"{float(selected_record['Final_Risk_Score']):.2f}",

                str(
                    selected_record[
                        "Risk_Level"
                    ]
                ),

                str(
                    selected_record[
                        "Final_Status"
                    ]
                ),

                str(
                    selected_record[
                        "Explanation"
                    ]
                )
            ]
        })

        st.dataframe(
            selected_record_table,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # FEATURE ANALYSIS
        # ----------------------------------------------------

        st.subheader(
            "🧠 Feature-Level Analysis"
        )

        feature_analysis = selected_record[
            "Feature_Analysis"
        ]

        feature_df = pd.DataFrame(
            feature_analysis
        )

        st.dataframe(
            feature_df,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # SUPERVISOR DECISION
        # ----------------------------------------------------

        st.subheader(
            "👨‍💼 Supervisor Decision"
        )

        review_decision = st.selectbox(
            "Supervisor Decision",
            [
                "Pending",
                "Approved",
                "Needs Correction",
                "Rejected"
            ]
        )

        review_comments = st.text_area(
            "Supervisor Comments",
            placeholder=
            "Enter comments or observations..."
        )

        if st.button(
            "💾 Save Supervisor Review",
            type="primary"
        ):

            if supervisor_name.strip() == "":

                st.error(
                    "Please enter supervisor name."
                )

            else:

                add_audit_entry(

                    action=
                    "Supervisor Review",

                    record_number=
                    int(record_number),

                    supervisor=
                    supervisor_name,

                    old_values={

                        "Risk":
                            str(
                                selected_record[
                                    "Risk_Level"
                                ]
                            )
                    },

                    new_values={

                        "Decision":
                            review_decision,

                        "Comments":
                            review_comments
                    }
                )

                st.success(
                    "Supervisor review saved successfully."
                )


# ============================================================
# CORRECT SURVEY INFORMATION
# ============================================================

elif page == "Correct Survey Information":

    st.header(
        "✏️ Correct Survey Information"
    )

    result = st.session_state[
        "validation_result"
    ]

    if result is None:

        st.warning(
            "Validate a dataset first."
        )

    else:

        supervisor_name = st.text_input(
            "Supervisor Name",
            key="correction_supervisor"
        )

        record_number = st.number_input(
            "Record Number",
            min_value=0,
            max_value=max(
                len(result) - 1,
                0
            ),
            value=0,
            step=1
        )

        selected_record = result.iloc[
            int(record_number)
        ]

        st.subheader(
            "Current Survey Information"
        )

        current_table = pd.DataFrame({

            "Field": [

                "Age",
                "Gender",
                "Education",
                "Employment",
                "Monthly Income",
                "Household Size"
            ],

            "Current Value": [

                str(
                    selected_record[
                        "Age"
                    ]
                ),

                str(
                    selected_record[
                        "Gender"
                    ]
                ),

                str(
                    selected_record[
                        "Education"
                    ]
                ),

                str(
                    selected_record[
                        "Employment"
                    ]
                ),

                str(
                    selected_record[
                        "Monthly_Income"
                    ]
                ),

                str(
                    selected_record[
                        "Household_Size"
                    ]
                )
            ]
        })

        st.dataframe(
            current_table,
            use_container_width=True,
            hide_index=True
        )

        st.subheader(
            "Enter Correct Information"
        )

        # ----------------------------------------------------
        # AGE
        # ----------------------------------------------------

        current_age = float(
            selected_record["Age"]
        )

        safe_age = min(
            max(
                current_age,
                18
            ),
            120
        )

        corrected_age = st.number_input(
            "Age",
            min_value=18,
            max_value=120,
            value=int(safe_age),
            step=1
        )

        # ----------------------------------------------------
        # OTHER FIELDS
        # ----------------------------------------------------

        corrected_gender = st.text_input(
            "Gender",
            value=str(
                selected_record[
                    "Gender"
                ]
            )
        )

        corrected_education = st.text_input(
            "Education",
            value=str(
                selected_record[
                    "Education"
                ]
            )
        )

        corrected_employment = st.text_input(
            "Employment",
            value=str(
                selected_record[
                    "Employment"
                ]
            )
        )

        current_income = float(
            selected_record[
                "Monthly_Income"
            ]
        )

        corrected_income = st.number_input(
            "Monthly Income",
            min_value=0.0,
            value=max(
                current_income,
                0.0
            ),
            step=100.0
        )

        current_household = int(
            selected_record[
                "Household_Size"
            ]
        )

        corrected_household = st.number_input(
            "Household Size",
            min_value=1,
            max_value=20,
            value=min(
                max(
                    current_household,
                    1
                ),
                20
            ),
            step=1
        )

        st.divider()

        if st.button(
            "💾 Save Correction",
            type="primary"
        ):

            if supervisor_name.strip() == "":

                st.error(
                    "Please enter the supervisor's name."
                )

            else:

                old_values = {

                    "Age":
                        str(
                            selected_record["Age"]
                        ),

                    "Gender":
                        str(
                            selected_record[
                                "Gender"
                            ]
                        ),

                    "Education":
                        str(
                            selected_record[
                                "Education"
                            ]
                        ),

                    "Employment":
                        str(
                            selected_record[
                                "Employment"
                            ]
                        ),

                    "Monthly Income":
                        str(
                            selected_record[
                                "Monthly_Income"
                            ]
                        ),

                    "Household Size":
                        str(
                            selected_record[
                                "Household_Size"
                            ]
                        )
                }

                new_values = {

                    "Age":
                        int(
                            corrected_age
                        ),

                    "Gender":
                        corrected_gender,

                    "Education":
                        corrected_education,

                    "Employment":
                        corrected_employment,

                    "Monthly Income":
                        corrected_income,

                    "Household Size":
                        int(
                            corrected_household
                        )
                }

                row_index = result.index[
                    int(record_number)
                ]

                result.loc[
                    row_index,
                    "Age"
                ] = corrected_age

                result.loc[
                    row_index,
                    "Gender"
                ] = corrected_gender

                result.loc[
                    row_index,
                    "Education"
                ] = corrected_education

                result.loc[
                    row_index,
                    "Employment"
                ] = corrected_employment

                result.loc[
                    row_index,
                    "Monthly_Income"
                ] = corrected_income

                result.loc[
                    row_index,
                    "Household_Size"
                ] = corrected_household

                st.session_state[
                    "validation_result"
                ] = result

                add_audit_entry(

                    action=
                    "Survey Information Corrected",

                    record_number=
                    int(record_number),

                    supervisor=
                    supervisor_name,

                    old_values=
                    old_values,

                    new_values=
                    new_values
                )

                st.session_state[
                    "correction_history"
                ].append({

                    "Record":
                        int(record_number),

                    "Supervisor":
                        supervisor_name,

                    "Timestamp":
                        datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                })

                st.success(
                    "Survey information corrected successfully."
                )

                st.info(
                    "The correction has been added to the audit trail."
                )


# ============================================================
# AUDIT TRAIL
# ============================================================

elif page == "Audit Trail":

    st.header(
        "📜 Audit Trail"
    )

    st.write(
        "This module records supervisor reviews, "
        "corrections and other validation activities."
    )

    audit_data = st.session_state[
        "audit_trail"
    ]

    if len(audit_data) == 0:

        st.info(
            "No audit activities recorded yet."
        )

    else:

        audit_df = pd.DataFrame(
            audit_data
        )

        st.subheader(
            "Activity History"
        )

        st.dataframe(
            audit_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader(
            "Audit Summary"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Actions",
            len(audit_df)
        )

        c2.metric(
            "Supervisors",
            audit_df[
                "Supervisor"
            ].nunique()
        )

        c3.metric(
            "Records Modified",
            audit_df[
                "Record"
            ].nunique()
        )

        audit_csv = audit_df.to_csv(
            index=False
        )

        st.download_button(
            "⬇️ Download Audit Trail",
            data=audit_csv,
            file_name=
            "survey_audit_trail.csv",
            mime="text/csv"
        )