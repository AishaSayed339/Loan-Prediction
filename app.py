
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score


# Custom Design
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F0F5FA;
    color: #172B4D;
}

/* Main text */
.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stMarkdown {
    color: #172B4D;
}

/* Headings */
h1, h2, h3, h4 {
    color: #174477 !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #172B4D !important;
}

/* Input fields */
.stSelectbox div,
.stNumberInput input {
    color: #172B4D !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #142544;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Buttons */
.stButton button {
    background-color: #245A91;
    color: white !important;
    border-radius: 10px;
    border: none;
    height: 45px;
    font-weight: bold;
}

/* Metrics */
[data-testid="stMetricValue"] {
    color: #174477 !important;
}

[data-testid="stMetricLabel"] {
    color: #52647D !important;
}

</style>
""", unsafe_allow_html=True)


# Title
st.title("🏦 Loan Prediction System")
st.write("Predict loan approval using Machine Learning")

st.divider()

# Load dataset
df = pd.read_csv("loan.csv")

# Remove Loan ID
df = df.drop("Loan_ID", axis=1)

# Encode categorical columns
le = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col].astype(str))

# Separate input and output
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# Handle missing values
imputer = SimpleImputer(strategy="most_frequent")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Model accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# Dashboard
st.subheader("📊 Model Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Total Records", len(df))
c2.metric("Total Features", X.shape[1])
c3.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.divider()

# Applicant information
st.subheader("👤 Enter Applicant Details")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox("Gender", ["Male", "Female"])

    married = st.selectbox("Married", ["Yes", "No"])

    dependents = st.selectbox(
        "Dependents", ["0", "1", "2", "3+"]
    )

    education = st.selectbox(
        "Education", ["Graduate", "Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed", ["No", "Yes"]
    )

    property_area = st.selectbox(
        "Property Area", ["Urban", "Rural", "Semiurban"]
    )

with col2:

    applicant_income = st.number_input(
        "Applicant Income", min_value=0, value=5000
    )

    coapplicant_income = st.number_input(
        "Co-applicant Income", min_value=0, value=0
    )

    loan_amount = st.number_input(
        "Loan Amount", min_value=1, value=150
    )

    loan_term = st.selectbox(
        "Loan Term (Months)", [360, 240, 180, 120, 60]
    )

    credit_history = st.selectbox(
        "Credit History", [1, 0],
        format_func=lambda x: "Good" if x == 1 else "Not Good"
    )

# Prediction button
if st.button("🔍 Predict Loan Status", use_container_width=True):

    # Create applicant data
    applicant = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    # Encode applicant categorical values
    for col in applicant.select_dtypes(include="object").columns:
        applicant[col] = le.fit_transform(
            pd.concat([df[col].astype(str), applicant[col].astype(str)]).drop_duplicates()
        )[-1] if False else applicant[col]

    # Use training data category mapping
    for col in applicant.select_dtypes(include="object").columns:
        categories = sorted(df[col].astype(str).unique())
        applicant[col] = applicant[col].astype(str).map(
            dict(zip(categories, range(len(categories))))
        )

    # Match training columns
    applicant = applicant[X.columns]

    # Fill missing values
    applicant = pd.DataFrame(
        imputer.transform(applicant),
        columns=X.columns
    )

    # Predict
    result = model.predict(applicant)[0]
    probability = model.predict_proba(applicant)[0][1]

    st.divider()

    st.subheader("📋 Prediction Result")

    if result == 1:
        st.success("✅ Congratulations! Loan is likely to be APPROVED.")
    else:
        st.error("❌ Loan is less likely to be APPROVED.")

    st.metric("Approval Probability", f"{probability * 100:.2f}%")

    st.progress(float(probability))

    st.caption(
        "Educational prediction only. This is not an actual bank decision."
    )

st.divider()

st.caption("Loan Prediction System | Python + Streamlit + Machine Learning")



