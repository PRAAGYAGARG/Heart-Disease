"""Streamlit heart disease risk prediction application."""
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
    }
    .main-title {
        text-align: center;
        color: #ffffff;
        font-size: 42px;
        font-weight: 700;
        margin: 32px 0 12px 0;
        line-height: 1.25;
    }
    .intro {
        text-align: left;
        color: #d6d7dc;
        margin: 0 0 32px 0;
    }
    [data-testid="stSidebar"] {
        background-color: #262730;
    }
    [data-testid="stDataFrame"] {
        background-color: #262730;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def train_models():
    df = pd.read_csv("heart_disease_uci.csv")
    df["target"] = df["num"].apply(lambda value: 0 if value == 0 else 1)
    numerical_cols = ["trestbps", "chol", "thalch", "oldpeak", "ca"]
    for column in numerical_cols:
        df[column] = df[column].fillna(df[column].median())
    for column in ["fbs", "restecg", "exang", "slope", "thal"]:
        df[column] = df[column].fillna(df[column].mode()[0])
    df["fbs"] = df["fbs"].astype(int)
    df["exang"] = df["exang"].astype(int)
    df["chol"] = df["chol"].replace(0, df["chol"].median())
    df["trestbps"] = df["trestbps"].replace(0, df["trestbps"].median())
    df = df[df["oldpeak"] <= 3.75]
    df = pd.get_dummies(df, columns=["sex", "cp", "restecg", "slope", "thal"], drop_first=True)

    features = [column for column in df.columns if column not in ["id", "dataset", "num", "target"]]
    x, y = df[features].copy(), df["target"]
    scaler = StandardScaler()
    x[numerical_cols] = scaler.fit_transform(x[numerical_cols])
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    for candidate in models.values():
        candidate.fit(x_train, y_train)

    return models["Random Forest"], scaler, x, numerical_cols


model, scaler, x, numerical_cols = train_models()

st.markdown(
    '<div class="main-title">❤️ HEART DISEASE PREDICTION -<br>ML Classification Project</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="intro">Enter your details below to get a prediction of your heart disease risk.</p>',
    unsafe_allow_html=True,
)
st.sidebar.header("User Input Features")


def user_input_features():
    values = {
        "age": st.sidebar.slider("Age", 29, 77, 54),
        "trestbps": st.sidebar.slider("Resting Blood Pressure", 94, 200, 132),
        "chol": st.sidebar.slider("Serum Cholestoral in mg/dl", 126, 564, 240),
        "thalch": st.sidebar.slider("Maximum Heart Rate Achieved", 71, 202, 149),
        "oldpeak": st.sidebar.slider("ST depression induced by exercise", 0.0, 6.2, 1.0),
        "ca": st.sidebar.selectbox("Number of major vessels colored by fluoroscopy", (0, 1, 2, 3), 0),
        "sex": st.sidebar.selectbox("Sex", ("Male", "Female")),
        "cp": st.sidebar.selectbox("Chest Pain Type", ("typical angina", "atypical angina", "non-anginal", "asymptomatic")),
        "fbs": st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", (0, 1), 0),
        "restecg": st.sidebar.selectbox("Resting Electrocardiographic Results", ("normal", "st-t abnormality", "lv hypertrophy")),
        "exang": st.sidebar.selectbox("Exercise Induced Angina", (0, 1), 0),
        "slope": st.sidebar.selectbox("Slope of the peak exercise ST segment", ("upsloping", "flat", "downsloping")),
        "thal": st.sidebar.selectbox("Thal", ("normal", "fixed defect", "reversable defect")),
    }
    input_frame = pd.get_dummies(pd.DataFrame(values, index=[0]))
    for column in x.columns:
        if column not in input_frame.columns:
            input_frame[column] = 0
    return input_frame[x.columns]


input_df = user_input_features()
input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
st.subheader("Your Input:")
st.write(input_df)
prediction = model.predict(input_df)
prediction_proba = model.predict_proba(input_df)
st.subheader("Prediction:")
if prediction[0] == 1:
    st.error("There is a high probability of heart disease.")
else:
    st.success("There is a low probability of heart disease.")
st.subheader("Prediction Probability:")
st.write(f"Probability of No Heart Disease: **{prediction_proba[0][0]:.2f}**")
st.write(f"Probability of Heart Disease: **{prediction_proba[0][1]:.2f}**")
