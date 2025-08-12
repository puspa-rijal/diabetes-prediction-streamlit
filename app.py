import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import joblib

# Load model & scaler
model = joblib.load('log_reg_model.pkl')
scaler = joblib.load('scaler.pkl')

# App config
st.set_page_config(page_title="Diabetes Prediction App", layout="wide")

# Sidebar navigation
pages = ["Home", "Data Analysis", "Predict Diabetes", "About"]
choice = st.sidebar.radio("Navigate", pages)

# Load dataset
dataset = pd.read_csv('diabetes.csv')

# ---------------- Home ----------------
if choice == "Home":
    st.title("Diabetes Prediction App")
    st.markdown("This app uses **Logistic Regression** to predict diabetes based on medical measurements.")
    st.write("### Dataset Overview")
    st.write(dataset.head())
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(dataset))
    col2.metric("Diabetes Cases", dataset['Outcome'].sum())
    col3.metric("No Diabetes Cases", len(dataset) - dataset['Outcome'].sum())

# ---------------- Data Analysis ----------------
elif choice == "Data Analysis":
    st.title("Data Analysis")
    fig = px.imshow(dataset.corr(), text_auto=True, color_continuous_scale="RdBu_r")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Outcome Distribution")
    outcome_counts = dataset['Outcome'].value_counts().reset_index()
    outcome_counts.columns = ['Outcome', 'Count']  # rename columns

    fig2 = px.bar(
    outcome_counts,
    x='Outcome',
    y='Count',
    color='Outcome',
    labels={'Outcome': 'Diabetes Outcome', 'Count': 'Number of Cases'},
    color_discrete_map={0: "blue", 1: "red"}
    )
    st.plotly_chart(fig2, use_container_width=True)


# ---------------- Predict Diabetes ----------------
elif choice == "Predict Diabetes":
    st.title("Predict Diabetes")
    st.markdown("Enter patient data below to predict diabetes risk:")

    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose", 0, 200, 120)
    bp = st.number_input("Blood Pressure", 0, 150, 70)
    skin = st.number_input("Skin Thickness", 0, 100, 20)
    insulin = st.number_input("Insulin", 0, 900, 79)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.number_input("Age", 0, 120, 30)

    if st.button("Predict"):
        input_data = pd.DataFrame([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]],
                                  columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                                           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][prediction] * 100

        if prediction == 1:
            st.error(f"The patient is likely to have diabetes. (Confidence: {probability:.2f}%)")
        else:
            st.success(f"The patient is unlikely to have diabetes. (Confidence: {probability:.2f}%)")

# ---------------- About ----------------
elif choice == "About":
    st.title("About this project")
    st.markdown("""
    **Author:** Puspa Rijal  
    **Model:** Logistic Regression  
    **Dataset:** Pima Indians Diabetes Dataset  
    **Description:**  
    This app predicts whether a patient is likely to have diabetes based on 8 health measurements.  
    It was built with **Python, Scikit-learn, and Streamlit**.
    """)

