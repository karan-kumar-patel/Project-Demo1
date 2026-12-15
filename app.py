import streamlit as st
import pandas as pd
import pickle

#load l model
with open("student_marks_prediction.pkl",'rb') as file:
    model=pickle.load(file)

st.set_page_config(
    page_title="Student Marks Predictor",
    page_icon="👨‍🎓",
    layout="wide"
)


#website title
st.title("👨‍🎓Student Marks Predictor")
st.write("Predict student final marks using Machine Learning")

#Student inpute

st.subheader("Enter Student Deails:")
study_hours=st.number_input(
    "Study_Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)
attendence=st.number_input(
    "Attendance(%)",
    min_value=0,
    max_value=100,
    value=75
    
)
previous_marks=st.number_input(
    "Previous_Marks",
    min_value=0,
    max_value=100,
    value=60
)
sleep_hour=st.number_input(
    "sleep_hour",
    min_value=0.0,
    max_value=24.0,
    value=7.0
)

assinment=st.number_input(
    "Assignments_Completed",
    min_value=0,
    max_value=10,
    value=5
)

#prediction button
if st.button("Predic Marks"):
    input_data=pd.DataFrame([{
        'Study_Hours':study_hours,
        'Attendance':attendence,
        'Previous_Marks':previous_marks,
        'Sleep_Hours':sleep_hour,
        'Assignments_Completed':assinment
    }])

    predition=model.predict(input_data)
    st.success(
        f"Predicted Final Marks:{predition[0]:.2f}"
    )

