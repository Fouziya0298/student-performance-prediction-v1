# Student Performance Prediction Dashboard — V1

An interactive Student Performance Prediction Dashboard built using Python, Machine Learning, and Streamlit.

## Project Overview

This project explores student-related academic and behavioural information to analyse patterns associated with academic performance.

The application provides an interactive dashboard for exploring the dataset, visualising information, reviewing model performance, and generating predictions using a trained regression model.

## Features

- **Project Overview:** Summary of the project and dataset.
- **Dataset Explorer:** Explore and filter student records.
- **Data Visualization:** Interactive visual analysis.
- **Model Performance:** Compare machine learning models.
- **Feature Importance:** Examine the features contributing to model predictions.
- **Student Prediction:** Generate predictions using the trained model.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib

## Dataset

The processed dataset contains 16,607 records and 29 features, with `Performance_Score` as the target variable.

The dataset and trained model are not included in this public repository while their original sources and redistribution permissions are being verified.

## Project Setup

### 1. Clone the repository

```bash
git clone https://github.com/Fouziya0298/student-performance-prediction-v1.git
```

### 2. Navigate to the project folder

```bash
cd student-performance-prediction-v1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the required project files

Place the following files in the project directory once they are available for permitted use:

- `student_performance_processed.csv`
- `student_performance_final_model.pkl`

### 5. Run the application

```bash
python -m streamlit run app.py
```

## Current Limitations

- Dataset provenance and redistribution permissions are still being verified.
- Model performance has room for improvement.
- The current prediction workflow uses the existing processed student data.
- Further validation of feature selection and possible target leakage is required.

## Future Improvements — V2

- Improve dataset sourcing and documentation.
- Rebuild the preprocessing pipeline.
- Investigate potential data leakage.
- Improve model evaluation and generalisation.
- Develop a prediction form for genuinely new student inputs.
- Improve deployment and documentation.

## Project Status

**Version:** 1.0  
**Status:** Initial working prototype  
**Application:** Streamlit Dashboard

---

Developed as part of my Data Science and Machine Learning learning journey.