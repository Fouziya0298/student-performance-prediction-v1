import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import sys
import sklearn
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# =========================================================
# FILE PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "student_performance_processed.csv"
MODEL_PATH = BASE_DIR / "student_performance_final_model.pkl"

TARGET = "Performance_Score"

# Original target scaling parameters from preprocessing.
# The trained model continues to use standardized target values internally.
TARGET_MEAN = 70.93969440597338
TARGET_STD = 9.749449178037285

def inverse_target_scale(values):
    """Convert standardized Performance_Score values to the original scale."""
    return np.asarray(values, dtype=float) * TARGET_STD + TARGET_MEAN


# =========================================================
# ENVIRONMENT DIAGNOSTICS
# =========================================================

st.sidebar.title("🎓 Student Analytics")

with st.sidebar.expander("Environment Diagnostics", expanded=False):
    st.write("Python:", sys.executable)
    st.write("Scikit-learn:", sklearn.__version__)
    st.write("Joblib:", joblib.__version__)
    st.write("Model path:", str(MODEL_PATH))
    st.write("Model exists:", MODEL_PATH.exists())
    st.write("Dataset exists:", DATA_PATH.exists())


# =========================================================
# LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def load_model():
    return joblib.load(MODEL_PATH)


try:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    df = load_data()
    model = load_model()

    # Separate display copy: never alter the processed values used by the model.
    display_df = df.copy()
    display_df[TARGET] = inverse_target_scale(df[TARGET])

except FileNotFoundError as e:
    st.error(f"Required file not found: {e}")
    st.info(
        "Make sure both the CSV dataset and model file "
        "are inside the Student_Performance_Dashboard folder."
    )
    st.stop()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.exception(e)

    st.warning(
        "Check the Environment Diagnostics section in the sidebar. "
        "The model-loading error needs to be resolved before "
        "the dashboard can continue."
    )
    st.stop()


# =========================================================
# DATA VALIDATION
# =========================================================

if TARGET not in df.columns:
    st.error(
        f"Target column '{TARGET}' was not found in the dataset."
    )
    st.stop()


# =========================================================
# MODEL FEATURES
# =========================================================

try:
    model_features = list(model.feature_names_in_)

except Exception:
    model_features = [
        col for col in df.columns if col != TARGET
    ]


missing_features = [
    col for col in model_features if col not in df.columns
]

if missing_features:
    st.error(
        "The dataset is missing features required by the model: "
        + ", ".join(missing_features)
    )
    st.stop()


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Dataset Explorer",
        "Data Visualization",
        "Model Performance",
        "Feature Importance",
        "Student Prediction"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Student Performance Prediction using Data Science"
)


# =========================================================
# PROJECT OVERVIEW
# =========================================================

if page == "Project Overview":

    st.title("🎓 Student Performance Prediction Dashboard")

    st.markdown(
        """
        ### Project Overview

        This project uses Data Science and Machine Learning
        techniques to analyze student-related information
        and predict academic performance.

        The dashboard provides an interactive environment
        for exploring student data, understanding important
        factors affecting performance, and examining
        machine learning model predictions.
        """
    )

    st.markdown("---")

    st.subheader("Dataset Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Student Records", f"{len(df):,}")

    with col2:
        st.metric("Total Features", len(df.columns) - 1)

    with col3:
        st.metric(
            "Average Performance Score",
            f"{display_df[TARGET].mean():.2f}"
        )

    with col4:
        st.metric(
            "Missing Values",
            f"{df.isnull().sum().sum():,}"
        )

    st.markdown("---")

    st.subheader("Project Objectives")

    objectives = [
        "Analyze student academic and related information.",
        "Identify factors associated with student performance.",
        "Apply machine learning regression algorithms.",
        "Compare model performance using evaluation metrics.",
        "Generate predictions using the trained model.",
        "Present insights through interactive visualizations."
    ]

    for objective in objectives:
        st.markdown(f"✔️ {objective}")

    st.markdown("---")

    st.subheader("Machine Learning Models")

    model_info = pd.DataFrame({
        "Model": [
            "Gradient Boosting Regressor",
            "Random Forest Regressor",
            "Linear Regression",
            "K-Nearest Neighbors",
            "Decision Tree Regressor"
        ],
        "Task": [
            "Regression",
            "Regression",
            "Regression",
            "Regression",
            "Regression"
        ]
    })

    st.dataframe(model_info, use_container_width=True)

    st.info(
        "The project focuses on predicting student performance "
        "scores using regression techniques."
    )


# =========================================================
# DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":

    st.title("📊 Dataset Explorer")

    st.write(
        "Explore the processed student dataset and inspect "
        "individual records."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", f"{df.shape[0]:,}")

    with col2:
        st.metric("Columns", df.shape[1])

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(
        display_df.head(100),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Filter Dataset")

    filtered_df = display_df.copy()

    categorical_columns = filtered_df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if categorical_columns:

        selected_column = st.selectbox(
            "Select a categorical column",
            categorical_columns
        )

        available_values = (
            filtered_df[selected_column].dropna().unique()
        )

        selected_values = st.multiselect(
            "Choose values",
            available_values,
            default=list(available_values)
        )

        filtered_df = filtered_df[
            filtered_df[selected_column].isin(selected_values)
        ]

    st.write(f"Filtered records: {len(filtered_df):,}")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Statistical Summary")

    st.dataframe(
        display_df.describe().T,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Missing Values")

    missing = df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values
    })

    missing_df = missing_df[
        missing_df["Missing Values"] > 0
    ]

    if len(missing_df) > 0:
        st.dataframe(
            missing_df,
            use_container_width=True
        )
    else:
        st.success(
            "No missing values found in the processed dataset."
        )


# =========================================================
# DATA VISUALIZATION
# =========================================================

elif page == "Data Visualization":

    st.title("📈 Student Performance Analysis")

    st.write(
        "Explore distributions and relationships within "
        "the processed dataset."
    )

    st.markdown("---")

    st.subheader("Performance Score Distribution")
    st.caption("Scores are shown in their original scale after inverse standardization.")

    fig = px.histogram(
        display_df,
        x=TARGET,
        nbins=30,
        title="Distribution of Performance Scores",
        marginal="box"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Feature Analysis")
    st.caption("The Y-axis shows Performance_Score in its original scale.")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    numeric_features = [
        col for col in numeric_columns if col != TARGET
    ]

    if numeric_features:

        selected_feature = st.selectbox(
            "Select a feature to analyze",
            numeric_features
        )

        fig = px.scatter(
            display_df,
            x=selected_feature,
            y=TARGET,
            title=f"{selected_feature} vs Performance Score",
            trendline="ols"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Correlation Heatmap")

    corr = df[numeric_columns].corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Matrix"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Top Features Correlated with Performance")

    correlations = (
        df[numeric_features + [TARGET]]
        .corr()[TARGET]
        .drop(TARGET)
        .sort_values(key=abs, ascending=False)
        .head(10)
        .reset_index()
    )

    correlations.columns = ["Feature", "Correlation"]

    fig = px.bar(
        correlations,
        x="Correlation",
        y="Feature",
        orientation="h",
        title="Top 10 Feature Correlations"
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.title("🤖 Machine Learning Model Performance")

    st.write(
        "Comparison of regression models evaluated during "
        "the project."
    )

    st.markdown("---")

    performance_data = pd.DataFrame({
        "Model": [
            "Gradient Boosting",
            "Random Forest",
            "Linear Regression",
            "KNN",
            "Decision Tree"
        ],

        "MAE": [
            0.521092,
            0.503781,
            0.623917,
            0.581855,
            0.717836
        ],

        "MSE": [
            0.743269,
            0.752980,
            0.858154,
            0.881095,
            1.539577
        ],

        "RMSE": [
            0.862130,
            0.867744,
            0.926366,
            0.938667,
            1.240797
        ],

        "R2 Score": [
            0.267480,
            0.257909,
            0.154256,
            0.131646,
            -0.517313
        ]
    })

    # Convert error metrics to original target units.
    performance_data["MAE"] *= TARGET_STD
    performance_data["MSE"] *= TARGET_STD ** 2
    performance_data["RMSE"] *= TARGET_STD

    st.subheader("Model Comparison")

    st.dataframe(
        performance_data.style.format({
            "MAE": "{:.4f}",
            "MSE": "{:.4f}",
            "RMSE": "{:.4f}",
            "R2 Score": "{:.4f}"
        }),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Tuned Model Results")

    tuned_results = pd.DataFrame({
        "Model": [
            "Tuned Gradient Boosting",
            "Tuned Random Forest"
        ],
        "MAE": [
            0.522419,
            0.5005
        ],
        "RMSE": [
            0.862115,
            0.8634
        ],
        "R2 Score": [
            0.267505,
            0.2654
        ]
    })

    tuned_results["MAE"] *= TARGET_STD
    tuned_results["RMSE"] *= TARGET_STD

    st.dataframe(
        tuned_results.style.format({
            "MAE": "{:.4f}",
            "RMSE": "{:.4f}",
            "R2 Score": "{:.4f}"
        }),
        use_container_width=True
    )

    st.markdown("---")

    metric = st.selectbox(
        "Select evaluation metric",
        ["MAE", "MSE", "RMSE", "R2 Score"]
    )

    fig = px.bar(
        performance_data,
        x="Model",
        y=metric,
        title=f"Model Comparison - {metric}",
        text_auto=".4f"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Lower MAE, MSE and RMSE indicate lower prediction error. "
        "Higher R² indicates that the model explains more "
        "of the variation in the target."
    )

    st.caption(
        "MAE and RMSE are displayed in original score units; MSE is in "
        "squared score units. R² is unchanged by inverse scaling. "
        "These are regression metrics, not classification accuracy."
    )


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

elif page == "Feature Importance":

    st.title("⭐ Feature Importance Analysis")

    st.write(
        "Explore the contribution of different features "
        "to the trained Gradient Boosting model."
    )

    try:

        estimator = model

        if hasattr(model, "named_steps"):
            estimator = model.named_steps.get(
                "model",
                model
            )

        if hasattr(estimator, "feature_importances_"):

            importance_values = estimator.feature_importances_

            if len(importance_values) != len(model_features):
                st.warning(
                    "Feature importance count does not match "
                    "the dataset feature count."
                )
                st.stop()

            importance_df = pd.DataFrame({
                "Feature": model_features,
                "Importance": importance_values
            })

            importance_df = importance_df.sort_values(
                "Importance",
                ascending=False
            )

            st.subheader("Feature Importance Ranking")

            st.dataframe(
                importance_df.style.format({
                    "Importance": "{:.5f}"
                }),
                use_container_width=True
            )

            st.markdown("---")

            top_n = st.slider(
                "Number of features to display",
                min_value=5,
                max_value=len(importance_df),
                value=min(15, len(importance_df))
            )

            fig = px.bar(
                importance_df.head(top_n).sort_values(
                    "Importance"
                ),
                x="Importance",
                y="Feature",
                orientation="h",
                title=f"Top {top_n} Important Features"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:

            st.warning(
                "The loaded model does not expose "
                "feature_importances_."
            )

    except Exception as e:

        st.error(
            f"Unable to calculate feature importance: {e}"
        )


# =========================================================
# STUDENT PREDICTION
# =========================================================

elif page == "Student Prediction":

    st.title("🔮 Student Performance Prediction")

    st.write(
        "Select an existing processed student record to "
        "generate a prediction using the trained model."
    )

    st.info(
        "This demonstration uses an existing processed record. "
        "It avoids applying incorrect encodings or scaling to "
        "new raw student inputs."
    )

    st.markdown("---")

    selected_index = st.selectbox(
        "Select a student record",
        df.index.tolist()
    )

    selected_record = df.loc[[selected_index]]
    selected_record_display = display_df.loc[[selected_index]]

    input_data = selected_record[model_features]

    st.subheader("Selected Student Information")

    st.dataframe(
        selected_record_display,
        use_container_width=True
    )

    if st.button(
        "Predict Student Performance",
        type="primary"
    ):

        try:

            prediction = model.predict(input_data)

            predicted_score_scaled = float(prediction[0])
            predicted_score = float(inverse_target_scale(predicted_score_scaled))

            st.success("Prediction generated successfully!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Performance Score",
                    f"{predicted_score:.4f}"
                )

            with col2:

                actual_score = float(
                    selected_record_display[TARGET].iloc[0]
                )

                st.metric(
                    "Actual Performance Score",
                    f"{actual_score:.4f}"
                )

            st.markdown("---")

            st.subheader("Prediction Comparison")

            comparison = pd.DataFrame({
                "Score Type": [
                    "Actual Score",
                    "Predicted Score"
                ],
                "Score": [
                    actual_score,
                    predicted_score
                ]
            })

            fig = px.bar(
                comparison,
                x="Score Type",
                y="Score",
                color="Score Type",
                text_auto=".4f",
                title="Actual vs Predicted Performance"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Actual and predicted scores are converted to the original "
                "Performance_Score scale for display. The trained model "
                "itself remains unchanged."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        Student Performance Prediction using Data Science
        <br>
        Machine Learning | Data Analytics | Streamlit
    </div>
    """,
    unsafe_allow_html=True
)