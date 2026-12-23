
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Advanced Sales Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Advanced Sales Prediction System")
st.markdown(
    "### Machine Learning Based Sales Forecasting "
    "and Business Analytics"
)

st.divider()

# --------------------------------------------------
# 2. CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
.metric-card {
    background-color: rgba(128,128,128,0.08);
    padding: 18px;
    border-radius: 12px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. SAMPLE DATA GENERATION
# --------------------------------------------------

@st.cache_data
def generate_data():

    np.random.seed(42)

    n = 200

    data = pd.DataFrame({
        "Date": pd.date_range(
            "2025-01-01",
            periods=n,
            freq="D"
        ),
        "Advertising": np.random.randint(
            1000, 20000, n
        ),
        "Price": np.random.randint(
            100, 1000, n
        ),
        "Discount": np.random.randint(
            0, 40, n
        ),
        "Units_Sold": np.random.randint(
            50, 500, n
        )
    })

    data["Sales"] = (
        data["Units_Sold"] * data["Price"] *
        (1 - data["Discount"] / 100)
        + data["Advertising"] * 2
        + np.random.normal(0, 5000, n)
    ).round(2)

    return data


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Dashboard Settings")

dataset_option = st.sidebar.radio(
    "Select Dataset",
    ["Sample Dataset", "Upload CSV"]
)

# --------------------------------------------------
# 5. LOAD DATA
# --------------------------------------------------

if dataset_option == "Sample Dataset":

    df = generate_data()

    st.sidebar.success("Sample dataset loaded")

else:

    uploaded_file = st.sidebar.file_uploader(
        "Upload Sales CSV",
        type=["csv"]
    )

    if uploaded_file is None:
        st.info("Upload a CSV file to continue.")
        st.stop()

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        st.stop()


if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

# --------------------------------------------------
# 6. DATASET OVERVIEW
# --------------------------------------------------

st.header("1. Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Records", f"{len(df):,}")
c2.metric("Total Columns", len(df.columns))
c3.metric(
    "Missing Values",
    int(df.isnull().sum().sum())
)
c4.metric(
    "Duplicate Records",
    int(df.duplicated().sum())
)

with st.expander("View Complete Dataset"):

    st.dataframe(
        df,
        use_container_width=True
    )

with st.expander("Dataset Information"):

    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(
        info_df,
        use_container_width=True
    )

# --------------------------------------------------
# 7. DATA PREPROCESSING
# --------------------------------------------------

st.header("2. Data Preprocessing")

st.write(
    "Select the target column and input features "
    "for machine learning."
)

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

if len(numeric_columns) < 2:
    st.error(
        "Your dataset needs at least two numerical columns."
    )
    st.stop()

default_target = (
    "Sales" if "Sales" in numeric_columns
    else numeric_columns[-1]
)

target = st.selectbox(
    "Select Target Column",
    numeric_columns,
    index=numeric_columns.index(default_target)
)

available_features = [
    col for col in numeric_columns
    if col != target
]

default_features = [
    col for col in [
        "Advertising",
        "Price",
        "Discount",
        "Units_Sold"
    ]
    if col in available_features
]

features = st.multiselect(
    "Select Input Features",
    available_features,
    default=default_features
)

if not features:
    st.warning("Please select at least one feature.")
    st.stop()

# Prepare model data

model_data = df[features + [target]].copy()

model_data = model_data.replace(
    [np.inf, -np.inf],
    np.nan
)

# Remove rows where target is missing

model_data = model_data.dropna(
    subset=[target]
)

if len(model_data) < 5:
    st.error("Not enough valid records for training.")
    st.stop()

X = model_data[features]
y = model_data[target]

st.success(
    f"Preprocessing completed. "
    f"{len(model_data)} valid records available."
)

# --------------------------------------------------
# 8. SALES SUMMARY
# --------------------------------------------------

st.header("3. Sales Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Sales",
    f"{y.sum():,.2f}"
)

col2.metric(
    "Average Sales",
    f"{y.mean():,.2f}"
)

col3.metric(
    "Maximum Sales",
    f"{y.max():,.2f}"
)

col4.metric(
    "Minimum Sales",
    f"{y.min():,.2f}"
)

# --------------------------------------------------
# 9. DATE BASED SALES ANALYSIS
# --------------------------------------------------

st.header("4. Sales Trend Analysis")

date_columns = [
    col for col in df.columns
    if "date" in col.lower()
]

if date_columns:

    date_col = date_columns[0]

    date_data = pd.DataFrame({
        "Date": pd.to_datetime(
            df[date_col],
            errors="coerce"
        ),
        "Sales": pd.to_numeric(
            df[target] if target in df.columns
            else df[date_col],
            errors="coerce"
        )
    })

    if target in df.columns:

        date_data = date_data.dropna()

        date_data = date_data.sort_values("Date")

        fig = px.line(
            date_data,
            x="Date",
            y="Sales",
            title="Sales Over Time",
            markers=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.info("Date analysis is unavailable.")

else:
    st.info(
        "No date column found. "
        "Upload a dataset with a Date column "
        "for time-based sales analysis."
    )

# --------------------------------------------------
# 10. SALES DISTRIBUTION
# --------------------------------------------------

st.header("5. Sales Distribution")

fig = px.histogram(
    model_data,
    x=target,
    nbins=30,
    title="Distribution of Sales",
    marginal="box"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# --------------------------------------------------
# 11. FEATURE CORRELATION
# --------------------------------------------------

st.header("6. Feature Correlation Analysis")

correlation = model_data.corr()

fig = px.imshow(
    correlation,
    text_auto=".2f",
    aspect="auto",
    color_continuous_scale="RdBu_r",
    title="Correlation Heatmap"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# --------------------------------------------------
# 12. FEATURE RELATIONSHIP
# --------------------------------------------------

st.header("7. Feature Analysis")

selected_feature = st.selectbox(
    "Choose a feature to analyze",
    features
)

fig = px.scatter(
    model_data,
    x=selected_feature,
    y=target,
    title=f"{selected_feature} vs {target}",
    trendline=None
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# --------------------------------------------------
# 13. TRAIN TEST SPLIT
# --------------------------------------------------

st.header("8. Machine Learning Model Training")

test_percentage = st.sidebar.slider(
    "Testing Data Percentage",
    min_value=10,
    max_value=40,
    value=20
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_percentage / 100,
    random_state=42
)

st.write(
    f"Training Records: {len(X_train)}"
)

st.write(
    f"Testing Records: {len(X_test)}"
)

# --------------------------------------------------
# 14. MACHINE LEARNING ALGORITHMS
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=6,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
}

# --------------------------------------------------
# 15. MODEL COMPARISON
# --------------------------------------------------

st.header("9. Model Comparison")

if st.button(
    "Compare All ML Models",
    use_container_width=True
):

    comparison_results = []

    for name, algorithm in models.items():

        pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median"
            )),
            ("model", algorithm)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        comparison_results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2 Score": r2
        })

    results_df = pd.DataFrame(
        comparison_results
    )

    results_df = results_df.sort_values(
        "R2 Score",
        ascending=False
    )

    st.session_state["model_results"] = results_df

if "model_results" in st.session_state:

    results_df = st.session_state["model_results"]

    st.dataframe(
        results_df,
        use_container_width=True
    )

    fig = px.bar(
        results_df,
        x="Model",
        y="R2 Score",
        color="Model",
        title="Model Performance Comparison"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Best performing model: "
        + str(results_df.iloc[0]["Model"])
    )

# --------------------------------------------------
# 16. SELECT MODEL
# --------------------------------------------------

st.header("10. Select Prediction Model")

selected_model_name = st.selectbox(
    "Choose Machine Learning Algorithm",
    list(models.keys())
)

selected_algorithm = models[
    selected_model_name
]

# --------------------------------------------------
# 17. TRAIN SELECTED MODEL
# --------------------------------------------------

final_model = Pipeline([
    ("imputer", SimpleImputer(
        strategy="median"
    )),
    ("model", selected_algorithm)
])

final_model.fit(
    X_train,
    y_train
)

predictions = final_model.predict(X_test)

st.success(
    f"{selected_model_name} trained successfully!"
)

# --------------------------------------------------
# 18. MODEL PERFORMANCE
# --------------------------------------------------

st.header("11. Model Performance Evaluation")

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

nonzero_mask = np.asarray(y_test) != 0

if nonzero_mask.any():

    mape = np.mean(
        np.abs(
            (
                np.asarray(y_test)[nonzero_mask]
                - predictions[nonzero_mask]
            )
            / np.asarray(y_test)[nonzero_mask]
        )
    ) * 100

else:
    mape = np.nan

c1, c2, c3, c4 = st.columns(4)

c1.metric("MAE", f"{mae:,.2f}")
c2.metric("RMSE", f"{rmse:,.2f}")
c3.metric("R² Score", f"{r2:.3f}")
c4.metric(
    "MAPE",
    f"{mape:.2f}%" if np.isfinite(mape) else "N/A"
)

# --------------------------------------------------
# 19. ACTUAL VS PREDICTED
# --------------------------------------------------

st.header("12. Actual vs Predicted Sales")

prediction_df = pd.DataFrame({
    "Actual Sales": np.asarray(y_test),
    "Predicted Sales": predictions
})

fig = px.scatter(
    prediction_df,
    x="Actual Sales",
    y="Predicted Sales",
    title="Actual vs Predicted Sales"
)

fig.add_trace(
    go.Scatter(
        x=[
            prediction_df["Actual Sales"].min(),
            prediction_df["Actual Sales"].max()
        ],
        y=[
            prediction_df["Actual Sales"].min(),
            prediction_df["Actual Sales"].max()
        ],
        mode="lines",
        name="Perfect Prediction"
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# --------------------------------------------------
# 20. RESIDUAL ANALYSIS
# --------------------------------------------------

st.header("13. Prediction Error Analysis")

prediction_df["Residual"] = (
    prediction_df["Actual Sales"]
    - prediction_df["Predicted Sales"]
)

fig = px.histogram(
    prediction_df,
    x="Residual",
    nbins=30,
    title="Distribution of Prediction Errors"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# --------------------------------------------------
# 21. FEATURE IMPORTANCE
# --------------------------------------------------

st.header("14. Feature Importance")

trained_algorithm = final_model.named_steps["model"]

if hasattr(trained_algorithm, "feature_importances_"):

    importance = trained_algorithm.feature_importances_

elif hasattr(trained_algorithm, "coef_"):

    importance = np.abs(
        trained_algorithm.coef_
    )

else:
    importance = None

if importance is not None:

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    fig = px.bar(
        importance_df,
        x="Feature",
        y="Importance",
        color="Importance",
        title="Feature Importance Analysis"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        importance_df,
        use_container_width=True
    )

else:
    st.info(
        "Feature importance is not available "
        "for this model."
    )

# --------------------------------------------------
# 22. MANUAL SALES PREDICTION
# --------------------------------------------------

st.header("15. Predict Future Sales")

st.write(
    "Enter values for the input features "
    "to estimate sales."
)

with st.form("sales_prediction_form"):

    input_values = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):

        with [col1, col2][i % 2]:

            input_values[feature] = st.number_input(
                f"Enter {feature}",
                value=float(
                    model_data[feature].median()
                )
            )

    predict_button = st.form_submit_button(
        "Predict Sales",
        use_container_width=True
    )

    if predict_button:

        input_df = pd.DataFrame(
            [input_values],
            columns=features
        )

        result = final_model.predict(
            input_df
        )[0]

        st.success(
            f"Predicted {target}: {result:,.2f}"
        )

        st.balloons()

# --------------------------------------------------
# 23. DOWNLOAD PREDICTION RESULTS
# --------------------------------------------------

st.header("16. Download Prediction Report")

prediction_df["Absolute Error"] = np.abs(
    prediction_df["Residual"]
)

csv = prediction_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Prediction Results",
    data=csv,
    file_name="sales_prediction_report.csv",
    mime="text/csv",
    use_container_width=True
)

# DOWNLOAD CLEANED DATA
cleaned_csv = model_data.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="📥 Download Cleaned Dataset",
    data=cleaned_csv,
    file_name="cleaned_sales_dataset.csv",
    mime="text/csv"
)

# --------------------------------------------------
# 24. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <h4>Sales Prediction and Business Analytics</h4>
        <p>Developed using Python, Streamlit and Machine Learning</p>
        <p>Linear Regression | Decision Tree | Random Forest |
        Gradient Boosting</p>
    </div>
    """,
    unsafe_allow_html=True
)
