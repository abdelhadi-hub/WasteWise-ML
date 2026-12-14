from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "raw" / "what_a_waste_country.xlsx"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

for folder in [MODEL_DIR, REPORT_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. DATASET CONFIGURATION
# --------------------------------------------------

SHEET_NAME = "Country dataset"

TARGET = "msw_total_msw_generated_tonnes_year"

NUMERIC_FEATURES = [
    "gdp",
    "population_number_of_people",
]

CATEGORICAL_FEATURES = [
    "income_id",
    "region_id",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print("\nLoading World Bank dataset...")

    # IMPORTANT: header=1 because the workbook has
    # two header rows. The second row contains
    # the actual Python column names.

    df = pd.read_excel(
        DATA_PATH,
        sheet_name=SHEET_NAME,
        header=1
    )

    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    required_columns = FEATURES + [TARGET]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df[required_columns].copy()

    # Convert numerical columns safely.
    for column in NUMERIC_FEATURES + [TARGET]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove records without a valid target.
    df = df.dropna(subset=[TARGET])

    # Remove impossible or invalid target values.
    df = df[df[TARGET] > 0]

    print(f"Usable country records: {len(df)}")

    if len(df) < 20:
        raise ValueError(
            "Not enough usable records to train reliably."
        )

    return df


# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

def create_models():

    return {
        "Dummy Baseline": DummyRegressor(
            strategy="mean"
        ),

        "Ridge Regression": Ridge(
            alpha=1.0
        ),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=5,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }


# --------------------------------------------------
# 6. TRAIN AND EVALUATE
# --------------------------------------------------

def train_models(df):

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    models = create_models()

    results = []
    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        trained_models[name] = pipeline

        print(f"MAE:  {mae:,.2f}")
        print(f"RMSE: {rmse:,.2f}")
        print(f"R2:   {r2:.4f}")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("RMSE")

    return results_df, trained_models, X_test, y_test


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

def save_results(results_df, trained_models, X_test, y_test):

    results_path = REPORT_DIR / "model_results.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    print(f"\nResults saved to: {results_path}")

    # Select the model with the lowest test RMSE.
    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    model_path = MODEL_DIR / "best_model.joblib"

    joblib.dump(best_model, model_path)

    print(f"Best model: {best_name}")
    print(f"Model saved to: {model_path}")

    # Save actual vs predicted graph.
    predictions = best_model.predict(X_test)

    plt.figure(figsize=(9, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.7
    )

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("Actual waste generation (tonnes/year)")
    plt.ylabel("Predicted waste generation (tonnes/year)")
    plt.title(f"Actual vs Predicted - {best_name}")

    plt.tight_layout()

    graph_path = FIGURE_DIR / "actual_vs_predicted.png"

    plt.savefig(graph_path, dpi=300)
    plt.close()

    print(f"Graph saved to: {graph_path}")

    return best_name


# --------------------------------------------------
# 8. MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("             WASTEWISE ML")
    print(" Municipal Solid Waste Prediction")
    print("=" * 55)

    df = load_data()

    results, models, X_test, y_test = train_models(df)

    best_name = save_results(
        results,
        models,
        X_test,
        y_test
    )

    print("\n" + "=" * 55)
    print("MODEL COMPARISON")
    print("=" * 55)

    print(
        results.to_string(
            index=False,
            formatters={
                "MAE": "{:,.2f}".format,
                "RMSE": "{:,.2f}".format,
                "R2": "{:.4f}".format
            }
        )
    )

    print(f"\nBest model: {best_name}")
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
