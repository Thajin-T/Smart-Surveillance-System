import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATASET_PATH = "surveillance_ml_dataset.csv"
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )
df = pd.read_csv(DATASET_PATH)
print("Dataset loaded successfully!")
print("Total records:", len(df))
df["actual_label"] = (
    df["actual_label"]
    .astype("string")
    .str.strip()
    .str.title()
)
df = df.dropna(subset=["actual_label"])
df = df[
    df["actual_label"].isin(["Normal", "Suspicious"])
].copy()
print("\nLabel distribution:")
print(df["actual_label"].value_counts())
if df["actual_label"].nunique() != 2:
    raise ValueError(
        "Both Normal and Suspicious labels are required."
    )
feature_columns = [
    "hour_of_day",
    "duration_seconds",
    "detection_count",
    "avg_confidence",
    "avg_box_width",
    "avg_box_height"
]
missing_columns = [
    col for col in feature_columns if col not in df.columns
]
if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )
X = df[feature_columns].copy()
y = df["actual_label"].copy()
for column in feature_columns:
    X[column] = pd.to_numeric(
        X[column], errors="coerce"
    )
print("\nSelected features:")
print(feature_columns)
print("\nMissing feature values:")
print(X.isna().sum())
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "random_forest",
        RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42
        )
    )
])
print("\nTraining Random Forest model...")
model.fit(X_train, y_train)
print("Model training completed!")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\n========== MODEL EVALUATION ==========")
print(f"\nAccuracy: {accuracy:.2%}")
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=["Normal", "Suspicious"],
        zero_division=0
    )
)
print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["Normal", "Suspicious"]
    )
)
rf_model = model.named_steps["random_forest"]
importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": rf_model.feature_importances_
})
importance = importance.sort_values(
    by="Importance",
    ascending=False
)
print("\n========== FEATURE IMPORTANCE ==========")
print(importance.to_string(index=False))
MODEL_PATH = "random_forest_surveillance.pkl"
joblib.dump(model, MODEL_PATH)
print("\nTrained model saved successfully!")
print("Model location:", os.path.abspath(MODEL_PATH))
print("\n========== SAMPLE PREDICTION ==========")
sample_incident = X_test.iloc[[0]]
prediction = model.predict(sample_incident)[0]
probabilities = model.predict_proba(sample_incident)[0]
print("Predicted label:", prediction)
print("\nPrediction probabilities:")
for label, probability in zip(
    model.classes_, probabilities
):
    print(f"{label}: {probability:.2%}")
print("\nRandom Forest process completed!")
print("\n========== FEATURE ANALYSIS ==========")
analysis_df = df.groupby("actual_label")[feature_columns].mean()
print(analysis_df.round(3))
print("\n========== MISSING VALUES BY LABEL ==========")
print(
    df.groupby("actual_label")["duration_seconds"]
    .apply(lambda x: x.isna().sum())
)