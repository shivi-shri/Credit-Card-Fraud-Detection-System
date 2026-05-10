import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve
)
from imblearn.over_sampling import SMOTE
import joblib


# -----------------------------
# PATH SETTINGS
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
VIS_DIR = BASE_DIR / "visualization"

RAW_DATA_PATH = DATA_DIR / "creditcard.csv"
CLEANED_DATA_PATH = DATA_DIR / "cleaned_creditcard.csv"

LOG_REG_MODEL_PATH = MODELS_DIR / "logistic_regression.pkl"
RF_MODEL_PATH = MODELS_DIR / "random_forest.pkl"
IF_MODEL_PATH = MODELS_DIR / "isolation_forest.pkl"

CONF_MATRIX_PATH = VIS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = VIS_DIR / "roc_curve.png"
PR_CURVE_PATH = VIS_DIR / "precision_recall_curve.png"


# -----------------------------
# UTILS
# -----------------------------
def ensure_directories():
    DATA_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    VIS_DIR.mkdir(exist_ok=True)


# -----------------------------
# STEP 1: LOAD DATA
# -----------------------------
def load_data():
    print("[STEP 1] Loading dataset...")
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Data shape: {df.shape}")
    print(df["Class"].value_counts())
    return df


# -----------------------------
# STEP 2: CLEAN + PREPROCESS
# -----------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[STEP 2] Cleaning data...")

    # 1. Remove duplicate rows
    before_dup = df.shape[0]
    df = df.drop_duplicates()
    after_dup = df.shape[0]
    print(f"Removed duplicates: {before_dup - after_dup}")

    # 2. Handle missing values (drop rows with any NA)
    before_na = df.shape[0]
    df = df.dropna()
    after_na = df.shape[0]
    print(f"Removed rows with missing values: {before_na - after_na}")

    # 3. Remove extreme outliers in 'Amount' using IQR
    if "Amount" in df.columns:
        Q1 = df["Amount"].quantile(0.25)
        Q3 = df["Amount"].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        before_out = df.shape[0]
        df = df[(df["Amount"] >= lower_bound) & (df["Amount"] <= upper_bound)]
        after_out = df.shape[0]
        print(f"Removed extreme outliers in 'Amount': {before_out - after_out}")

    print(f"Cleaned data shape: {df.shape}")

    # Save cleaned version
    df.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"Saved cleaned dataset to {CLEANED_DATA_PATH}")

    return df


def prepare_features_and_labels(df: pd.DataFrame):
    print("\n[STEP 2] Preparing features and labels...")

    # Target column
    y = df["Class"].values

    # Drop 'Class' and optionally 'Time' from features
    X = df.drop(columns=["Class"])
    if "Time" in X.columns:
        X = X.drop(columns=["Time"])

    print(f"Feature shape: {X.shape}, Target shape: {y.shape}")
    return X.values, y


def scale_and_smote(X, y):
    print("\n[STEP 2] Scaling features and applying SMOTE...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Original class distribution:")
    print(pd.Series(y).value_counts())

    # FIX: reduce k_neighbors because fraud samples are only 4
    smote = SMOTE(random_state=42, k_neighbors=2)

    X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

    print("After SMOTE class distribution:")
    print(pd.Series(y_resampled).value_counts())

    return X_resampled, y_resampled, scaler


# -----------------------------
# STEP 3: TRAIN MODELS
# -----------------------------
def train_supervised_models(X_train, X_test, y_train, y_test):
    print("\n[STEP 3] Training supervised models...")

    # Logistic Regression
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train, y_train)
    y_pred_log = log_reg.predict(X_test)

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    print("\nLogistic Regression Performance:")
    print(classification_report(y_test, y_pred_log, digits=4))

    print("Random Forest Performance:")
    print(classification_report(y_test, y_pred_rf, digits=4))

    return log_reg, rf, y_pred_log, y_pred_rf


def train_isolation_forest(X_scaled_original, y_original):
    """
    Train Isolation Forest on the original (imbalanced) scaled data.
    """
    print("\n[STEP 3] Training Isolation Forest (unsupervised anomaly detection)...")

    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=float(np.sum(y_original) / len(y_original)),
        random_state=42
    )
    iso_forest.fit(X_scaled_original)

    # Predict: -1 = anomaly (fraud), 1 = normal
    y_pred_if = iso_forest.predict(X_scaled_original)
    # Convert to 0/1 labels: anomaly(-1) -> 1 (fraud), normal(1) -> 0
    y_pred_if_binary = np.where(y_pred_if == -1, 1, 0)

    print("\nIsolation Forest Performance (on original data):")
    print(classification_report(y_original, y_pred_if_binary, digits=4))

    return iso_forest


# -----------------------------
# STEP 4: EVALUATION & PLOTS
# -----------------------------
def plot_conf_matrix_and_save(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix ({title}):")
    print(cm)

    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Confusion Matrix - {title}")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Non-Fraud", "Fraud"])
    plt.yticks(tick_marks, ["Non-Fraud", "Fraud"])

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved confusion matrix plot to {save_path}")


def plot_roc_and_save(y_true, y_score, title, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {title}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved ROC curve to {save_path}")


def plot_pr_and_save(y_true, y_score, title, save_path):
    precision, recall, _ = precision_recall_curve(y_true, y_score)

    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {title}")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Precision-Recall curve to {save_path}")


# -----------------------------
# STEP 5: SAVE MODELS
# -----------------------------
def save_models(log_reg, rf, iso_forest, scaler):
    print("\n[STEP 5] Saving models and scaler...")
    joblib.dump(log_reg, LOG_REG_MODEL_PATH)
    joblib.dump(rf, RF_MODEL_PATH)
    joblib.dump(iso_forest, IF_MODEL_PATH)
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

    print(f"Saved Logistic Regression model to {LOG_REG_MODEL_PATH}")
    print(f"Saved Random Forest model to {RF_MODEL_PATH}")
    print(f"Saved Isolation Forest model to {IF_MODEL_PATH}")
    print(f"Saved scaler to {MODELS_DIR / 'scaler.pkl'}")


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def main():
    ensure_directories()

    # Step 1: Load raw data
    df_raw = load_data()

    # Step 2: Clean data
    df_clean = clean_data(df_raw)

    # Prepare features/labels on cleaned data
    X, y = prepare_features_and_labels(df_clean)

    # Save scaled data with SMOTE for supervised models
    X_resampled, y_resampled, scaler = scale_and_smote(X, y)

    # Train-test split (on resampled data for supervised models)
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled,
        y_resampled,
        test_size=0.2,
        stratify=y_resampled,
        random_state=42,
    )

    # Step 3: Train supervised models
    log_reg, rf, y_pred_log, y_pred_rf = train_supervised_models(
        X_train, X_test, y_train, y_test
    )

    # Step 3 (cont.): Train Isolation Forest on original scaled data (no SMOTE)
    scaler_for_if = StandardScaler()
    X_scaled_original = scaler_for_if.fit_transform(X)
    iso_forest = train_isolation_forest(X_scaled_original, y)

    # Step 4: Evaluate + plots (use Random Forest probabilities as main plots)
    print("\n[STEP 4] Generating evaluation plots (Random Forest)...")

    # Confusion matrix (Random Forest)
    plot_conf_matrix_and_save(y_test, y_pred_rf, "Random Forest", CONF_MATRIX_PATH)

    # ROC and PR curves
    if hasattr(rf, "predict_proba"):
        y_score_rf = rf.predict_proba(X_test)[:, 1]
    else:
        # Fallback for models without predict_proba
        y_score_rf = rf.decision_function(X_test)

    plot_roc_and_save(y_test, y_score_rf, "Random Forest", ROC_CURVE_PATH)
    plot_pr_and_save(y_test, y_score_rf, "Random Forest", PR_CURVE_PATH)

# EXTRA: Plot activation function graph
    ACTIVATION_PATH = VIS_DIR / "activation_function.png"
    plot_activation_function(ACTIVATION_PATH)


    # Step 5: Save models
    save_models(log_reg, rf, iso_forest, scaler)

    print("\n✅ Pipeline complete: data cleaned, models trained, evaluated, and saved.")

# -----------------------------
# EXTRA: ACTIVATION FUNCTION + PLOT
# -----------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def plot_activation_function(save_path):
    print("\n[EXTRA] Plotting Activation Function (Sigmoid)...")

    x = np.linspace(-10, 10, 400)
    y = sigmoid(x)

    plt.figure(figsize=(6, 4))
    plt.plot(x, y)
    plt.title("Sigmoid Activation Function")
    plt.xlabel("x")
    plt.ylabel("sigmoid(x)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"Saved activation function plot to {save_path}")


if __name__ == "__main__":
    main()
