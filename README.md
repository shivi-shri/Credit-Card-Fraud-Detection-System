# Credit Card Fraud Detection System

A machine learning-based **Credit Card Fraud Detection System** that
preprocesses transaction data, handles class imbalance using **SMOTE**,
trains multiple machine learning models, evaluates their performance,
generates visualization plots, and saves trained models for future use.

## Project Overview

Credit card fraud detection is a highly imbalanced classification
problem because fraudulent transactions are much fewer than legitimate
transactions.

This project uses a combination of:

-   **Logistic Regression** for supervised binary classification
-   **Random Forest** for supervised classification
-   **Isolation Forest** for unsupervised anomaly detection
-   **SMOTE** to address class imbalance
-   **StandardScaler** for feature scaling
-   Evaluation visualizations including:
    -   Confusion Matrix
    -   ROC Curve
    -   Precision-Recall Curve
    -   Sigmoid Activation Function

## Project Structure

``` text
Credit-Card-Fraud-Detection-System/
│
├── data/
│   ├── creditcard.csv
│   └── cleaned_creditcard.csv
│
├── models/
│   ├── isolation_forest.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── scaler.pkl
│
├── visualization/
│   ├── activation_function.png
│   ├── confusion_matrix.png
│   ├── precision_recall_curve.png
│   └── roc_curve.png
│
└── main.py
```

## Features

### 1. Data Loading

The system loads the raw transaction dataset from:

``` text
data/creditcard.csv
```

The target column used for fraud classification is:

``` text
Class
```

where:

-   `0` = Non-Fraud
-   `1` = Fraud

### 2. Data Cleaning

The preprocessing pipeline:

-   Removes duplicate rows
-   Removes rows containing missing values
-   Detects extreme outliers in the `Amount` column using the IQR method
-   Saves the cleaned dataset as:

``` text
data/cleaned_creditcard.csv
```

### 3. Feature Preparation

The `Class` column is separated as the target variable.

The `Time` column is excluded from the model features when it is
present.

### 4. Feature Scaling and SMOTE

The project uses `StandardScaler` to scale the numerical features.

Because fraud datasets are highly imbalanced, **SMOTE (Synthetic
Minority Over-sampling Technique)** is applied to the training data
preparation pipeline to increase representation of the minority fraud
class.

### 5. Machine Learning Models

The system trains three models.

#### Logistic Regression

Used as a supervised binary classification model for predicting whether
a transaction is fraudulent.

Saved as:

``` text
models/logistic_regression.pkl
```

#### Random Forest

A tree-based supervised classification model using 200 estimators.

Saved as:

``` text
models/random_forest.pkl
```

#### Isolation Forest

An unsupervised anomaly detection model trained on the original scaled
dataset.

It identifies anomalous transactions and converts Isolation Forest
predictions into:

``` text
0 = Normal
1 = Fraud
```

Saved as:

``` text
models/isolation_forest.pkl
```

## Model Evaluation

The project generates evaluation results using:

-   Classification Report
-   Confusion Matrix
-   ROC Curve
-   Precision-Recall Curve

The main evaluation plots are generated using the **Random Forest**
model.

The generated visualizations are stored in:

``` text
visualization/
```

### Confusion Matrix

Shows the number of:

-   True Negatives
-   False Positives
-   False Negatives
-   True Positives

### ROC Curve

Displays the relationship between:

-   False Positive Rate
-   True Positive Rate

and calculates the ROC-AUC score.

### Precision-Recall Curve

Shows the relationship between precision and recall, which is
particularly useful for imbalanced classification problems such as fraud
detection.

### Sigmoid Activation Function

The project also generates a graph of the sigmoid function used to
illustrate the activation function associated with Logistic Regression.

## Technologies Used

-   Python
-   NumPy
-   Pandas
-   Scikit-learn
-   Imbalanced-learn
-   Matplotlib
-   Joblib

## Installation

### 1. Clone the repository

``` bash
git clone https://github.com/shivi-shri/Credit-Card-Fraud-Detection-System.git
cd Credit-Card-Fraud-Detection-System
```

### 2. Create a virtual environment

Windows:

``` bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install numpy pandas matplotlib scikit-learn imbalanced-learn joblib
```

## Dataset Setup

Place the raw credit card transaction dataset inside the `data` folder:

``` text
data/creditcard.csv
```

The dataset must contain a `Class` column representing the transaction
label.

The system automatically creates:

``` text
data/cleaned_creditcard.csv
```

after preprocessing.

## Run the Project

From the project root directory, run:

``` bash
python main.py
```

The pipeline performs the following steps:

``` text
Load Dataset
     ↓
Clean & Preprocess Data
     ↓
Prepare Features & Labels
     ↓
Scale Features
     ↓
Apply SMOTE
     ↓
Train-Test Split
     ↓
Train Logistic Regression
     ↓
Train Random Forest
     ↓
Train Isolation Forest
     ↓
Evaluate Models
     ↓
Generate Visualizations
     ↓
Save Trained Models
```

When execution is completed successfully, the terminal displays:

``` text
✅ Pipeline complete: data cleaned, models trained, evaluated, and saved.
```

## Output Files

After running the project, the following files are generated or updated.

### Cleaned Dataset

``` text
data/cleaned_creditcard.csv
```

### Trained Models

``` text
models/logistic_regression.pkl
models/random_forest.pkl
models/isolation_forest.pkl
models/scaler.pkl
```

### Visualizations

``` text
visualization/confusion_matrix.png
visualization/roc_curve.png
visualization/precision_recall_curve.png
visualization/activation_function.png
```

## Workflow Details

The complete implementation is contained in `main.py`.

The pipeline is organized into the following stages:

1.  **Load Data**
2.  **Clean and Preprocess**
3.  **Prepare Features and Labels**
4.  **Scale Features and Apply SMOTE**
5.  **Train Supervised Models**
6.  **Train Isolation Forest**
7.  **Evaluate Predictions**
8.  **Generate Visualization Plots**
9.  **Save Models and Scaler**

## Important Notes

-   The dataset is expected to contain a `Class` column.
-   The raw dataset should be placed at `data/creditcard.csv`.
-   SMOTE is configured with `k_neighbors=2` in the current
    implementation.
-   The Random Forest model is used for the main ROC, Precision-Recall,
    and Confusion Matrix visualizations.
-   The trained `.pkl` files are generated by running `main.py`.
-   The project currently focuses on the machine learning pipeline and
    model generation; it does not include a web interface or real-time
    transaction API.

## Future Enhancements

Possible improvements include:

-   Add a Flask/FastAPI web interface
-   Add real-time transaction prediction
-   Add a transaction input form
-   Compare additional classification algorithms
-   Add cross-validation and hyperparameter tuning
-   Add feature importance analysis
-   Add model performance comparison charts
-   Build a dashboard for fraud analytics
-   Add an API for integrating the model with other applications
-   Add persistent prediction history
-   Add explainable AI techniques such as SHAP

## Author

**Shivani Shrivastava**

GitHub: https://github.com/shivi-shri

## License

This project is intended for educational, research, and demonstration
purposes.
