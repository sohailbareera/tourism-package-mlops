"""Step 3 - Model building with experiment tracking.
Loads the train/test splits, tunes a Random Forest with GridSearchCV, logs every
candidate and the final metrics to MLflow, evaluates the best model and saves it
into tourism_project/deployment/ so the workflow can commit it to the repo."""
import os
import joblib
import mlflow
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = "tourism_project/deployment/best_tourism_model_v1.joblib"
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("tourism-package-prediction")

# --- Load splits produced by the data-prep job --------------------------------
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest = pd.read_csv("ytest.csv").squeeze()

numeric_features = Xtrain.select_dtypes(include="number").columns.tolist()
categorical_features = Xtrain.select_dtypes(exclude="number").columns.tolist()

# --- Preprocessing + model ----------------------------------------------------
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
)
rf = RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1)
pipeline = make_pipeline(preprocessor, rf)

param_grid = {
    "randomforestclassifier__n_estimators": [150, 300],
    "randomforestclassifier__max_depth": [10, 20, None],
    "randomforestclassifier__min_samples_leaf": [1, 2],
    "randomforestclassifier__max_features": ["sqrt", 0.5],
}

with mlflow.start_run(run_name="random_forest_tuning"):
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid.fit(Xtrain, ytrain)

    # Log every tuned parameter combination as a nested run
    results = grid.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(nested=True, run_name=f"candidate_{i}"):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
            mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

    # Log the best parameters
    mlflow.log_params({f"best_{k}": v for k, v in grid.best_params_.items()})
    best_model = grid.best_estimator_

    # Evaluate on train and test data
    ytrain_pred = best_model.predict(Xtrain)
    ytest_pred = best_model.predict(Xtest)
    ytest_proba = best_model.predict_proba(Xtest)[:, 1]

    metrics = {
        "train_accuracy": accuracy_score(ytrain, ytrain_pred),
        "train_f1": f1_score(ytrain, ytrain_pred),
        "test_accuracy": accuracy_score(ytest, ytest_pred),
        "test_precision": precision_score(ytest, ytest_pred),
        "test_recall": recall_score(ytest, ytest_pred),
        "test_f1": f1_score(ytest, ytest_pred),
        "test_roc_auc": roc_auc_score(ytest, ytest_proba),
    }
    mlflow.log_metrics(metrics)

    print("Best parameters:", grid.best_params_)
    print("\nTest classification report:\n", classification_report(ytest, ytest_pred))
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    # Save the best model (preprocessing + estimator in one pipeline)
    joblib.dump(best_model, MODEL_PATH)
    print("\nBest model saved to", MODEL_PATH)
    try:
        mlflow.log_artifact(MODEL_PATH)
    except Exception as e:  # artifact upload is optional; the model is already saved
        print("Could not log model artifact to MLflow:", e)
