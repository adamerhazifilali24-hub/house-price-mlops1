import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# -------- Chargement des paramètres --------
def load_params(params_path="params.yaml"):
    with open(params_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# -------- Création du modèle --------
def get_model(params):
    train = params["train"]

    if train["model"] == "random_forest":
        return RandomForestRegressor(
            random_state=train["random_state"],
            **train["random_forest"]
        )

    if train["model"] == "linear_regression":
        return LinearRegression()

    raise ValueError("Modèle inconnu dans params.yaml")


# -------- Évaluation du modèle --------
def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions))
    }


# -------- Sauvegarde des métriques pour DVC --------
def save_metrics(metrics, output_path="metrics.json"):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {k: round(v, 4) for k, v in metrics.items()},
            f,
            indent=2
        )


# -------- Fonction principale --------
def main():

    # 1. Configuration de MLflow
    params = load_params()
    train = params["train"]

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment(params["model"]["experiment_name"])

    # 2. Chargement des données
    df = pd.read_csv(params["data"]["features_path"])

    target = params["features"]["target"]

    X = df.drop(columns=[target])
    y = df[target]

    # 3. Séparation Train / Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["data"]["test_size"],
        random_state=train["random_state"]
    )

    # 4. Création du modèle
    model = get_model(params)

    run_name = train["model"]

    if run_name == "random_forest":
        run_name = f"random_forest_{model.n_estimators}"

    # 5. Création du Run MLflow
    with mlflow.start_run(run_name=run_name) as run:

        # Enregistrement des paramètres
        mlflow.log_param("model_type", train["model"])
        mlflow.log_param("test_size", params["data"]["test_size"])
        mlflow.log_param("random_state", train["random_state"])

        if train["model"] == "random_forest":
            mlflow.log_params(train["random_forest"])

        # Sauvegarde du fichier de configuration
        mlflow.log_artifact("params.yaml")

        # 6. Entraînement
        model.fit(X_train, y_train)

        # 7. Évaluation
        metrics = evaluate_model(model, X_test, y_test)

        # 8. Enregistrement des métriques dans MLflow
        for name, value in metrics.items():
            mlflow.log_metric(name, value)
            print(f"{name} = {value:.4f}")

        # 9. Sauvegarde du modèle dans MLflow
        trusted_types = []

        if train["model"] == "random_forest":
            trusted_types = ["sklearn.tree._tree.Tree"]

        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(2),
            serialization_format="skops",
            skops_trusted_types=trusted_types
        )

        # 10. Sauvegarde locale pour DVC
        model_path = Path(params["model"]["artifact_path"])

        model_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, model_path)

        save_metrics(metrics)

        print("Run :", run_name)
        print("Run ID :", run.info.run_id)


if __name__ == "__main__":
    main()