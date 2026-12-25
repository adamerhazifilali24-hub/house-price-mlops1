import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# 1. Chargement par Run ID
run_id = "b13a41fbfb2c45c1be00d6037141ac49"

model1 = mlflow.sklearn.load_model(
    f"runs:/{run_id}/model"
)

# 2. Chargement par alias
model2 = mlflow.sklearn.load_model(
    "models:/house-price-prediction@challenger"
)

# 3. Charger trois maisons pour tester
df = pd.read_csv("data/processed/features.csv")

X = df.drop(columns=["price"]).head(3)

# 4. Prédictions
pred1 = model1.predict(X)
pred2 = model2.predict(X)

print("Prediction par Run ID :", pred1)
print("Prediction par alias :", pred2)

# 5. Comparaison
print("Predictions identiques :", np.allclose(pred1, pred2))