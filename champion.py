import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

name = "house-price-prediction"

# Récupérer la version du challenger
challenger = client.get_model_version_by_alias(
    name, "challenger"
)

version = challenger.version

# Promotion en champion
client.set_registered_model_alias(
    name=name,
    alias="champion",
    version=version
)

# Charger le champion
model = mlflow.sklearn.load_model(
    "models:/house-price-prediction@champion"
)

print("Version :", version)
print("Alias : @champion")
print("Modele charge :", model)
print("Nombre d'arbres :", model.n_estimators)