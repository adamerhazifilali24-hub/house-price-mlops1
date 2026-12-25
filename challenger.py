from mlflow.tracking import MlflowClient

client = MlflowClient(
    tracking_uri="http://127.0.0.1:5000"
)

name = "house-price-prediction"
run_id = "b13a41fbfb2c45c1be00d6037141ac49"

# Retrouver la version du modèle à 50 arbres
versions = client.search_model_versions(f"name = '{name}'")

version = next(
    (v.version for v in versions if v.run_id == run_id),
    None
)

if version is None:
    raise ValueError("Modèle à 50 arbres non enregistré")

# Attribuer l'alias challenger
client.set_registered_model_alias(
    name=name,
    alias="challenger",
    version=version
)

# Ajouter un tag de validation
client.set_model_version_tag(
    name=name,
    version=version,
    key="validation_status",
    value="pending_gate"
)

print("Version :", version)
print("Alias : @challenger")
print("Validation : pending_gate")