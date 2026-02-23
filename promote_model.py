"""Helper script to ensure the iris-classifier model has Staging and Production versions."""
import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

MODEL = "iris-classifier"

try:
    versions = client.search_model_versions(f"name='{MODEL}'")
    print(f"All versions of '{MODEL}':")
    for v in versions:
        print(f"  version={v.version}  stage={v.current_stage}  run={v.run_id[:8]}")

    staging    = client.get_latest_versions(MODEL, stages=["Staging"])
    production = client.get_latest_versions(MODEL, stages=["Production"])
    none_stage = client.get_latest_versions(MODEL, stages=["None"])

    print(f"\nStaging    : {[v.version for v in staging]}")
    print(f"Production : {[v.version for v in production]}")
    print(f"None       : {[v.version for v in none_stage]}")

    # Promote the latest None version to Staging if needed
    if not staging and none_stage:
        ver = none_stage[-1].version
        client.transition_model_version_stage(MODEL, ver, "Staging", archive_existing_versions=False)
        print(f"\n✅ Promoted version {ver} → Staging")

    # Promote the latest Staging version to Production if needed
    staging = client.get_latest_versions(MODEL, stages=["Staging"])
    if not production and staging:
        ver = staging[-1].version
        client.transition_model_version_stage(MODEL, ver, "Production", archive_existing_versions=False)
        print(f"✅ Promoted version {ver} → Production")

    # Final state
    staging    = client.get_latest_versions(MODEL, stages=["Staging"])
    production = client.get_latest_versions(MODEL, stages=["Production"])
    print(f"\nFinal → Staging: {[v.version for v in staging]}  Production: {[v.version for v in production]}")

except Exception as e:
    print(f"Model not found or error: {e}")
    print("Please run train.py first: ..\\..venv\\Scripts\\python.exe train.py")
