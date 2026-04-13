#!/usr/bin/python3.13
"""Launch MLflow server with correct sys.executable."""
import sys, os
sys.executable = "/usr/bin/python3.13"
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from mlflow.server import _run_server

db_uri = f"sqlite:///{os.path.join(os.getcwd(), 'mlflow.db')}"
art_root = os.path.join(os.getcwd(), "mlartifacts")

if __name__ == "__main__":
    _run_server(
        file_store_path=db_uri,
        registry_store_uri=db_uri,
        default_artifact_root=art_root,
        serve_artifacts=False,
        artifacts_only=False,
        artifacts_destination=None,
        host="127.0.0.1",
        port=5001,
        workers=1,
    )
