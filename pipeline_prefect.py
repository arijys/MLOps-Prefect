import argparse
import subprocess
import sys

from prefect import task, flow

from main import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

DATA_PATH = "adult.data"
MODEL_PATH = "models/adult_model.pkl"


# ==============================
# TASKS
# ==============================


@task
def install_task():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True
    )


@task
def prepare_task():
    return prepare_data(DATA_PATH)


@task
def train_task(X_train, y_train):
    return train_model(X_train, y_train)


@task
def save_task(model):
    save_model(model, MODEL_PATH)


@task
def load_task():
    return load_model(MODEL_PATH)


@task
def evaluate_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


@task
def format_task():
    subprocess.run([sys.executable, "-m", "black", *FILES], check=True)


@task
def quality_task():
    subprocess.run(
        [sys.executable, "-m", "flake8", *FILES, "--max-line-length=88"], check=True
    )


@task
def security_task():
    subprocess.run([sys.executable, "-m", "bandit", *FILES, "-ll"], check=True)


@task
def test_task():
    subprocess.run(
        [sys.executable, "-m", "pytest", "test_pipeline.py", "-v"], check=True
    )


@task
def git_task():
    subprocess.run(["git", "pull", "--ff-only", "origin", "main"], check=True)
@task
def api_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
        check=True,
    )
@task
def mlflow_task():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            "sqlite:///mlflow.db",
            "--host",
            "0.0.0.0",
            "--port",
            "5000",
        ],
        check=True,
    )
# ==============================
# FLOWS
# ==============================


@flow(name="all")
def all_flow():
    git_task()
    install_task()
    code_flow()

    X_train, X_test, y_train, y_test = prepare_task()

    model = train_task(X_train, y_train)

    save_task(model)
    evaluate_task(model, X_test, y_test)


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, X_test, y_test)


@flow(name="code")
def code_flow():
    format_task()
    quality_task()
    security_task()
    test_task()

@flow(name="api")
def api_flow():
    api_task()

@flow(name="mlflow")
def mlflow_flow():
    mlflow_task()

# ==============================
# EXECUTION
# ==============================


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=["all", "train", "evaluate", "code", "api","mlflow"],
        default="all"
    )

    args = parser.parse_args()

    if args.flow == "all":
        all_flow()

    elif args.flow == "train":
        train_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "code":
        code_flow()

    elif args.flow == "api":
        api_flow()

    elif args.flow == "mlflow":
        mlflow_flow()
