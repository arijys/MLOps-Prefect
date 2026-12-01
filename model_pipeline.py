import mlflow
import mlflow.sklearn
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


COLUMNS = [
    "age", "workclass", "fnlwgt", "education",
    "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country",
    "income"
]


def prepare_data(file_path):
    """Charger et preparer les donnees Adult."""
    df = pd.read_csv(
        file_path,
        names=COLUMNS,
        skipinitialspace=True,
        na_values="?",
        comment="|"
    )

    df = df.dropna(subset=["income"])
    df["income"] = df["income"].str.strip().str.rstrip(".")

    X = df.drop("income", axis=1)
    y = df["income"]

    return train_test_split(
        X, y, test_size=0.2, random_state=42
    )


def train_model(X_train, y_train):
    """Entrainer un modele de classification."""
    numeric_cols = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = X_train.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_transformer = SimpleImputer(
        strategy="median"
    )

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    return model



def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)

    print("Accuracy :", accuracy)
    print(report)

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Adult-Income-Prediction")

    with mlflow.start_run(run_name="RandomForest"):
        classifier = model.named_steps["classifier"]

        mlflow.log_param(
            "n_estimators", classifier.n_estimators
        )
        mlflow.log_param(
            "random_state", classifier.random_state
        )
        mlflow.log_param("model", "RandomForestClassifier")

        mlflow.log_metric("accuracy", accuracy)

        
        mlflow.sklearn.log_model(
        model,
        name="adult_model",
        serialization_format="skops",
        skops_trusted_types=[
          "numpy.dtype",
          "sklearn.tree._tree.Tree"
         ]
        )


        with open("classification_report.txt", "w") as f:
            f.write(report)

        mlflow.log_artifact("classification_report.txt")

    return accuracy



def save_model(model, path="models/adult_model.pkl"):
    """Sauvegarder le modele."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(model, path)
    print("Modele sauvegarde :", path)


def load_model(path="models/adult_model.pkl"):
    """Charger un modele sauvegarde."""
    return joblib.load(path)

def predict(model, features):
    """Effectuer une prediction."""
    X_new = pd.DataFrame([features])
    prediction = model.predict(X_new)
    return prediction[0]
