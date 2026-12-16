import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector

import warnings
warnings.filterwarnings("ignore")


def load_dataset_summary(dataset_name):
    """Load a built-in dataset and return its basic information."""

    datasets = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer
    }

    if dataset_name not in datasets:
        return {
            "error": "Dataset not available. Choose iris, wine, or breast_cancer."
        }

    try:
        dataset = datasets[dataset_name]()
        X = dataset.data
        y = dataset.target

        df = pd.DataFrame(X, columns=dataset.feature_names)

        return {
            "dataset_name": dataset_name,
            "number_of_samples": int(X.shape[0]),
            "number_of_features": int(X.shape[1]),
            "feature_names": list(dataset.feature_names),
            "number_of_classes": int(len(np.unique(y))),
            "class_names": list(dataset.target_names),
            "first_five_rows": df.head().to_dict(orient="records")
        }

    except Exception as e:
        return {"error": str(e)}
def train_sklearn_model(
    dataset_name,
    model_name="decision_tree",
    selected_features=None
):
    """
    Train a Scikit-learn model using all features
    or a selected subset of features.
    """

    datasets = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer
    }

    if dataset_name not in datasets:
        return {"error": "Dataset not available."}

    try:
        dataset = datasets[dataset_name]()
        X = dataset.data
        y = dataset.target
        feature_names = list(dataset.feature_names)

        if selected_features is not None:
            if not selected_features:
                return {"error": "No features were selected."}

            if all(isinstance(f, int) for f in selected_features):
                indices = selected_features
            else:
                indices = [
                    feature_names.index(f)
                    for f in selected_features
                ]

            if any(i < 0 or i >= X.shape[1] for i in indices):
                return {"error": "Invalid feature index."}

            X = X[:, indices]
            used_features = [feature_names[i] for i in indices]
        else:
            used_features = feature_names

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2,
            random_state=42, stratify=y
        )

        if model_name == "decision_tree":
            model = DecisionTreeClassifier(random_state=42)

        elif model_name == "svm":
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", SVC())
            ])

        else:
            return {"error": "Choose decision_tree or svm."}

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        return {
            "dataset": dataset_name,
            "model": model_name,
            "features_used": used_features,
            "number_of_features_used": len(used_features),
            "accuracy": float(accuracy),
            "classification_report": classification_report(
                y_test,
                predictions,
                target_names=dataset.target_names
            )
        }

    except Exception as e:
        return {"error": str(e)}

def tune_model(dataset_name, model_name="svm"):
    """Find the best model settings using GridSearchCV."""

    datasets = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer
    }

    if dataset_name not in datasets:
        return {"error": "Dataset not available."}

    try:
        dataset = datasets[dataset_name]()
        X = dataset.data
        y = dataset.target

        if model_name == "svm":
            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", SVC())
            ])

            parameters = {
                "classifier__C": [0.1, 1, 10],
                "classifier__kernel": ["linear", "rbf"],
                "classifier__gamma": ["scale", "auto"]
            }

        elif model_name == "decision_tree":
            pipeline = DecisionTreeClassifier(random_state=42)

            parameters = {
                "max_depth": [None, 3, 5, 10],
                "min_samples_split": [2, 5, 10],
                "criterion": ["gini", "entropy"]
            }

        else:
            return {"error": "Choose svm or decision_tree."}

        search = GridSearchCV(
            pipeline,
            parameters,
            cv=5,
            scoring="accuracy",
            n_jobs=-1
        )

        search.fit(X, y)

        return {
            "dataset": dataset_name,
            "model": model_name,
            "best_parameters": search.best_params_,
            "best_cv_accuracy": float(search.best_score_)
        }

    except Exception as e:
        return {"error": str(e)}
def apply_pca(dataset_name, n_components=2):
    """
    Reduce dataset features using Principal Component Analysis.
    """

    datasets = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer
    }

    if dataset_name not in datasets:
        return {"error": "Dataset not available."}

    try:
        dataset = datasets[dataset_name]()
        X = dataset.data

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        pca = PCA(n_components=n_components)
        X_reduced = pca.fit_transform(X_scaled)

        return {
            "dataset": dataset_name,
            "original_features": int(X.shape[1]),
            "reduced_features": int(X_reduced.shape[1]),
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "total_explained_variance": float(
                sum(pca.explained_variance_ratio_)
            ),
            "reduced_data_shape": list(X_reduced.shape)
        }

    except Exception as e:
        return {"error": str(e)}
def select_features(dataset_name, n_features=2):
    """
    Select the most useful features using Sequential Feature Selection.
    """

    datasets = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer
    }

    if dataset_name not in datasets:
        return {"error": "Dataset not available."}

    try:
        dataset = datasets[dataset_name]()
        X = dataset.data
        y = dataset.target

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", DecisionTreeClassifier(random_state=42))
        ])

        selector = SequentialFeatureSelector(
            model,
            n_features_to_select=n_features,
            direction="forward",
            scoring="accuracy",
            cv=5,
            n_jobs=-1
        )

        selector.fit(X, y)

        selected_features = [
            dataset.feature_names[i]
            for i in range(len(dataset.feature_names))
            if selector.get_support()[i]
        ]

        return {
            "dataset": dataset_name,
            "original_features": int(X.shape[1]),
            "selected_features_count": len(selected_features),
            "selected_features": selected_features
        }

    except Exception as e:
        return {"error": str(e)}
def train_pytorch_mlp(
    dataset_name,
    hidden_sizes=(64, 32),
    dropout=0.2,
    learning_rate=0.001,
    epochs=100
):
    """
    Train a configurable PyTorch neural network.
    Includes Batch Normalization, Dropout,
    and a learning rate scheduler.
    """

    datasets = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer
    }

    if dataset_name not in datasets:
        return {"error": "Dataset not available."}

    try:
        dataset = datasets[dataset_name]()
        X = dataset.data
        y = dataset.target

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        X_train = torch.tensor(
            X_train, dtype=torch.float32
        ).to(device)

        X_test = torch.tensor(
            X_test, dtype=torch.float32
        ).to(device)

        y_train = torch.tensor(
            y_train, dtype=torch.long
        ).to(device)

        y_test = torch.tensor(
            y_test, dtype=torch.long
        ).to(device)

        layers = []
        input_size = X_train.shape[1]

        for size in hidden_sizes:
            layers.extend([
                nn.Linear(input_size, size),
                nn.BatchNorm1d(size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_size = size

        layers.append(
            nn.Linear(input_size, len(dataset.target_names))
        )

        model = nn.Sequential(*layers).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=30,
            gamma=0.5
        )

        for epoch in range(epochs):
            model.train()

            optimizer.zero_grad()
            outputs = model(X_train)
            loss = criterion(outputs, y_train)

            if torch.isnan(loss):
                return {"error": "NaN loss detected."}

            loss.backward()
            optimizer.step()
            scheduler.step()

        model.eval()

        with torch.no_grad():
            predictions = model(X_test).argmax(dim=1)
            accuracy = (
                predictions == y_test
            ).float().mean().item()

        return {
            "dataset": dataset_name,
            "model": "PyTorch MLP",
            "accuracy": accuracy,
            "accuracy_percentage": round(accuracy * 100, 2),
            "epochs": epochs,
            "hidden_sizes": list(hidden_sizes),
            "dropout": dropout,
            "device": str(device)
        }

    except Exception as e:
        return {"error": str(e)}
