"""Compare three ML algorithms on two datasets using 5-fold cross-validation."""

from datetime import datetime

import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def run_benchmarks():
    datasets = {
        "Iris": load_iris(),
        "Wine": load_wine()
    }

    algorithms = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0))
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=50, random_state=42, n_jobs=1
        )
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    print("Starting 5-fold cross-validation benchmark...")
    print("This may take a little time.\n")

    for dataset_name, dataset in datasets.items():
        X, y = dataset.data, dataset.target

        for algorithm_name, model in algorithms.items():
            scores = cross_val_score(
                model, X, y, cv=cv, scoring="accuracy", n_jobs=1
            )

            mean_score = np.mean(scores) * 100
            std_score = np.std(scores) * 100

            results.append({
                "dataset": dataset_name,
                "algorithm": algorithm_name,
                "mean": mean_score,
                "std": std_score,
                "folds": scores
            })

            print(
                f"{dataset_name:8} | {algorithm_name:14} | "
                f"Accuracy: {mean_score:.2f}% (+/- {std_score:.2f}%)"
            )

    report = [
        "# Machine Learning Benchmark Results",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Experimental setup",
        "- Datasets: Iris and Wine",
        "- Algorithms: SVM, Decision Tree, Random Forest",
        "- Evaluation: 5-fold stratified cross-validation",
        "- Metric: Classification accuracy",
        "- Random state: 42",
        "",
        "## Results",
        "",
        "| Dataset | Algorithm | Mean Accuracy | Standard Deviation |",
        "|---|---|---:|---:|"
    ]

    for result in results:
        report.append(
            f"| {result['dataset']} | {result['algorithm']} | "
            f"{result['mean']:.2f}% | {result['std']:.2f}% |"
        )

    report += [
        "",
        "## Fold-by-fold accuracy",
        ""
    ]

    for result in results:
        fold_text = ", ".join(
            f"{score * 100:.2f}%" for score in result["folds"]
        )
        report.append(
            f"- **{result['dataset']} - {result['algorithm']}:** {fold_text}"
        )

    report += [
        "",
        "## Interpretation",
        "",
        "Higher mean accuracy indicates better average classification "
        "performance. Lower standard deviation indicates more consistent "
        "performance across the five folds. Results may vary with dataset "
        "and model settings.",
        ""
    ]

    with open("benchmark_results.md", "w", encoding="utf-8") as file:
        file.write("\n".join(report))

    print("\nBenchmark completed.")
    print("Saved results to benchmark_results.md")


if __name__ == "__main__":
    run_benchmarks()
