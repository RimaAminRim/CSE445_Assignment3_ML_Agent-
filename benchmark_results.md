# Machine Learning Benchmark Results

Generated: 2026-12-17 00:00:36

## Experimental setup
- Datasets: Iris and Wine
- Algorithms: SVM, Decision Tree, Random Forest
- Evaluation: 5-fold stratified cross-validation
- Metric: Classification accuracy
- Random state: 42

## Results

| Dataset | Algorithm | Mean Accuracy | Standard Deviation |
|---|---|---:|---:|
| Iris | SVM | 96.00% | 3.89% |
| Iris | Decision Tree | 94.67% | 2.67% |
| Iris | Random Forest | 95.33% | 3.40% |
| Wine | SVM | 98.33% | 2.22% |
| Wine | Decision Tree | 89.32% | 3.80% |
| Wine | Random Forest | 97.75% | 2.13% |

## Fold-by-fold accuracy

- **Iris - SVM:** 100.00%, 96.67%, 90.00%, 100.00%, 93.33%
- **Iris - Decision Tree:** 96.67%, 96.67%, 93.33%, 96.67%, 90.00%
- **Iris - Random Forest:** 96.67%, 96.67%, 93.33%, 100.00%, 90.00%
- **Wine - SVM:** 94.44%, 100.00%, 97.22%, 100.00%, 100.00%
- **Wine - Decision Tree:** 88.89%, 91.67%, 88.89%, 82.86%, 94.29%
- **Wine - Random Forest:** 97.22%, 100.00%, 97.22%, 94.29%, 100.00%

## Interpretation

Higher mean accuracy indicates better average classification performance. Lower standard deviation indicates more consistent performance across the five folds. Results may vary with dataset and model settings.
