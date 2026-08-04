# Bug Severity Prediction Model Benchmark & Comparison

## Model Evaluation Metrics (Stratified 5-Fold Cross Validation)

| Model Name | Accuracy | Balanced Accuracy | Macro F1-score | Weighted F1-score | 5-Fold CV Macro F1 | Test Cases |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression (Balanced, C=1.5)** | 0.6019 | 0.4447 | 0.3457 | 0.6674 | 0.3587 | 5/5 |
| **Logistic Regression (Smoothed, C=2.0)** | 0.7511 | 0.3705 | 0.3613 | 0.7590 | 0.3824 | 2/5 |
| **LinearSVC (Calibrated, Balanced)** | 0.8360 | 0.2642 | 0.2919 | 0.7784 | 0.2917 | 1/5 |
| **LinearSVC (Calibrated, Smoothed)** | 0.8355 | 0.2621 | 0.2918 | 0.7770 | 0.2888 | 1/5 |
| **ComplementNB** | 0.8177 | 0.3201 | 0.3359 | 0.7803 | 0.3394 | 2/5 |
| **SGDClassifier (Modified Huber, Balanced)** | 0.7808 | 0.3842 | 0.3711 | 0.7767 | 0.3809 | 3/5 |
| **SGDClassifier (Log Loss, Smoothed)** | 0.8354 | 0.3180 | 0.3348 | 0.7884 | 0.3352 | 2/5 |

## Selected Production Model
- **Algorithm:** `Logistic Regression (Balanced, C=1.5)`
- **Vectorization:** TF-IDF with Algorithmic Morphological Stemming (`ngram_range=(1,2)`, `max_features=25000`, `max_df=0.70`, `sublinear_tf=True`)
- **Balanced Accuracy:** `44.47%`
- **Macro F1-Score:** `0.3457`
- **Weighted F1-Score:** `0.6674`
- **Validation:** 5/5 Test Cases Passed
