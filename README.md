# BugPredict AI – AI-Based Software Bug Severity and Priority Prediction

BugPredict AI is a machine learning-based application that analyzes software bug descriptions and predicts their severity using Natural Language Processing (NLP) and TF-IDF vectorization.

The application helps developers understand and organize bug reports by providing predicted severity levels, recommended priorities, and suggested actions. It also supports batch prediction and stores prediction records in an SQLite database.

## Problem Statement

Software development teams receive many bug reports during application development and maintenance. Manually reviewing and classifying every report can take time and delay the resolution of important issues.

BugPredict AI aims to assist developers by automatically analyzing bug descriptions and predicting their severity using machine learning techniques.

## Features

- **Interactive Dashboard:** Displays project information and visual summaries of the bug dataset.
- **Severity Prediction:** Predicts one of six severity levels: Blocker, Critical, Major, Normal, Minor, and Trivial.
- **NLP-Based Text Analysis:** Uses TF-IDF to convert bug descriptions into numerical features.
- **Influential Words:** Displays important words associated with the prediction.
- **Priority Recommendations:** Provides P1, P2, or P3 priority recommendations based on predefined severity rules.
- **Suggested Actions:** Displays recommended actions for different severity levels.
- **Batch Prediction:** Accepts CSV files containing multiple bug reports and predicts their severity.
- **Prediction History:** Saves individual and batch prediction records in an SQLite database.
- **Search Functionality:** Allows users to search previously saved predictions.
- **CSV Export:** Allows users to download prediction results and prediction history.

## Dataset Information

The project uses a dataset containing approximately 40,000 software bug reports.

The raw dataset contains the following columns:

- Project
- Bug ID
- Severity Label
- Resolution Status
- Short Description

The severity labels used in the project are:

1. Blocker
2. Critical
3. Major
4. Normal
5. Minor
6. Trivial

The dataset is imbalanced, with the Normal severity class containing substantially more records than the other classes. This imbalance is considered when evaluating the machine learning models.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend and Application | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Natural Language Processing | TF-IDF |
| Data Visualization | Plotly, Matplotlib, Seaborn |
| Database | SQLite |
| Development Environment | VS Code |

## Machine Learning Workflow

1. **Data Collection:** Load the software bug reports dataset.
2. **Data Cleaning:** Remove invalid or empty records and prepare the text data.
3. **Text Preprocessing:** Prepare bug descriptions for machine learning.
4. **TF-IDF Vectorization:** Convert textual bug descriptions into numerical feature vectors using TF-IDF.
5. **Model Training:** Train and compare different machine learning classification algorithms.
6. **Model Evaluation:** Evaluate the models using Accuracy, Balanced Accuracy, Precision, Recall, and Macro F1-score.
7. **Prediction:** Use the selected trained model to predict the severity of new bug descriptions.
8. **Priority Recommendation:** Apply predefined rules to map predicted severity to P1, P2, or P3 priority.
9. **Database Storage:** Store prediction details and retrieve them through the Prediction History page.

## Machine Learning Algorithms

The project compares the following classification algorithms:

- SGDClassifier
- Linear Support Vector Classifier (LinearSVC)
- Logistic Regression
- Complement Naive Bayes

The SGDClassifier achieved the highest Macro F1-score among the compared models in the recorded evaluation.

The dataset has class imbalance, so model performance is considered using multiple evaluation metrics rather than accuracy alone.

## Priority Mapping

The application uses predefined rules to recommend bug priorities:

| Predicted Severity | Recommended Priority |
|---|---|
| Blocker | P1 |
| Critical | P1 |
| Major | P2 |
| Normal | P2 |
| Minor | P3 |
| Trivial | P3 |

Priority recommendations are rule-based and are not a separate machine learning prediction.

## Database

BugPredict AI uses SQLite to store prediction history.

The `predictions` table contains:

- prediction_id
- bug_description
- predicted_severity
- recommended_priority
- confidence
- priority_reason
- suggested_action
- created_at

The application supports saving predictions, retrieving previous records, searching prediction history, and downloading the records as a CSV file.

## Project Pages

The Streamlit application contains eight pages:

1. Dashboard
2. Dataset Overview
3. Exploratory Data Analysis
4. Severity Prediction
5. Batch Prediction
6. Model Evaluation
7. Prediction History
8. Project Information

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd BugPredictAI
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual GitHub repository URL.

### 2. Create a virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application using:

```powershell
python -m streamlit run app/app.py
```

The application will open in your web browser.

## Project Structure

```text
BugPredictAI/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── bug_reports.csv
│   ├── processed/
│   │   └── cleaned_bug_data.csv
│   └── bugpredict.db
│
├── models/
│   ├── bugpredict_sgd_model.pkl
│   └── bugpredict_tfidf_vectorizer.pkl
│
├── reports/
│   └── results/
│       └── reproducible_model_comparison.csv
│
├── src/
│   ├── __init__.py
│   ├── database.py
│   └── nlp_preprocessor.py
│
├── requirements.txt
├── README.md
└── PROJECT_SUMMARY.md
```

## Future Enhancements

- Integration with Jira and GitHub Issues.
- Experimentation with advanced NLP models such as BERT.
- Developer assignment recommendations.
- Further improvement of prediction performance for minority severity classes.

## License

This project is available under the license included in the repository.
