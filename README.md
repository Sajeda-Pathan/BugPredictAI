# BugAssist: Intelligent Bug Triage Support Platform

BugAssist is an enterprise-grade Data-Driven Bug Severity Prediction and Prioritization Support System built using Natural Language Processing (NLP) and Machine Learning. 

Designed to assist software developers in managing large volumes of bug reports, this decision-support platform analyzes historical patterns to predict the severity of newly reported bugs based on their textual descriptions.

## Problem Statement
Software teams face high volumes of bug reports. Manually reading, assessing, and assigning severity to these bugs is a time-consuming bottleneck that delays critical fixes. Natural language ambiguity makes prioritization difficult for large engineering teams.

## Features
- **SaaS-Style Dashboard**: Modern, responsive UI with interactive Plotly analytics and dynamic KPI tracking.
- **Real-time Severity Prediction**: Instantly classify bug summaries into 6 severity levels (Blocker, Critical, Major, Normal, Minor, Trivial).
- **Explainable AI**: Displays contextual "Influential Words" showing exactly which terms in the bug report drove the prediction.
- **Enterprise Batch Prediction**: Upload massive CSV backlogs for instantaneous batch processing. Features fuzzy column detection and dataset exportation sorted by severity.
- **Developer Recommendations**: Actionable triage advice mapped directly to the predicted severity class.

## Dataset Information
This project uses a curated 40,000-row subset of the **Eclipse Bug Reports Dataset**.
- **Features Used:** `Project`, `Severity Label`, `Short Description`.
- **Methodology:** The dataset was generated using stratified sampling to preserve the critical minority classes (such as `critical` and `blocker` bugs) while keeping the data manageable for lightweight ML models.
- **Vocabulary Size:** Extracted 5,000 top features using TF-IDF.

## Technologies Used
- **Frontend:** Streamlit, CSS, Plotly
- **Data:** Pandas, NumPy
- **ML/NLP:** Scikit-Learn, SciPy
- **Visuals:** Matplotlib, Seaborn, WordCloud
- **Environment:** Python 3.12+

## Machine Learning Pipeline
1. **Data Collection & Cleaning:** NLP processing to remove noise and empty records.
2. **Stratified Sampling:** Ensuring representation of minority severity classes.
3. **TF-IDF Vectorization:** Converting text to numerical sparse matrices.
4. **SGDClassifier Training:** Linear Support Vector Machine optimized via Stochastic Gradient Descent with log loss for calibrated probability distribution.
5. **Streamlit Deployment:** Inference engine wrapped in a secure, cached local server.

## Installation

1. Ensure you have Python 3.12+ installed, then set up a virtual environment:
```bash
uv venv --python 3.12
source .venv/bin/activate
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Running the Application

### Streamlit Application (BugAssist Dashboard)
To launch the interactive web application, run:
```bash
streamlit run app/app.py
```

### Jupyter Notebook (Analysis & ML Pipeline)
To view the data cleaning, exploratory analysis, and model training steps, run:
```bash
jupyter notebook notebooks/BugAssist.ipynb
```

## Project Structure
```text
BugAssist/
├── app/
│   └── app.py                  # Main Streamlit application
├── data/
│   ├── raw/                    # Original raw Eclipse datasets
│   └── processed/              # Cleaned datasets used for training
├── models/
│   ├── best_model.pkl          # Trained SGDClassifier model
│   └── tfidf_vectorizer.pkl    # Trained TF-IDF vectorizer
├── notebooks/
│   └── BugAssist.ipynb         # Full ML Pipeline and EDA notebook
├── reports/
│   ├── final_qa_report.md      # Exhaustive quality assurance matrix
│   ├── technical_walkthrough.md# Detailed architectural documentation
│   ├── figures/                # EDA graphs and visualizations
│   ├── screenshots/            # UI captures for presentation
│   └── results/                # Model evaluation metrics and comparisons
├── docs/                       # Additional documentation
├── requirements.txt            # Project dependencies
├── README.md                   # Project documentation (this file)
├── LICENSE                     # MIT License
├── .gitignore                  # Git tracking exclusions
└── PROJECT_SUMMARY.md          # High-level overview document
```

## Screenshots
*(Refer to `reports/screenshots/` for high-fidelity UI captures demonstrating the Prediction Engine, Dashboard, and Batch Processing workflows.)*

## Results Summary
The **SGDClassifier** achieved the best Macro F1-score in handling the highly imbalanced dataset. 
- **Key Finding:** Feature importance analysis revealed that words like "crash", "exception", and "null" strongly indicate critical bugs, while "format" or "ui" point to minor bugs.
- **Metrics:** Achieved the highest balance of Precision and Recall across all minority severity classes.

## Future Work
- Integration with Jira / GitHub Issues API.
- Replacing TF-IDF with Transformer models (BERT) for deep semantic understanding.
- Adding developer assignment predictions.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
