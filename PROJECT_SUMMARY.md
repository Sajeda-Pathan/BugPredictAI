# BugAssist: Project Summary Report

**Internship Capstone Project**  
**Developer:** 2nd-year BTech Computer Science Engineering Student

## Problem Statement
Software development teams at enterprise scale receive thousands of bug reports. Manually reviewing and prioritizing these reports is time-consuming, prone to human error, and creates bottlenecks in resolving critical software flaws. There is a need for an automated decision-support system to predict bug severity based on incoming text.

## Objective
The objective of this project is to develop **BugAssist**, a machine learning platform that analyzes historical bug reports to predict the severity of new bugs using Natural Language Processing (NLP). The system is built not to replace developers, but to act as a triage assistant.

## Dataset
- **Source:** Eclipse Bug Reports Dataset (HuggingFace)
- **Size:** 40,000 records
- **Features Analyzed:** `Project`, `Severity Label`, `Short Description`
- **Methodology:** Stratified sampling was used to ensure that critical minority classes (e.g., 'blocker', 'critical') maintained their representation against the highly skewed 'normal' majority class.

## Machine Learning Models
Four models were evaluated for text classification:
1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Classifier (Linear SVC)
4. **SGDClassifier** *(Selected)*

## Evaluation Metrics
Because the dataset is highly imbalanced, overall Accuracy is a misleading metric. Instead, the models were evaluated primarily using the **Macro F1-score**, which balances Precision and Recall across all classes equally. 

## Results
- The **SGDClassifier** achieved the highest Macro F1-score.
- **Feature Importance:** Linear models successfully identified domain-specific vocabulary. Words such as *"crash"*, *"null"*, and *"exception"* were strong mathematical indicators for Critical/Blocker severity, while *"format"* and *"UI"* indicated Trivial/Minor bugs.

## Streamlit Features
BugAssist is deployed as a multi-page interactive web application featuring:
1. **Home:** Project introduction and problem statement.
2. **Dataset Overview:** Quick metrics on the 40k dataset (vocab size, missing values, etc.).
3. **Exploratory Data Analysis:** Visualizations of text lengths and WordClouds.
4. **Severity Prediction:** An interactive tool where users can input bug descriptions to receive a severity prediction, a confidence score, and insights into which specific words influenced the model.
5. **Project Analytics:** Distribution charts of bugs across different software projects.
6. **Model Evaluation:** Confusion matrices and metric comparison tables.

## Key Contributions
- Successfully processed a large real-world dataset (40,000 rows).
- Implemented an end-to-end NLP pipeline (TF-IDF vectorization without data leakage).
- Designed a production-ready, interactive analytics dashboard.
- Ensured strong coding practices, clean architecture, and beginner-friendly documentation.

## Future Scope
- **Rich Data Integration:** Incorporating full-length stack traces and developer metadata (Component, Priority).
- **Advanced NLP:** Migrating from TF-IDF to Contextual Embeddings (BERT) to resolve semantic ambiguities between similar severities.
- **Continuous Learning:** Building a feedback loop where developers can correct predictions, further training the model.
