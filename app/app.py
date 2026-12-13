import os
import sys
import time
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------------------------------------------------------
# 1. Base Setup & Path Resolution
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.nlp_preprocessor import nlp_text_preprocessor, porter_stem
from src.database import init_db, save_prediction, get_prediction_history

# Initialize the SQLite database
init_db()

# ------------------------------------------------------------------------------
# 2. Page Configuration & Custom CSS (Clean Enterprise Theme)
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="BugAssist - Intelligent Bug Triage Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

def inject_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Main Container Spacing */
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1300px;
        }

        /* Metric Card Styling */
        [data-testid="stMetricValue"] {
            font-size: 1.8rem;
            font-weight: 700;
            color: #1E293B;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.88rem;
            font-weight: 500;
            color: #64748B;
        }

        /* Severity Badges */
        .badge {
            padding: 6px 16px;
            border-radius: 20px;
            font-size: 0.95rem;
            font-weight: 700;
            color: white;
            display: inline-block;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .badge-critical { background-color: #EF4444; }
        .badge-blocker { background-color: #991B1B; }
        .badge-major { background-color: #F97316; }
        .badge-normal { background-color: #3B82F6; }
        .badge-minor { background-color: #10B981; }
        .badge-trivial { background-color: #64748B; }

        /* Semantic Confidence Badges */
        .conf-high {
            background-color: #10B981;
            color: white;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .conf-med {
            background-color: #F97316;
            color: white;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .conf-low {
            background-color: #64748B;
            color: white;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 600;
            font-size: 0.85rem;
        }

        /* Tech Stack Cards */
        .tech-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 12px 16px;
            margin-bottom: 10px;
        }
        .tech-title {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: #64748B;
            margin-bottom: 4px;
        }
        .tech-desc {
            font-size: 0.95rem;
            font-weight: 600;
            color: #1E293B;
        }

        /* Helper Subtext */
        .field-helper {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: -12px;
            margin-bottom: 12px;
        }

        /* Minimal Footer */
        .app-footer {
            margin-top: 50px;
            padding-top: 20px;
            border-top: 1px solid #E2E8F0;
            text-align: center;
            color: #94A3B8;
            font-size: 0.85rem;
            line-height: 1.6;
        }
        </style>
    """, unsafe_allow_html=True)

inject_custom_css()

# ------------------------------------------------------------------------------
# 3. Cached Data & Artifact Loaders
# ------------------------------------------------------------------------------
@st.cache_data
def load_dataset():
    data_path = os.path.join(BASE_DIR, 'data/processed/cleaned_bug_data.csv')
    df = pd.read_csv(data_path)
    df['Short Description'] = df['Short Description'].astype(str)
    return df

@st.cache_resource
def load_production_artifacts():
    model_path = os.path.join(BASE_DIR, 'models/bugpredict_sgd_model.pkl')
    tfidf_path = os.path.join(BASE_DIR, 'models/bugpredict_tfidf_vectorizer.pkl')

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)

    return model, tfidf

@st.cache_data
def load_model_benchmarks():
    csv_path = os.path.join(
        BASE_DIR,
        'reports/results/reproducible_model_comparison.csv'
    )
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return pd.DataFrame()

@st.cache_data
def get_sample_csv_data():
    sample_df = pd.DataFrame({
        'Bug ID': [1001, 1002, 1003, 1004, 1005],
        'Issue Title': [
            'NullPointerException when clicking save',
            'Typo in the settings menu',
            'Database timeout during batch processing',
            'UI alignment is slightly off on mobile',
            'Application crashes unexpectedly on startup'
        ],
        'Details': [
            'Clicking the save button in the main view throws a NullPointerException and halts the application.',
            'The word "settings" is spelled "setings" in the dropdown menu.',
            'When processing more than 10k records, the database connection times out and fails the job.',
            'The avatar image overlaps with the user name on screens smaller than 600px.',
            'Opening the application immediately causes a fatal crash before the UI renders.'
        ]
    })
    return sample_df.to_csv(index=False).encode('utf-8')

# Initialize Application State
try:
    df = load_dataset()
    model, tfidf = load_production_artifacts()
    benchmarks_df = load_model_benchmarks()
    data_loaded = True
except Exception as e:
    st.error(f"Initialization error loading production artifacts: {e}")
    data_loaded = False


# ------------------------------------------------------------------------------
# 4. Render Pages
# ------------------------------------------------------------------------------

def render_dashboard():
    st.title("BugAssist Dashboard")
    st.markdown("Intelligent bug triage platform designed for automated severity assessment and engineering prioritization.")
    st.write("")

    # Dynamic Metric Extraction
    total_records = len(df)
    total_projects = df['Project'].nunique()
    total_classes = df['Severity Label'].nunique()
    prod_model_name = type(model).__name__
    evaluated_count = len(benchmarks_df) if not benchmarks_df.empty else 4

    # Top KPI Cards
    kpi_cols = st.columns(5)
    with kpi_cols[0]:
        with st.container(border=True):
            st.metric("Total Bug Reports", f"{total_records:,}")
    with kpi_cols[1]:
        with st.container(border=True):
            st.metric("Projects Analyzed", f"{total_projects}")
    with kpi_cols[2]:
        with st.container(border=True):
            st.metric("Severity Classes", f"{total_classes}")
    with kpi_cols[3]:
        with st.container(border=True):
            st.metric("Models Evaluated", f"{evaluated_count}")
    with kpi_cols[4]:
        with st.container(border=True):
            st.metric("Production Model", prod_model_name)

    st.write("")
    col_left, col_right = st.columns([1.6, 1])

    with col_left:
        with st.container(border=True):
            st.subheader("Project Overview")
            st.markdown("""
            **Business Problem:** Manual bug triage in large software ecosystems is labor-intensive, error-prone, and delays resolution of critical defects. Unstructured text descriptions complicate consistent severity assignment.

            **System Objective:** BugAssist provides an automated, NLP-driven decision support system that predicts defect severity in real-time, surfaces influential diagnostic terms, and suggests immediate remediation actions.
            """)

        with st.container(border=True):
            st.subheader("Workflow Pipeline")
            st.markdown("""
            1. **Data Ingestion:** Extract raw multi-project bug reports from open-source repositories.
            2. **Preprocessing:** Clean noise, normalize case, and apply morphological suffix-stripping stemming.
            3. **Feature Engineering:** Transform textual summaries into numerical features via sublinear TF-IDF vectorization.
            4. **Model Optimization:** Benchmark linear and probabilistic classifiers using stratified cross-validation and class balancing.
            5. **Production Inference:** Deliver sub-50ms predictions with calibrated probability distributions and token importance analysis.
            """)

        with st.container(border=True):
            st.subheader("Key Features")
            st.markdown("""
            - **Real-Time Triage:** Single-ticket severity classification with calibrated class probabilities.
            - **Automated Batch Processing:** High-throughput CSV processing with fuzzy column auto-detection.
            - **Interpretability Engine:** Real-time token importance extraction for transparent decision making.
            - **Comprehensive Evaluation:** Multi-model benchmark comparisons and dataset analytics.
            """)

    with col_right:
        with st.container(border=True):
            st.subheader("Technologies Used")

            st.markdown("""
            <div class="tech-card">
                <div class="tech-title">Frontend Framework</div>
                <div class="tech-desc">Streamlit, Custom CSS</div>
            </div>
            <div class="tech-card">
                <div class="tech-title">Programming Language</div>
                <div class="tech-desc">Python 3.12</div>
            </div>
            <div class="tech-card">
                <div class="tech-title">Machine Learning</div>
                <div class="tech-desc">Scikit-Learn</div>
            </div>
            <div class="tech-card">
                <div class="tech-title">Feature Engineering</div>
                <div class="tech-desc">TF-IDF Vectorization, Morphological Stemming</div>
            </div>
            <div class="tech-card">
                <div class="tech-title">Data Processing</div>
                <div class="tech-desc">Pandas, NumPy</div>
            </div>
            <div class="tech-card">
                <div class="tech-title">Visualization</div>
                <div class="tech-desc">Plotly, Seaborn, Matplotlib</div>
            </div>
            """, unsafe_allow_html=True)

        with st.container(border=True):
            st.subheader("Dataset Summary")
            vocab_count = len(tfidf.vocabulary_) if hasattr(tfidf, 'vocabulary_') else 24328
            st.write(f"**Source:** Eclipse Open-Source Ecosystem")
            st.write(f"**Total Records:** {total_records:,} bug reports")
            st.write(f"**Vocabulary Features:** {vocab_count:,} n-grams (1-2)")
            st.write(f"**Validation Split:** 80% Training / 20% Held-out Test")


def render_dataset_overview():
    st.title("Dataset Overview")
    st.markdown("Detailed breakdown of the curated Eclipse bug repository dataset.")
    st.write("")

    vocab_count = len(tfidf.vocabulary_) if hasattr(tfidf, 'vocabulary_') else 24328

    cols = st.columns(5)
    with cols[0]:
        with st.container(border=True):
            st.metric("Dataset Shape", f"{df.shape[0]:,} x {df.shape[1]}")
    with cols[1]:
        with st.container(border=True):
            st.metric("Missing Values", df.isnull().sum().sum())
    with cols[2]:
        with st.container(border=True):
            st.metric("Duplicate Records", df.duplicated().sum())
    with cols[3]:
        with st.container(border=True):
            st.metric("Projects", df['Project'].nunique())
    with cols[4]:
        with st.container(border=True):
            st.metric("Vocabulary Size", f"{vocab_count:,}")

    st.write("")
    col1, col2 = st.columns([2, 1])
    with col1:
        with st.container(border=True):
            st.subheader("Severity Distribution")
            sev_counts = df['Severity Label'].value_counts().reset_index()
            sev_counts.columns = ['Severity Label', 'Count']

            fig = px.bar(
                sev_counts,
                x='Severity Label',
                y='Count',
                color='Severity Label',
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig.update_layout(showlegend=False, xaxis_title="Severity", yaxis_title="Count", margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)

        with st.container(border=True):
            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)

    with col2:
        with st.container(border=True):
            st.subheader("Summary Statistics")
            st.write(f"**Total Records:** {len(df):,}")
            st.write(f"**Columns:** {', '.join(df.columns.tolist())}")

        with st.container(border=True):
            st.subheader("Distribution Analysis")
            st.write("The dataset exhibits real-world class imbalance where 'Normal' represents the dominant severity class, while 'Blocker' and 'Trivial' constitute specialized tails. The modeling pipeline incorporates balanced class weighting to handle this asymmetry.")


def render_eda():
    st.title("Exploratory Data Analysis")
    st.markdown("Textual distribution and vocabulary exploration across bug reports.")
    st.write("")

    df['word_count'] = df['Short Description'].apply(lambda x: len(str(x).split()))

    with st.container(border=True):
        st.subheader("Bug Summary Word Count Distribution")
        fig = px.histogram(df, x="word_count", nbins=40, color_discrete_sequence=['#4F46E5'])
        fig.update_layout(xaxis_title="Number of Words", yaxis_title="Frequency", margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Observation: The majority of bug titles are concise (between 5 and 15 words), providing high-density discriminatory tokens suitable for n-gram TF-IDF representations.")

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("Global Vocabulary (Word Cloud)")
            text_all = ' '.join(df['Short Description'].astype(str).tolist()[:5000])
            wordcloud_all = WordCloud(width=600, height=350, background_color='white', colormap='Blues', max_words=80).generate(text_all)
            fig_wc, ax_wc = plt.subplots(figsize=(6, 3.5))
            ax_wc.imshow(wordcloud_all, interpolation='bilinear')
            ax_wc.axis('off')
            st.pyplot(fig_wc)
            st.caption("Prominent global tokens reflect core software components: error, exception, window, project, editor.")

    with col2:
        with st.container(border=True):
            st.subheader("Vocabulary by Severity")
            severity_options = df['Severity Label'].value_counts().index.tolist()
            selected_sev = st.selectbox("Select Severity Class:", severity_options)

            text_sev = ' '.join(df[df['Severity Label'] == selected_sev]['Short Description'].astype(str).tolist()[:2000])
            if text_sev:
                wc = WordCloud(width=600, height=350, background_color='white', colormap='Reds' if selected_sev in ['blocker', 'critical'] else 'Greens', max_words=80).generate(text_sev)
                fig_wc2, ax_wc2 = plt.subplots(figsize=(6, 3.5))
                ax_wc2.imshow(wc, interpolation='bilinear')
                ax_wc2.axis('off')
                st.pyplot(fig_wc2)
                st.caption(f"Domain-specific terminology associated with '{selected_sev.capitalize()}' defects.")
def get_priority_recommendation(prediction):
    priority_rules = {
        "blocker": (
            "P1",
            "A blocker-level defect may stop essential system functionality.",
            "Immediate hotfix required. System halted. Escalate to engineering leadership."
        ),
        "critical": (
            "P1",
            "A critical defect requires urgent engineering attention.",
            "Assign immediately and prioritize before the next release."
        ),
        "major": (
            "P2",
            "A major defect should be addressed in an upcoming sprint.",
            "Review immediately and schedule for the next sprint."
        ),
        "normal": (
            "P2",
            "A normal defect can be handled through regular sprint planning.",
            "Include in regular sprint planning and queue for development."
        ),
        "minor": (
            "P3",
            "A minor defect generally does not interrupt essential functionality.",
            "Fix during routine maintenance."
        ),
        "trivial": (
            "P3",
            "A trivial defect can usually wait for routine maintenance.",
            "Fix when convenient."
        )
    }

    return priority_rules.get(
        prediction,
        ("P2", "Manual review is recommended.", "Review during regular triage session.")
    )

def render_prediction():
    st.title("Severity Prediction")
    st.markdown("Real-time severity assessment using the deployed production classifier.")
    st.write("")

    col1, col2 = st.columns([1, 1])

    with col1:
        with st.container(border=True):
            st.subheader("Input Card")
            user_input = st.text_area(
                "Bug Summary and Description",
                height=150,
                placeholder="e.g., Application crashes immediately after clicking the Login button. The application becomes unresponsive..."
            )
            predict_btn = st.button("Predict Severity", type="primary", use_container_width=True)

    if predict_btn:
        if not user_input or user_input.strip() == "":
            st.warning("Invalid Input: Please enter a bug description (cannot be empty or whitespace only).")
        else:
            with st.spinner("Analyzing bug report..."):
                start_time = time.time()
                try:
                    input_tfidf = tfidf.transform([user_input])
                    prediction = model.predict(input_tfidf)[0].lower()

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(input_tfidf)[0]
                        classes = model.classes_
                        top_conf = float(np.max(probabilities))
                    else:
                        top_conf = 0.0
                        classes = []
                        probabilities = []

                    pred_time = time.time() - start_time

                    # Suggested Action Mapping
                                        # Suggested Action and Priority Mapping
                    priority, priority_reason, action_text = get_priority_recommendation(prediction)
                    # Save prediction details in SQLite database
                    save_prediction(
                         bug_description=user_input.strip(),
                         predicted_severity=prediction,
                         recommended_priority=priority,
                         confidence=top_conf,
                         priority_reason=priority_reason,
                        suggested_action=action_text
                        )

                    st.success("Prediction saved successfully in the database!")
                    badge_class = f"badge-{prediction}" if prediction in ['critical', 'blocker', 'major', 'normal', 'minor', 'trivial'] else "badge-normal"
                    # if prediction == 'blocker':
                #     action_text = "Immediate hotfix required. System halted. Escalate to engineering leadership."
                    # elif prediction == 'critical':
                    #     action_text = "Assign immediately and prioritize before the next release."
                    # elif prediction == 'major':
                    #     acction_text = "Review immediately and schedule for the next sprint."
                    # elif prediction == 'normal':
                    #     action_text = "Include in regular sprint planning and queue for development."
                    # elif prediction == 'minor':
                    #     action_text = "Low priority cosmetic or non-blocking defect. Fix during routine maintenance."
                    # elif prediction == 'trivial':
                    #     action_text = "Cosmetic / typo defect. Fix when convenient."
                    # else:
                    #     action_text = "Review during regular triage session."

                    # badge_class = f"badge-{prediction}" if prediction in ['critical', 'blocker', 'major', 'normal', 'minor', 'trivial'] else "badge-normal"

                    # if top_conf >= 0.70:
                    #     conf_badge = f"<span class='conf-high'>{top_conf*100:.1f}%</span>"
                    # elif top_conf >= 0.40:
                    #     conf_badge = f"<span class='conf-med'>{top_conf*100:.1f}%</span>"
                    # else:
                    #     conf_badge = f"<span class='conf-low'>{top_conf*100:.1f}%</span>"
                    badge_class = f"badge-{prediction}" if prediction in ['critical', 'blocker', 'major', 'normal', 'minor', 'trivial'] else "badge-normal"

                    if top_conf >= 0.70:
                        conf_badge = f"<span class='conf-high'>{top_conf*100:.1f}%</span>"
                    elif top_conf >= 0.40:
                        conf_badge = f"<span class='conf-med'>{top_conf*100:.1f}%</span>"
                    else:
                        conf_badge = f"<span class='conf-low'>{top_conf*100:.1f}%</span>"

                    with col2:
                        with st.container(border=True):
                            st.subheader("Prediction Summary")
                            st.markdown(f"**Predicted Severity:** <br><span class='badge {badge_class}'>{prediction.upper()}</span>", unsafe_allow_html=True)
                            st.markdown(f"<br>**Model Used:** `{type(model).__name__}`", unsafe_allow_html=True)
                            st.markdown(f"**Prediction Confidence:** {conf_badge}", unsafe_allow_html=True)
                            st.markdown(f"**Prediction Time:** `{pred_time*1000:.2f} ms`")

                    st.write("")
                    col3, col4 = st.columns([1.5, 1])

                    with col3:
                        with st.container(border=True):
                            st.subheader("Predicted Probability Distribution")
                            if len(classes) > 0:
                                prob_df = pd.DataFrame({'Severity': classes, 'Probability': probabilities})
                                prob_df = prob_df.sort_values(by='Probability', ascending=True)

                                colors = ['#4F46E5' if s.lower() == prediction else '#CBD5E1' for s in prob_df['Severity']]

                                fig = go.Figure(go.Bar(
                                    x=prob_df['Probability'],
                                    y=prob_df['Severity'],
                                    orientation='h',
                                    marker_color=colors,
                                    text=[f"{p*100:.1f}%" for p in prob_df['Probability']],
                                    textposition='auto'
                                ))
                                fig.update_layout(xaxis_title="Probability", yaxis_title="", margin=dict(t=20, b=20, l=20, r=20), height=250)
                                st.plotly_chart(fig, use_container_width=True)

                    with col4:
                        with st.container(border=True):
                            st.subheader("Influential Words")
                            if hasattr(model, 'coef_'):
                                feature_names = np.array(tfidf.get_feature_names_out())
                                class_idx = list(model.classes_).index(prediction)

                                tfidf_array = input_tfidf.toarray()[0]
                                class_coef = model.coef_[class_idx]

                                contributions = tfidf_array * class_coef
                                non_zero_indices = np.nonzero(tfidf_array)[0]
                                positive_indices = [i for i in non_zero_indices if contributions[i] > 0]

                                if len(positive_indices) > 0:
                                    sorted_indices = sorted(positive_indices, key=lambda i: abs(contributions[i]), reverse=True)
                                    top_indices = sorted_indices[:10]
                                    top_words = feature_names[top_indices]

                                    st.write("Top terms that positively influenced this prediction:")
                                    st.markdown(" • ".join([f"**{w}**" for w in top_words]))
                                else:
                                    st.write("No strongly positive vocabulary terms identified for this input.")
                            else:
                                st.write("Feature coefficient explanation not supported for this model.")

                    st.write("")
                    with st.container(border=True):
                        st.subheader("Suggested Action")
                        st.markdown(f"**Recommended Priority:** `{priority}`")
                        st.caption(priority_reason)
                        st.write(action_text)
                except Exception as e:
                    st.error(f"Prediction error: {e}")
    else:
        with col2:
            with st.container(border=True):
                st.subheader("Prediction Summary")
                st.info("No prediction yet.\n\nEnter a bug report and click **Predict Severity**.")


def render_batch_prediction():
    st.title("Batch Prediction")
    st.markdown("Upload a CSV file containing multiple bug reports to predict their severities in bulk.")
    st.write("")

    with st.container(border=True):
        st.subheader("CSV Dataset Upload")
        col_text, col_dl = st.columns([3, 1])
        with col_text:
            st.markdown("Ensure your CSV file contains columns representing the bug title and description. All original columns are preserved in the output.")
        with col_dl:
            st.download_button(
                label="Download Sample CSV",
                data=get_sample_csv_data(),
                file_name="sample_bug_reports.csv",
                mime="text/csv",
                use_container_width=True
            )

        uploaded_file = st.file_uploader("Upload CSV Dataset", type=['csv'])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            if batch_df.empty:
                st.error("Uploaded CSV file is empty. Please provide a valid dataset.")
                return

            st.success(f"Successfully loaded dataset with {len(batch_df):,} rows.")

            # Intelligent Fuzzy Column Detection
            title_aliases = ['title', 'issue title', 'summary', 'bug summary', 'headline', 'short description', 'bug_title', 'name']
            desc_aliases = ['description', 'details', 'body', 'content', 'text', 'issue description', 'bug description', 'long description', 'comment']

            detected_title = next((col for col in batch_df.columns if col.strip().lower() in title_aliases), None)
            detected_desc = next((col for col in batch_df.columns if col.strip().lower() in desc_aliases), None)

            title_idx = batch_df.columns.get_loc(detected_title) if detected_title else 0
            desc_idx = batch_df.columns.get_loc(detected_desc) if detected_desc else (1 if len(batch_df.columns) > 1 else 0)

            with st.container(border=True):
                st.subheader("Column Mapping")
                st.markdown("Select or confirm the columns corresponding to bug titles and descriptions.")

                col_map1, col_map2 = st.columns(2)
                with col_map1:
                    summary_col = st.selectbox(
                        "Bug Title Column",
                        batch_df.columns,
                        index=title_idx,
                        key="batch_summary_col"
                    )
                    st.markdown("<p class='field-helper'>Choose the column containing the bug title or short summary.</p>", unsafe_allow_html=True)

                with col_map2:
                    desc_col = st.selectbox(
                        "Bug Description Column",
                        batch_df.columns,
                        index=desc_idx,
                        key="batch_desc_col"
                    )
                    st.markdown("<p class='field-helper'>Choose the column containing the detailed bug description.</p>", unsafe_allow_html=True)

            if st.button("Run Batch Prediction", type="primary"):
                start_time = time.time()

                batch_df['Combined_Text'] = batch_df[summary_col].astype(str).fillna('') + " " + batch_df[desc_col].astype(str).fillna('')

                progress_bar = st.progress(0)
                status_text = st.empty()
                status_text.text("Vectorizing textual data...")

                try:
                    X_batch = tfidf.transform(batch_df['Combined_Text'])
                    status_text.text("Generating severity predictions...")

                    preds = model.predict(X_batch)
                    batch_df['Predicted Severity'] = preds

                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(X_batch)
                        batch_df['Prediction Probability'] = np.max(probs, axis=1)

                    progress_bar.progress(100)
                    proc_time = time.time() - start_time
                    status_text.success(f"Prediction completed in {proc_time:.2f} seconds!")
                    time.sleep(0.8)
                    progress_bar.empty()
                    status_text.empty()

                    severity_order = ['blocker', 'critical', 'major', 'normal', 'minor', 'trivial']
                    batch_df['Predicted Severity'] = batch_df['Predicted Severity'].str.lower()

# Generate priority recommendations for every predicted bug
                    priority_details = batch_df['Predicted Severity'].apply(
                         lambda severity: get_priority_recommendation(str(severity).lower())
                    )

                    batch_df['Recommended Priority'] = [
                        details[0] for details in priority_details
                        ]

                    batch_df['Priority Reason'] = [
                        details[1] for details in priority_details
                        ]

                    batch_df['Suggested Action'] = [
                         details[2] for details in priority_details
                        ]

                    # Save all batch predictions in SQLite
                    for _, row in batch_df.iterrows():
                        confidence = (
                            float(row['Prediction Probability'])
                            if 'Prediction Probability' in batch_df.columns
                            else None
                        )

                        save_prediction(
                            bug_description=str(row['Combined_Text']),
                            predicted_severity=str(row['Predicted Severity']),
                            recommended_priority=row['Recommended Priority'],
                            confidence=confidence,
                            priority_reason=row['Priority Reason'],
                            suggested_action=row['Suggested Action']
                        )

                    st.success(
                        f"{len(batch_df)} batch predictions saved successfully in the database!"
                    )


# Sort reports by predicted severity
                    batch_df['Predicted Severity'] = pd.Categorical(
                    batch_df['Predicted Severity'],
                    categories=severity_order,
                    ordered=True
                    )
                    batch_df = batch_df.sort_values('Predicted Severity')

                    st.write("")
                    st.subheader("Batch Summary")
                    kpi_cols = st.columns(7)
                    val_counts = batch_df['Predicted Severity'].value_counts()
                    with kpi_cols[0]:
                        with st.container(border=True):
                            st.metric("Total", len(batch_df))
                    for i, sev in enumerate(severity_order):
                        with kpi_cols[i+1]:
                            with st.container(border=True):
                                st.metric(sev.capitalize(), int(val_counts.get(sev, 0)))

                    st.write("")
                    col_dist, col_table = st.columns([1, 2])

                    with col_dist:
                        with st.container(border=True):
                            st.subheader("Severity Distribution")
                            dist_df = val_counts.reset_index()
                            dist_df.columns = ['Severity', 'Count']
                            fig_dist = px.bar(dist_df, x='Severity', y='Count', color='Severity', color_discrete_sequence=px.colors.qualitative.Safe)
                            fig_dist.update_layout(showlegend=False, margin=dict(t=20, b=20, l=20, r=20))
                            st.plotly_chart(fig_dist, use_container_width=True)

                    with col_table:
                        with st.container(border=True):
                            st.subheader("Processed Bug Reports")
                            display_df = batch_df.drop(columns=['Combined_Text'])
                            st.dataframe(display_df, use_container_width=True, height=350)

                            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
                            csv_data = display_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                "Download Predicted Reports (CSV)",
                                data=csv_data,
                                file_name=f"predicted_bug_reports_{timestamp}.csv",
                                mime="text/csv",
                                type="primary"
                            )
                except Exception as e:
                    st.error(f"Error during batch execution: {e}")
        except Exception as e:
            st.error(f"Error reading CSV file: {e}")


def render_model_evaluation():
    st.title("Model Evaluation & Benchmarking")
    st.markdown(
        "Comparative performance metrics from a reproducible "
        "stratified 80/20 train-test evaluation."
    )
    st.write("")

    if benchmarks_df.empty:
        st.warning("Reproducible model comparison data not found.")
        return

    # Full-width model comparison table
    with st.container(border=True):
        st.subheader("Model Comparison Benchmark")

        highlight_cols = [
            c for c in ['Macro F1', 'Accuracy', 'Balanced Accuracy']
            if c in benchmarks_df.columns
        ]

        if highlight_cols:
            styled_df = benchmarks_df.style.highlight_max(
                subset=highlight_cols,
                color='rgba(16, 185, 129, 0.25)'
            )
            st.dataframe(
                styled_df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.dataframe(
                benchmarks_df,
                use_container_width=True,
                hide_index=True
            )

    # Chart and methodology sections
    col1, col2 = st.columns([1.2, 1])

    with col1:
        with st.container(border=True):
            st.subheader("Macro F1 Performance Comparison")

            f1_col = (
                'Macro F1'
                if 'Macro F1' in benchmarks_df.columns
                else benchmarks_df.columns[1]
            )

            fig = px.bar(
                benchmarks_df,
                x='Model',
                y=f1_col,
                text_auto='.3f',
                color=f1_col,
                color_continuous_scale='Teal'
            )

            fig.update_layout(
                margin=dict(t=20, b=20, l=20, r=20),
                xaxis_tickangle=-25
            )

            st.plotly_chart(fig, use_container_width=True)

    with col2:
        with st.container(border=True):
            st.subheader("Evaluation Methodology")

            st.markdown("""
            - **Evaluation Method:** Stratified 80/20 train-test split.
            - **Random State:** 42, for reproducibility.
            - **Text Processing:** TF-IDF with unigrams and bigrams, fitted only on training data.
            - **Primary Metric:** Macro F1-score, giving equal importance to all severity classes.
            - **Additional Metrics:** Accuracy, Balanced Accuracy, Macro Precision and Macro Recall.
            - **Class Imbalance Handling:** Class weighting was used for SGD Classifier, Linear SVC and Logistic Regression.
            - **Model Selection:** SGD Classifier achieved the highest Macro F1-score (36.02%).
            - **Production Model:** The selected SGD Classifier was subsequently trained on the complete dataset.
            """)

        with st.container(border=True):
            st.subheader("Global Feature Importance")

            st.markdown(
                f"Top positively indicative tokens from the active "
                f"**{type(model).__name__}** production model:"
            )

            if hasattr(model, 'coef_'):
                feature_names = np.array(tfidf.get_feature_names_out())
                cols = st.columns(3)

                for i, class_label in enumerate(model.classes_[:3]):
                    top_indices = np.argsort(model.coef_[i])[-5:]
                    top_words = feature_names[top_indices]

                    with cols[i]:
                        st.markdown(f"**{class_label.upper()}**")
                        st.write(", ".join(top_words))
            else:
                st.write(
                    "Feature coefficients not available for this model type."
                )

def render_prediction_history():
    st.title("Prediction History")
    st.markdown("View previously saved bug predictions from the SQLite database.")
    st.write("")

    records = get_prediction_history()

    if not records:
        st.info("No prediction history available yet.")
        return

    columns = [
        "Prediction ID",
        "Bug Description",
        "Predicted Severity",
        "Recommended Priority",
        "Confidence",
        "Priority Reason",
        "Suggested Action",
        "Created At"
    ]

    history_df = pd.DataFrame(records, columns=columns)

    # Search saved predictions
    search_text = st.text_input(
        "Search Bug Description",
        placeholder="Enter a keyword to search..."
    )

    if search_text:
        history_df = history_df[
            history_df["Bug Description"].str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Saved Predictions", len(records))

    with col2:
        st.metric("Matching Records", len(history_df))

    st.write("")

    if history_df.empty:
        st.warning("No matching prediction records found.")
    else:
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    # Download history
    csv_data = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction History",
        data=csv_data,
        file_name="bug_prediction_history.csv",
        mime="text/csv"
    )


def render_project_information():
    st.title("Project Information")
    st.markdown("System architecture, dataset analytics, and project governance.")
    st.write("")

    col1, col2 = st.columns([1.5, 1])
    with col1:
        with st.container(border=True):
            st.subheader("Project Distribution in Dataset")
            project_counts = df['Project'].value_counts().reset_index()
            project_counts.columns = ['Project', 'Count']
            fig = px.bar(project_counts, x='Project', y='Count', color='Count', color_continuous_scale='Blues')
            fig.update_layout(margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Distribution of bug reports across the 11 Eclipse sub-projects.")

    with col2:
        with st.container(border=True):
            st.subheader("Top Contributing Projects")
            st.dataframe(project_counts.head(6), use_container_width=True, hide_index=True)

        with st.container(border=True):
            st.subheader("Developer & Repository Details")
            st.markdown("""
            **Developer:** Abhijith Nair
            **Version:** 1.0.0 (Production Release)
            **Repository:** [github.com/abh-arin/BugAssist.git](https://github.com/abh-arin/BugAssist.git)
            **Year:** 2026
            """)

    st.write("")
    with st.container(border=True):
        st.subheader("Severity Proportion by Top Projects")
        top_5_projects = project_counts.head(5)['Project'].tolist()
        df_top = df[df['Project'].isin(top_5_projects)]

        ct = pd.crosstab(df_top['Project'], df_top['Severity Label'], normalize='index') * 100
        ct = ct.reset_index().melt(id_vars='Project', var_name='Severity', value_name='Percentage')

        fig2 = px.bar(ct, x='Project', y='Percentage', color='Severity', color_discrete_sequence=px.colors.qualitative.Safe)
        fig2.update_layout(barmode='stack', margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Comparison of severity profiles across highest-volume projects.")





# ------------------------------------------------------------------------------
# 5. Navigation Configuration (No Emojis, Minimal Sidebar)
# ------------------------------------------------------------------------------
if data_loaded:
    with st.sidebar:
        st.markdown("### BugAssist")
        st.markdown("<p style='color:#64748B; font-size: 0.88rem; margin-top:-8px;'>Intelligent Bug Triage Platform</p>", unsafe_allow_html=True)

    pg = st.navigation({
        "Overview": [
            st.Page(render_dashboard, title="Dashboard"),
            st.Page(render_dataset_overview, title="Dataset Overview"),
            st.Page(render_eda, title="Exploratory Data Analysis")
        ],
        "Machine Learning": [
            st.Page(render_prediction, title="Severity Prediction"),
            st.Page(render_batch_prediction, title="Batch Prediction"),
            st.Page(render_model_evaluation, title="Model Evaluation")
        ],
        "System": [
                    st.Page(render_prediction_history, title="Prediction History"),
                    st.Page(render_project_information, title="Project Information")
]
    })

    pg.run()
