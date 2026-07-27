import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import os
import plotly.express as px
import plotly.graph_objects as go
import time
from datetime import datetime

# 1. Page Configuration
st.set_page_config(page_title="BugAssist", page_icon="🐞", layout="wide", initial_sidebar_state="expanded")

# 2. Global CSS Injection for SaaS Aesthetics
def inject_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        
        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif;
        }
        
        /* Enhanced Severity Badge */
        .badge {
            padding: 8px 18px;
            border-radius: 25px;
            font-size: 1.05em;
            font-weight: 800;
            color: white;
            display: inline-block;
            box-shadow: 0 4px 6px rgba(0,0,0,0.15);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .badge-critical { background-color: #EF4444; } /* Red */
        .badge-blocker { background-color: #7F1D1D; } /* Dark Red */
        .badge-major { background-color: #F97316; } /* Orange */
        .badge-normal { background-color: #3B82F6; } /* Blue */
        .badge-minor { background-color: #10B981; } /* Green */
        .badge-trivial { background-color: #64748B; } /* Slate/Grey */
        
        /* Semantic Confidence Badges */
        .conf-high { background-color: #10B981; color: white; padding: 4px 10px; border-radius: 12px; font-weight: 600; font-size: 0.9em; }
        .conf-med { background-color: #F97316; color: white; padding: 4px 10px; border-radius: 12px; font-weight: 600; font-size: 0.9em; }
        .conf-low { background-color: #64748B; color: white; padding: 4px 10px; border-radius: 12px; font-weight: 600; font-size: 0.9em; }
        
        /* Spacing improvements */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        
        /* Professional Footer */
        .footer {
            margin-top: 60px;
            padding-top: 25px;
            border-top: 1px solid #E2E8F0;
            text-align: center;
            color: #64748B;
            font-size: 0.9em;
            line-height: 1.5;
        }
        </style>
    """, unsafe_allow_html=True)

inject_custom_css()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 3. Cached Data & Model Loading
@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE_DIR, 'data/processed/cleaned_bug_data.csv'))
    df['Short Description'] = df['Short Description'].astype(str)
    return df

@st.cache_resource
def load_model_and_vectorizer():
    model = joblib.load(os.path.join(BASE_DIR, 'models/best_model.pkl'))
    tfidf = joblib.load(os.path.join(BASE_DIR, 'models/tfidf_vectorizer.pkl'))
    return model, tfidf

@st.cache_data
def load_model_results():
    return pd.read_csv(os.path.join(BASE_DIR, 'reports/results/model_comparison.csv'))

@st.cache_data
def get_sample_csv():
    sample_df = pd.DataFrame({
        'Bug ID': [1001, 1002, 1003, 1004, 1005],
        'Issue Title': [
            'NullPointerException when clicking save',
            'Typo in the settings menu',
            'Database timeout during batch processing',
            'UI alignment is slightly off on mobile',
            'App crashes unexpectedly on startup'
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

try:
    df = load_data()
    model, tfidf = load_model_and_vectorizer()
    results_df = load_model_results()
    data_loaded = True
except Exception as e:
    st.error(f"Error loading required files. Ensure the ML pipeline has run. Details: {e}")
    data_loaded = False


# ==============================================================================
# Render Functions for Pages
# ==============================================================================

def render_dashboard():
    st.title("BugAssist Dashboard")
    st.markdown("Welcome to the intelligent bug triage platform designed for modern software teams.")
    st.write("")
    
    cols = st.columns(4)
    with cols[0]:
        with st.container(border=True): st.metric("Total Bug Reports", "40,000")
    with cols[1]:
        with st.container(border=True): st.metric("Projects", "11")
    with cols[2]:
        with st.container(border=True): st.metric("Severity Classes", "6")
    with cols[3]:
        with st.container(border=True): st.metric("Machine Learning Models", "4")
            
    st.write("")
    col1, col2 = st.columns([2, 1])
    with col1:
        with st.container(border=True):
            st.subheader("Project Overview")
            st.markdown("""
            **Business Problem:** Manual bug triage is time-consuming, prone to human error, and delays critical fixes. Natural language ambiguity makes prioritization difficult for large engineering teams.
            
            **Project Objective:** Develop an intelligent, NLP-driven decision support system to empower developers, reduce triage time, and ensure critical bugs are prioritized instantly.
            """)
            
        with st.container(border=True):
            st.subheader("Workflow")
            st.markdown("""
            1. 📥 **Data Ingestion:** Extract raw Eclipse bug reports.
            2. 🧹 **Preprocessing:** Clean text, remove noise, and perform stratified sampling.
            3. 🔠 **Vectorization:** Convert text to numerical features using TF-IDF.
            4. 🧠 **Machine Learning:** Train linear models optimized for sparse matrices.
            5. 🚀 **Inference:** Deploy via Streamlit for real-time decision support.
            """)
            
    with col2:
        with st.container(border=True):
            st.subheader("Technologies Used")
            st.markdown("""
            - **Frontend:** Streamlit, CSS
            - **Data:** Pandas, NumPy
            - **ML/NLP:** Scikit-Learn, TF-IDF
            - **Visuals:** Plotly, Seaborn
            """)
            
        with st.container(border=True):
            st.subheader("Quick Navigation")
            st.markdown("""
            - Use the sidebar to analyze the **Dataset Overview**.
            - Access **Severity Prediction** to test the model.
            - Process bulk issues in **Batch Prediction**.
            """)

def render_dataset_overview():
    st.title("Dataset Overview")
    
    try:
        vocab_size = f"{pd.read_csv(os.path.join(BASE_DIR, 'reports/results/metrics.csv'))['Vocabulary Size'].iloc[0]:,}"
    except:
        vocab_size = "N/A"
        
    st.markdown("#### Dataset Cards")
    cols = st.columns(5)
    with cols[0]:
        with st.container(border=True): st.metric("Dataset Shape", f"{df.shape[0]:,} x {df.shape[1]}")
    with cols[1]:
        with st.container(border=True): st.metric("Missing Values", df.isnull().sum().sum())
    with cols[2]:
        with st.container(border=True): st.metric("Duplicate Records", df.duplicated().sum())
    with cols[3]:
        with st.container(border=True): st.metric("Projects", df['Project'].nunique())
    with cols[4]:
        with st.container(border=True): st.metric("Vocabulary Size", vocab_size)
        
    st.write("")
    col1, col2 = st.columns([2, 1])
    with col1:
        with st.container(border=True):
            st.subheader("Interactive Severity Distribution")
            sev_counts = df['Severity Label'].value_counts().reset_index()
            sev_counts.columns = ['Severity Label', 'Count']
            fig = px.bar(sev_counts, x='Severity Label', y='Count', color='Severity Label', color_discrete_sequence=px.colors.qualitative.Pastel)
            fig.update_layout(showlegend=False, xaxis_title="Severity", yaxis_title="Count", margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)
            
        with st.container(border=True):
            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
    with col2:
        with st.container(border=True):
            st.subheader("Summary Statistics")
            st.write("**Rows:** 40,000")
            st.write("**Columns:**")
            st.write(", ".join(df.columns.tolist()))
            
        with st.container(border=True):
            st.subheader("Key Insights")
            st.info("💡 **Observation:** The dataset is heavily imbalanced. 'Normal' bugs dominate the distribution, while 'Blocker' and 'Trivial' are rare. This mimics real-world enterprise reporting and requires robust modeling techniques like Stratified Sampling.")

def render_eda():
    st.title("Exploratory Data Analysis")
    
    df['word_count'] = df['Short Description'].apply(lambda x: len(str(x).split()))
    
    with st.container(border=True):
        st.subheader("Bug Title Word Count Distribution")
        st.markdown("Displays the length of bug summaries in terms of word count.")
        
        fig = px.histogram(df, x="word_count", nbins=40, color_discrete_sequence=['#6366F1'])
        fig.update_layout(xaxis_title="Number of Words", yaxis_title="Frequency", margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)
        
        st.info("💡 **Key Insight:** Most bug reports are concise, typically containing between 5 and 15 words. This validates the use of TF-IDF feature extraction over heavy deep learning document analysis models.")
        
    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("Overall Vocabulary (WordCloud)")
            st.markdown("Static visualization of the most frequent terms across all bug reports.")
            text_all = ' '.join(df['Short Description'].astype(str).tolist())
            wordcloud_all = WordCloud(width=600, height=350, background_color='white', colormap='viridis', max_words=100).generate(text_all)
            fig_wc, ax_wc = plt.subplots(figsize=(6, 3.5))
            ax_wc.imshow(wordcloud_all, interpolation='bilinear')
            ax_wc.axis('off')
            st.pyplot(fig_wc)
            st.info("💡 **Key Insight:** Prominent terms relate to core UI and system concepts (e.g., error, exception, window, view).")
            
    with col2:
        with st.container(border=True):
            st.subheader("Vocabulary by Severity")
            st.markdown("Analyze how terminology shifts across different severity classes.")
            severity_options = df['Severity Label'].value_counts().index.tolist()
            selected_sev = st.selectbox("Select Severity Class:", severity_options)
            
            text_sev = ' '.join(df[df['Severity Label'] == selected_sev]['Short Description'].astype(str).tolist())
            if text_sev:
                wc = WordCloud(width=600, height=350, background_color='white', colormap='magma', max_words=80).generate(text_sev)
                fig_wc2, ax_wc2 = plt.subplots(figsize=(6, 3.5))
                ax_wc2.imshow(wc, interpolation='bilinear')
                ax_wc2.axis('off')
                st.pyplot(fig_wc2)
                st.info(f"💡 **Key Insight:** You can observe unique domain terms surfacing when isolating the '{selected_sev}' class.")


def render_prediction():
    st.title("Severity Prediction")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        with st.container(border=True):
            st.subheader("Input Card")
            user_input = st.text_area("Bug Summary and Description", height=150, placeholder="e.g., NullPointerException when clicking the save button in the main view...")
            predict_btn = st.button("Predict Severity", type="primary", use_container_width=True)
            
    if predict_btn:
        if not user_input or user_input.strip() == "":
            st.warning("⚠️ Invalid Input: Please enter a valid bug description (cannot be empty or whitespace only).")
        else:
            with st.spinner("Analyzing bug report..."):
                start_time = time.time()
                try:
                    input_tfidf = tfidf.transform([user_input])
                    prediction = model.predict(input_tfidf)[0].lower()
                    
                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(input_tfidf)[0]
                        classes = model.classes_
                        top_conf = np.max(probabilities)
                    else:
                        top_conf = 0.0
                        classes = []
                        probabilities = []
                        
                    pred_time = time.time() - start_time
                    
                    # 1. Suggested Action Mapping
                    if prediction == 'blocker':
                        action_text = "Immediate hotfix required. Escalate to engineering leadership."
                    elif prediction == 'critical':
                        action_text = "Assign immediately and prioritize before the next release."
                    elif prediction == 'major':
                        action_text = "Review immediately and schedule for the next sprint."
                    elif prediction == 'normal':
                        action_text = "Include in regular sprint planning."
                    elif prediction == 'minor':
                        action_text = "Low priority. Fix during routine maintenance."
                    elif prediction == 'trivial':
                        action_text = "Cosmetic issue. Fix when convenient."
                    else:
                        action_text = "Review during triage."

                    # 2. Enhanced Severity Badge
                    badge_class = f"badge-{prediction}" if prediction in ['critical', 'blocker', 'major', 'normal', 'minor', 'trivial'] else "badge-normal"
                    
                    # 3. Confidence Display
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
                                # Sort descending probability so highest is at the top of horizontal chart
                                prob_df = prob_df.sort_values(by='Probability', ascending=True) 
                                
                                colors = ['#6366F1' if s.lower() == prediction else '#CBD5E1' for s in prob_df['Severity']]
                                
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
                                
                                # Retrieve tfidf array and coefficients
                                tfidf_array = input_tfidf.toarray()[0]
                                class_coef = model.coef_[class_idx]
                                
                                # Compute feature importance for current input
                                contributions = tfidf_array * class_coef
                                non_zero_indices = np.nonzero(tfidf_array)[0]
                                positive_indices = [i for i in non_zero_indices if contributions[i] > 0]
                                
                                if len(positive_indices) > 0:
                                    # Sort by absolute contribution descending
                                    sorted_indices = sorted(positive_indices, key=lambda i: abs(contributions[i]), reverse=True)
                                    top_indices = sorted_indices[:10]
                                    top_words = feature_names[top_indices]
                                    
                                    st.write("Top terms that positively influenced this prediction:")
                                    st.markdown("\n".join([f"• **{w}**" for w in top_words]))
                                else:
                                    st.info("No highly influential terms identified in this input.")
                            else:
                                st.write("Not supported for this model type.")
                                
                    st.write("")
                    with st.container(border=True):
                        st.subheader("Suggested Action")
                        st.write(action_text)
                except Exception as e:
                    st.error(f"An unexpected error occurred during prediction: {e}")
    else:
        # Empty State
        with col2:
            with st.container(border=True):
                st.subheader("Prediction Summary")
                st.info("No prediction yet.\n\nEnter a bug report and click **Predict Severity**.")

def render_batch_prediction():
    st.title("Batch Prediction")
    st.markdown("Upload a CSV file containing multiple bug reports to predict their severities automatically.")
    
    with st.container(border=True):
        st.subheader("CSV Upload")
        col_text, col_dl = st.columns([3, 1])
        with col_text:
            st.markdown("Ensure your CSV contains text columns representing the **Summary** and **Description**. Additional columns will be preserved.")
        with col_dl:
            st.download_button(label="Download Sample CSV", data=get_sample_csv(), file_name="sample_bug_reports.csv", mime="text/csv", use_container_width=True)
            
        uploaded_file = st.file_uploader("Upload Bug Reports (CSV)", type=['csv'])
        
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            if batch_df.empty:
                st.error("⚠️ The uploaded CSV file is empty. Please upload a valid dataset.")
                return
                
            st.success(f"Successfully loaded {len(batch_df)} rows.")
            
            # Fuzzy Column Detection
            possible_summary_cols = ['summary', 'bug summary', 'title', 'issue title', 'short description']
            possible_desc_cols = ['description', 'bug description', 'issue description', 'details', 'body']
            
            detected_summary = next((col for col in batch_df.columns if col.strip().lower() in possible_summary_cols), None)
            detected_desc = next((col for col in batch_df.columns if col.strip().lower() in possible_desc_cols), None)
            
            with st.container(border=True):
                st.subheader("Column Mapping")
                st.write("Match the dataset columns to the required features.")
                col_map1, col_map2 = st.columns(2)
                with col_map1:
                    summary_col = st.selectbox("Select Summary / Title Column", batch_df.columns, index=batch_df.columns.get_loc(detected_summary) if detected_summary else 0)
                with col_map2:
                    desc_col = st.selectbox("Select Description / Details Column", batch_df.columns, index=batch_df.columns.get_loc(detected_desc) if detected_desc else 0)
                    
            if st.button("Run Batch Prediction", type="primary"):
                start_time = time.time()
                
                # Combine exactly as during training
                batch_df['Combined_Text'] = batch_df[summary_col].astype(str).fillna('') + " " + batch_df[desc_col].astype(str).fillna('')
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                status_text.text("Vectorizing text...")
                
                try:
                    X_batch = tfidf.transform(batch_df['Combined_Text'])
                    status_text.text("Predicting severities...")
                    
                    preds = model.predict(X_batch)
                    batch_df['Predicted Severity'] = preds
                    
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(X_batch)
                        batch_df['Prediction Probability'] = np.max(probs, axis=1)
                        
                    progress_bar.progress(100)
                    proc_time = time.time() - start_time
                    status_text.success(f"✅ Prediction completed in {proc_time:.2f} seconds!")
                    time.sleep(1)
                    progress_bar.empty()
                    status_text.empty()
                    
                    # Sort dataframe properly
                    severity_order = ['blocker', 'critical', 'major', 'normal', 'minor', 'trivial']
                    batch_df['Predicted Severity'] = batch_df['Predicted Severity'].str.lower()
                    batch_df['Predicted Severity'] = pd.Categorical(batch_df['Predicted Severity'], categories=severity_order, ordered=True)
                    batch_df = batch_df.sort_values('Predicted Severity')
                    
                    # Batch Summary KPI Cards
                    st.subheader("Batch Summary")
                    kpi_cols = st.columns(7)
                    val_counts = batch_df['Predicted Severity'].value_counts()
                    with kpi_cols[0]:
                        with st.container(border=True): st.metric("Total", len(batch_df))
                    for i, sev in enumerate(severity_order):
                        with kpi_cols[i+1]:
                            with st.container(border=True): st.metric(sev.capitalize(), val_counts.get(sev, 0))
                    
                    st.write("")
                    col_dist, col_table = st.columns([1, 2])
                    
                    with col_dist:
                        with st.container(border=True):
                            st.subheader("Severity Distribution")
                            dist_df = val_counts.reset_index()
                            dist_df.columns = ['Severity', 'Count']
                            fig_dist = px.bar(dist_df, x='Severity', y='Count', color='Severity', color_discrete_sequence=px.colors.qualitative.Pastel)
                            fig_dist.update_layout(showlegend=False, margin=dict(t=20, b=20, l=20, r=20))
                            st.plotly_chart(fig_dist, use_container_width=True)
                            st.info("💡 **Business Insight:** Provides an immediate macro-view of the health of the uploaded issue backlog.")
                    
                    with col_table:
                        with st.container(border=True):
                            st.subheader("Processed Reports")
                            display_df = batch_df.drop(columns=['Combined_Text'])
                            st.dataframe(display_df, use_container_width=True, height=400)
                            
                            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
                            csv_data = display_df.to_csv(index=False).encode('utf-8')
                            st.download_button("Download Predicted Reports (CSV)", data=csv_data, file_name=f"predicted_bug_reports_{timestamp}.csv", mime="text/csv", type="primary")
                            
                except Exception as e:
                    st.error(f"An error occurred during batch processing: {e}")
                    
        except Exception as e:
            st.error(f"Error parsing CSV file: {e}")


def render_project_analytics():
    st.title("Project Analytics")
    
    col1, col2 = st.columns([1.5, 1])
    with col1:
        with st.container(border=True):
            st.subheader("Project Distribution")
            project_counts = df['Project'].value_counts().reset_index()
            project_counts.columns = ['Project', 'Count']
            fig = px.bar(project_counts, x='Project', y='Count', color='Count', color_continuous_scale='Blues')
            fig.update_layout(margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)
            st.info("💡 **Business Insight:** Identifies which components are the most brittle. Resources should be allocated to projects with consistently high bug volumes.")
            
    with col2:
        with st.container(border=True):
            st.subheader("Top Projects")
            st.dataframe(project_counts.head(5), use_container_width=True, hide_index=True)
            
        with st.container(border=True):
            st.subheader("Key Insights")
            st.write("Certain projects overwhelmingly dominate the issue tracker. This distribution mimics real-world enterprise software where core platform modules receive the vast majority of tickets.")
            
    st.write("")
    with st.container(border=True):
        st.subheader("Severity by Project")
        top_projects = project_counts.head(5)['Project']
        df_top = df[df['Project'].isin(top_projects)]
        
        ct = pd.crosstab(df_top['Project'], df_top['Severity Label'], normalize='index') * 100
        ct = ct.reset_index().melt(id_vars='Project', var_name='Severity', value_name='Percentage')
        
        fig2 = px.bar(ct, x='Project', y='Percentage', color='Severity', color_discrete_sequence=px.colors.qualitative.Set2)
        fig2.update_layout(barmode='stack', margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig2, use_container_width=True)
        st.info("💡 **Business Insight:** Compares the severity profile of the top 5 projects. Crucial for identifying if a seemingly low-volume project actually produces a disproportionate amount of 'Blocker' issues.")

def render_model_evaluation():
    st.title("Model Evaluation")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        with st.container(border=True):
            st.subheader("Model Comparison Table")
            st.dataframe(results_df.style.highlight_max(subset=['Macro F1-score', 'Accuracy'], color='rgba(16, 185, 129, 0.2)'), use_container_width=True, hide_index=True)
            
        with st.container(border=True):
            st.subheader("Macro F1 Comparison")
            fig = px.bar(results_df, x='Model', y='Macro F1-score', text_auto='.3f', color='Macro F1-score', color_continuous_scale='Teal')
            fig.update_layout(margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)
            
    with col2:
        with st.container(border=True):
            st.subheader("Confusion Matrix & Classification Report")
            st.info("Detailed metrics (Confusion Matrix and per-class reports) require the raw test set vectors, which are decoupled from this lightweight production deployment to minimize memory footprint. The aggregate results above represent the validated performance.")
            
        with st.container(border=True):
            st.subheader("Global Feature Importance")
            st.markdown("Top indicative words for select severity classes using SGDClassifier coefficients:")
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
                st.write("N/A for this model.")

def render_about():
    st.title("About BugAssist")
    
    with st.container(border=True):
        with st.expander("📌 Problem Statement", expanded=True):
            st.write("Software teams face high volumes of bug reports. Manually reading, assessing, and assigning severity to these bugs is a time-consuming bottleneck that delays critical fixes.")
            
        with st.expander("🏗 Architecture & Workflow"):
            st.write("Data Collection → Data Cleaning (NLP) → Stratified Sampling → TF-IDF Vectorization → SGD Classifier Training → Streamlit Deployment.")
            
        with st.expander("🛠 Technology Stack"):
            st.write("- **Frontend:** Streamlit, CSS, Plotly\n- **Backend/ML:** Python, Scikit-Learn, Pandas, NumPy\n- **Modeling:** TF-IDF, SGDClassifier")
            
        with st.expander("📊 Dataset Information"):
            st.write("Built on a curated sample of 40,000 real-world bug reports extracted from the open-source Eclipse project ecosystem.")
            
        with st.expander("🧠 Machine Learning Pipeline"):
            st.write("The pipeline leverages Term Frequency-Inverse Document Frequency (TF-IDF) limited to the top 5,000 vocab words, feeding into a Linear Support Vector Machine (optimized via SGDClassifier) equipped with log loss for probability calibration.")
            
        with st.expander("🚀 Future Scope"):
            st.write("- Integration with Jira / GitHub Issues API.\n- Replacing TF-IDF with Transformer models (BERT) for deep semantic understanding.\n- Adding developer assignment predictions.")
            
        with st.expander("👨‍💻 Developer Information"):
            st.write("**Name:** Abhijith Nair\n\n**Role:** Data Science Intern\n\n**Organization:** TechnoHacks\n\n**Year:** 2026\n\n**GitHub:** [Repository Placeholder](#)")

def render_footer():
    st.markdown("""
    <div class="footer">
        <strong>BugAssist v1.0</strong><br>
        Developed by Abhijith Nair <br>
        TechnoHacks Data Science Internship © 2026
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# Navigation Configuration
# ==============================================================================
if data_loaded:
    with st.sidebar:
        st.markdown("### 🐞 BugAssist")
        st.markdown("<p style='color:#64748B; font-size: 0.9em; margin-top:-10px;'>Intelligent Bug Triage Support Platform</p>", unsafe_allow_html=True)
        st.markdown("━━━━━━━━━━━━━━━━━━━━")

    pg = st.navigation({
        "Dashboard": [
            st.Page(render_dashboard, title="Dashboard", icon="🏠")
        ],
        "Analytics": [
            st.Page(render_dataset_overview, title="Dataset Overview", icon="📊"),
            st.Page(render_eda, title="Exploratory Data Analysis", icon="📈")
        ],
        "Machine Learning": [
            st.Page(render_prediction, title="Severity Prediction", icon="🤖"),
            st.Page(render_batch_prediction, title="Batch Prediction", icon="📑"),
            st.Page(render_model_evaluation, title="Model Evaluation", icon="📉")
        ],
        "Project Context": [
            st.Page(render_project_analytics, title="Project Analytics", icon="📁"),
            st.Page(render_about, title="About", icon="ℹ️")
        ]
    })
    
    pg.run()
    
    # Bottom of sidebar info
    with st.sidebar:
        st.markdown("━━━━━━━━━━━━━━━━━━━━")
        st.markdown("#### Project Summary")
        st.markdown("""
        • 40,000 Bug Reports  
        • 11 Projects  
        • 6 Severity Classes  
        • 4 Machine Learning Models  
        • TF-IDF + SGDClassifier  
        """)
        st.markdown("━━━━━━━━━━━━━━━━━━━━")
        st.markdown("""
        <div style="font-size: 0.85em; color: #64748B; margin-top: 10px;">
        <strong>Version 1.0</strong><br>
        Developed by Abhijith Nair<br>
        TechnoHacks Data Science Internship<br>
        2026
        </div>
        """, unsafe_allow_html=True)
        
    render_footer()
