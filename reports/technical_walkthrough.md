# BugAssist: Streamlit Application Technical Walkthrough

## 1. Overall Application Architecture

**Overall Purpose:**
BugAssist is an intelligent developer decision-support platform designed to streamline the bug triage process. It predicts the severity of bug reports using Natural Language Processing (NLP) and Machine Learning, while providing data-driven analytics on historical bug patterns.

**Navigation Structure:**
The application utilizes a multi-page architecture controlled by a single script (`app/app.py`). Navigation is handled via a vertical sidebar radio button component that dynamically updates the main application body state based on the user's selection, allowing for a seamless Single Page Application (SPA) experience.

**Project Folder Used by Streamlit:**
The application runs from the `app/` directory but dynamically resolves its root path using `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`. It securely accesses:
- `data/processed/cleaned_bug_data.csv`
- `models/best_model.pkl`
- `models/tfidf_vectorizer.pkl`
- `reports/results/model_comparison.csv`

**Overall UI Philosophy:**
The application aims for a clean, professional, data-centric layout. It prioritizes clarity over excessive styling, utilizing a wide layout structure (`layout="wide"`) to accommodate large dataframes and analytical charts without horizontal scrolling constraints.

**Theme Configuration:**
The application leverages Streamlit's default thematic engine. For static plotting, it globally configures Seaborn with a clean white grid theme (`sns.set_theme(style="whitegrid")`).

**Libraries Used for Visualization:**
- **Streamlit Native:** `st.bar_chart`, `st.dataframe`, `st.metric`.
- **Matplotlib & Seaborn:** Complex distributions, heatmaps, and probability bar charts.
- **WordCloud:** Generative text visualizations.

**How the Model is Loaded:**
The `best_model.pkl` (SGDClassifier) is deserialized via `joblib.load()`. To optimize performance and prevent memory leaks on re-renders, the loading function is decorated with `@st.cache_resource`, ensuring the model object is loaded into global memory only once per session.

**How the Vectorizer is Loaded:**
Similar to the model, the `tfidf_vectorizer.pkl` is loaded via `joblib` and cached in the same `@st.cache_resource` function, ensuring the vocabulary matrix is instantly available for real-time inference.

---

## 2. Sidebar

**Layout:**
The sidebar (`st.sidebar`) acts as a persistent vertical navigation pane on the left side of the viewport.

**Logo & Headings:**
- A simple text-based title: `🐛 BugAssist`.
- A subtitle markdown element: `**Intelligent Bug Triage Support Platform**`.

**Navigation:**
An `st.sidebar.radio` widget controls the page routing. The options include: Home, Dataset Overview, Exploratory Data Analysis, Severity Prediction, Project Analytics, Model Evaluation, and About.

**Footer:**
A horizontal divider (`---`) separates the navigation from a final `st.info` block crediting the project as a BTech CSE Capstone Project.

**Colors, Width, Icons, CSS:**
The sidebar uses default Streamlit styling. It dynamically inherits the underlying light or dark theme background color. The width is standard and collapsible via the Streamlit UI. No custom CSS is injected into the sidebar container.

---

## 3. Home Page

- **Headings:** An `st.title` ("Welcome to BugAssist 🚀") immediately establishes the application context. Markdown headers (`### The Problem`, `### Why Bug Triage is Difficult`, `### How BugAssist Helps`, etc.) structure the narrative flow.
- **Paragraphs:** Clean markdown text explains the manual triage bottleneck, the ambiguity of natural language bug reports, and how the ML pipeline mitigates this bias.
- **Metrics/Images/Charts/Cards:** The Home page avoids heavy metrics or charts, acting strictly as a landing page to guide user expectations.
- **Buttons:** No buttons are present; interaction relies on the sidebar.
- **Purpose:** To immediately explain the "Why" and "What" of the application before diving into the data, establishing the tool as decision support rather than a full automation replacement.

---

## 4. Dataset Overview Page

**Statistics & Metrics:**
Two rows of three `st.metric` widgets display high-level KPI cards:
1. Total Bug Reports
2. Number of Projects
3. Severity Classes
4. Dataset Shape
5. Vocabulary Size (TF-IDF)
6. Missing Values

**Visualizations & Tables:**
- **Available Fields:** Comma-separated list of column names.
- **Data Preview:** `st.dataframe` showing the first 10 rows for immediate structural context.
- **Severity Distribution:** A native `st.bar_chart` visualizes the extreme class imbalance directly from the `Severity Label` counts.

**Layout & Colors:**
Metrics use `st.columns(3)` for a grid layout. The colors rely strictly on default Streamlit metric styling (green/red deltas are not used since these are absolute numbers).

**User Interaction:**
Users can interact with the dataframe (sort, scroll, expand) and hover over the native bar chart to see exact counts.

---

## 5. Exploratory Data Analysis Page

1. **Bug Title Word Count Distribution (`sns.histplot`)**
   - **Displayed:** A histogram showing the length (in words) of bug summaries.
   - **Why it's useful:** Demonstrates that bug reports are inherently short (5-15 words), validating the need for TF-IDF feature extraction over deep document analysis.
   - **Library:** Seaborn (colored 'salmon').
   - **Columns Used:** `Short Description`.

2. **Overall WordCloud (`WordCloud` + `plt.imshow`)**
   - **Displayed:** A visual representation of the most frequent terms across the entire 40,000-row corpus.
   - **Why it's useful:** Identifies domain-specific terminology (e.g., 'error', 'exception', 'view').
   - **Library:** `wordcloud` library rendered via Matplotlib.

3. **WordClouds by Severity (Dynamic)**
   - **Displayed:** A WordCloud customized to a specific severity class selected via an `st.selectbox`.
   - **Why it's useful:** Proves that different severities utilize distinctly different vocabularies (e.g., 'crash' in critical vs. 'format' in minor).
   - **Library:** Streamlit for interaction; WordCloud/Matplotlib for rendering.

---

## 6. Severity Prediction Page

**Input Widgets & Validation:**
An `st.text_area` captures user input. A primary `st.button` triggers inference. Validation checks if the input is empty or just whitespace, returning an `st.warning` if so.

**Prediction Workflow:**
1. **Model Loading:** Fetched instantly from `@st.cache_resource`.
2. **Vectorization:** The raw text string is passed to `tfidf.transform()`, mapping the text to the exact 5,000-feature mathematical space used during training.
3. **Prediction:** The sparse matrix is passed to `model.predict()`, yielding the predicted class label.
4. **Probability Calculation:** `model.predict_proba()` generates an array of probabilities for all classes.
5. **Confidence & Recommendation:** The highest probability is extracted. A custom dictionary assigns background colors based on severity. A specific recommendation is yielded depending on whether the severity is high or low.

**Charts, Layout, and Colors:**
- **Severity Box:** A custom HTML/CSS `st.markdown` block creates a dynamic, color-coded container (Dark Red for Blocker, Orange for Major, etc.) to heavily emphasize the prediction.
- **Probability Chart:** A Seaborn `barplot` with a reduced `figsize=(8,2)` displays the horizontal distribution of probabilities across all classes.
- **Influential Words:** Extracts `model.coef_` to find the exact top mathematically influential words that matched the user's input.
- **Summary Table:** A clean markdown table encapsulates all metrics and recommendations into a final 'Card'.

---

## 7. Project Analytics Page

- **Project-wise Bug Distribution (`sns.barplot`):** Displays total bug volumes per software project. Useful for identifying which components are the most brittle or heavily utilized.
- **Severity Breakdown per Project (`pd.crosstab` stacked bar):** A stacked percentage bar chart comparing the top 5 projects. Useful for analyzing if certain projects systematically generate more critical bugs compared to others.
- **Interactions:** Static image rendering; no deep interactions exist.

---

## 8. Model Evaluation Page

- **Comparison Table:** An `st.dataframe` renders the `model_comparison.csv` with pandas `.style.highlight_max()` applied to visually pinpoint the winning model (SGDClassifier).
- **Feature Importance:** Utilizes `st.columns(3)` to dynamically iterate through the model's classes and output the top 10 influential words per class by sorting the underlying TF-IDF coefficient weights (`model.coef_`).
- **Performance Metrics:** Focuses purely on Macro F1-Score as the primary evaluation metric due to massive class imbalance.

---

## 9. About Page

Displays project metadata, including:
- **Developer details:** 2nd-year BTech student capstone project.
- **Dataset Context:** 40,000 row stratified sample.
- **Technologies Used:** Python, Pandas, Scikit-Learn, Streamlit.
- **Limitations & Future Scope:** Transparently discusses the difficulty of predicting severity solely from short text and outlines future plans like Transformer models and metadata integration.

---

## 10. Visual Design

- **Color Palette:** Defaults to Streamlit light/dark logic for text. Seaborn charts use professional palettes (`viridis`, `mako`, `salmon`). The prediction output uses custom explicit hex colors (reds, greens, oranges).
- **Fonts & Spacing:** Relies entirely on Streamlit's default sans-serif font stack. Component spacing utilizes default widget padding.
- **Margins & Layout:** Forced into `layout="wide"`, minimizing empty lateral space.
- **Responsiveness & Theme:** Inherently responsive for mobile/desktop. Supports dark mode naturally, though Matplotlib charts rendered with white backgrounds (`whitegrid`) clash visually if the user is in strict dark mode.
- **CSS Customization:** Almost zero global custom CSS is used, except for the inline `style=""` tags in the Prediction output box.

---

## 11. User Experience

**User Journey:**
The user is guided logically from establishing context (Home), to trusting the data (Overview/EDA), to interacting with the model (Prediction), to verifying performance (Evaluation).

**Strengths:**
- Extremely fast navigation due to efficient caching.
- Clean, uncluttered, and highly robust error handling.
- Excellent transparency regarding model probabilities and influential features.

**Weaknesses & "Default" Look:**
- Matplotlib visualizations break the UX flow due to rendering as static images rather than interactive DOM elements.
- The UI feels highly "default Streamlit." It lacks sophisticated modular cards, shadow depth, hovering states, and modern SaaS aesthetics.

---

## 12. Code Structure

- **Main Functionality:** Handled in a single linear script flow rather than complex module imports.
- **Helper Functions:** `@st.cache_data` and `@st.cache_resource` for I/O operations.
- **Model & Data Loading:** `os.path.join` absolute pathing safeguards against execution-directory errors.
- **Plot Generation:** Charts are created on the fly in `if selection == ...` blocks using Pyplot state machines (`fig, ax = plt.subplots()`) and passed to `st.pyplot()`.
- **Prediction Logic:** Kept entirely in the UI layer. Input is immediately processed, transformed, and displayed inside the conditional button block.

---

## 13. Brutally Honest Critique & Improvement Suggestions

While functional and robust, the application's UI remains tightly coupled to basic Streamlit constraints, leaving it looking like a data science prototype rather than a production SaaS tool.

**1. Layout & Cards (Modernization):**
- **Critique:** Elements float naked on the white background.
- **Suggestion:** Utilize Streamlit 1.30+ `st.container(border=True)` or custom HTML/CSS wrappers to encapsulate charts, metrics, and text into elevated 'Cards' with soft shadows and rounded corners (e.g., `box-shadow: 0 4px 6px rgba(0,0,0,0.1); border-radius: 12px`).

**2. Interactive Charts (Ditch Matplotlib):**
- **Critique:** `st.pyplot()` generates static PNGs. They do not have tooltips, cannot be zoomed, and clash with dark mode.
- **Suggestion:** Refactor all Seaborn/Matplotlib charts into **Plotly** (`st.plotly_chart`) or **Altair** (`st.altair_chart`). This enables rich tooltips, dynamic theme adaptation, and native interactivity.

**3. Navigation & Routing:**
- **Critique:** A massive `if/elif` block controlling a radio button sidebar is archaic.
- **Suggestion:** Migrate to Streamlit 1.36+ `st.navigation()` and `st.Page()` API to split the monolithic `app.py` into a `pages/` directory. This creates native browser routing (URLs per page) and drastically cleans up the codebase.

**4. Metrics & KPIs:**
- **Critique:** `st.metric` is functional but bland.
- **Suggestion:** Style metrics using custom CSS to add subtle background gradients, or use the `streamlit-extras` or `streamlit-shadcn-ui` components for beautiful, React-style metric cards.

**5. Typography & Color Palette:**
- **Critique:** Standard sans-serif is safe but unremarkable.
- **Suggestion:** Inject a custom Google Font (e.g., *Inter* or *Roboto*) via `st.markdown("<style>...</style>", unsafe_allow_html=True)`. Define a strict brand color palette in `.streamlit/config.toml` (Primary color, background color) to ensure all native widgets match the brand identically.

**6. User Interaction & Animations:**
- **Critique:** Transitions between pages are abrupt. Processing text relies on a generic spinner.
- **Suggestion:** Add Lottie animations via `streamlit-lottie` for empty states or loading screens (e.g., a magnifying glass inspecting a bug during the text analysis phase). 

By transitioning to interactive plotting (Plotly), native multi-page routing, and CSS-driven Card layouts, BugAssist can effortlessly shift from a "capstone project" aesthetic to a premium, enterprise-grade analytics dashboard.
