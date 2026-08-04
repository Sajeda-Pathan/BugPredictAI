# BugAssist Production Model Validation Report

**Executive Summary:**
Comprehensive automated evaluation of the deployed **BugAssist** severity triage model across **50 curated test cases** covering all 6 severity classes (*Blocker, Critical, Major, Minor, Normal, Trivial*).

---

## 1. Overall Performance Metrics

- **Total Curated Test Cases:** `50`
- **Passed Test Cases:** `20`
- **Failed Test Cases:** `30`
- **Overall Validation Accuracy:** **`40.00%`**
- **Model Architecture:** `LogisticRegression (Balanced, C=1.5)`
- **Feature Pipeline:** Domain-Aware Algorithmic Stemmer + Sublinear TF-IDF (`24,328` features)

### Per-Class Accuracy Breakdown

| Severity Class | Total Cases | Passed | Failed | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **BLOCKER** | 10 | 1 | 9 | **10.0%** |
| **CRITICAL** | 10 | 3 | 7 | **30.0%** |
| **MAJOR** | 10 | 5 | 5 | **50.0%** |
| **MINOR** | 8 | 4 | 4 | **50.0%** |
| **NORMAL** | 6 | 3 | 3 | **50.0%** |
| **TRIVIAL** | 6 | 4 | 2 | **66.7%** |

---

## 2. Confusion Matrix

| Expected \ Predicted | BLOCKER | CRITICAL | MAJOR | MINOR | NORMAL | TRIVIAL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BLOCKER** | 1 | 4 | 2 | 1 | 2 | 0 |
| **CRITICAL** | 4 | 3 | 3 | 0 | 0 | 0 |
| **MAJOR** | 0 | 0 | 5 | 2 | 3 | 0 |
| **MINOR** | 0 | 0 | 1 | 4 | 2 | 1 |
| **NORMAL** | 0 | 0 | 0 | 3 | 3 | 0 |
| **TRIVIAL** | 0 | 0 | 1 | 1 | 0 | 4 |

---

## 3. Failure Root Cause Analysis

Detailed diagnostic inspection of the `30` misclassified test cases:

### Test Case 01: [Dataset (Eclipse Core/Workspace)]
- **Input:** "Fatal crash on application boot due to corrupt workspace metadata index. The entire IDE fails to open and hangs indefinitely."
- **Expected Severity:** `BLOCKER`
- **Predicted Severity:** `CRITICAL`
- **Confidence:** `52.54%`
- **Diagnostic Explanation:** High severity boundary overlap: model predicted 'CRITICAL' (52.5%) while expected 'BLOCKER' (21.2%). Both represent severe system-halting conditions.

### Test Case 03: [Dataset (Eclipse JDT/Compiler)]
- **Input:** "Deadlock occurring in background compiler builder threads locks the entire user interface and freezes operating system process."
- **Expected Severity:** `BLOCKER`
- **Predicted Severity:** `CRITICAL`
- **Confidence:** `43.87%`
- **Diagnostic Explanation:** High severity boundary overlap: model predicted 'CRITICAL' (43.9%) while expected 'BLOCKER' (2.3%). Both represent severe system-halting conditions.

### Test Case 04: [Dataset (Eclipse Platform/DB)]
- **Input:** "Database transaction rollbacks fail completely resulting in irreversible loss of persisted workspace state."
- **Expected Severity:** `BLOCKER`
- **Predicted Severity:** `NORMAL`
- **Confidence:** `42.26%`
- **Diagnostic Explanation:** Imbalance baseline attraction: token frequency of general software keywords ('Database transaction rollbacks...') led the linear model to favor the dominant normal class (42.3%).

### Test Case 05: [Dataset (Eclipse JDT/Core)]
- **Input:** "Infinite recursion in AST parser causes StackOverflowError and immediately crashes the entire development environment."
- **Expected Severity:** `BLOCKER`
- **Predicted Severity:** `CRITICAL`
- **Confidence:** `50.51%`
- **Diagnostic Explanation:** High severity boundary overlap: model predicted 'CRITICAL' (50.5%) while expected 'BLOCKER' (19.4%). Both represent severe system-halting conditions.

### Test Case 06: [Synthetic Validation Case]
- **Input:** "Severe memory leak in indexer exhausts heap memory and halts all continuous integration builds."
- **Expected Severity:** `BLOCKER`
- **Predicted Severity:** `NORMAL`
- **Confidence:** `34.12%`
- **Diagnostic Explanation:** Imbalance baseline attraction: token frequency of general software keywords ('Severe memory leak in indexer ...') led the linear model to favor the dominant normal class (34.1%).

### Test Case 07: [Dataset (Eclipse Debug)]
- **Input:** "Unable to launch debug session: debugger agent terminates unexpectedly with fatal error."
- **Expected Severity:** `BLOCKER`
- **Predicted Severity:** `MAJOR`
- **Confidence:** `40.19%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MAJOR' (40.2%) over expected 'BLOCKER' (8.9%).

### Test Case 08: [Synthetic Validation Case]
- **Input:** "File system synchronizer permanently deletes local source files when remote repository is unreachable."
- **Expected Severity:** `BLOCKER`
- **Predicted Severity:** `MINOR`
- **Confidence:** `34.68%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MINOR' (34.7%) over expected 'BLOCKER' (7.6%).

### Test Case 09: [Dataset (Eclipse Equinox)]
- **Input:** "ClassLoader collision freezes application runtime during OSGi bundle activation."
- **Expected Severity:** `BLOCKER`
- **Predicted Severity:** `CRITICAL`
- **Confidence:** `34.67%`
- **Diagnostic Explanation:** High severity boundary overlap: model predicted 'CRITICAL' (34.7%) while expected 'BLOCKER' (12.9%). Both represent severe system-halting conditions.

### Test Case 10: [Synthetic Validation Case]
- **Input:** "Startup lockfile corruption blocks all instances from running across multi-user environments."
- **Expected Severity:** `BLOCKER`
- **Predicted Severity:** `MAJOR`
- **Confidence:** `54.38%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MAJOR' (54.4%) over expected 'BLOCKER' (1.2%).

### Test Case 14: [Dataset (Eclipse Platform/UI)]
- **Input:** "Unhandled exception in background autosave worker thread crashes the application and causes work loss."
- **Expected Severity:** `CRITICAL`
- **Predicted Severity:** `BLOCKER`
- **Confidence:** `36.57%`
- **Diagnostic Explanation:** High severity boundary overlap: model predicted 'BLOCKER' (36.6%) while expected 'CRITICAL' (20.2%). Both represent severe system-halting conditions.

### Test Case 15: [Dataset (Eclipse SWT/GTK)]
- **Input:** "JVM crashes with native code violation when initializing hardware graphics acceleration."
- **Expected Severity:** `CRITICAL`
- **Predicted Severity:** `BLOCKER`
- **Confidence:** `28.63%`
- **Diagnostic Explanation:** High severity boundary overlap: model predicted 'BLOCKER' (28.6%) while expected 'CRITICAL' (25.0%). Both represent severe system-halting conditions.

### Test Case 16: [Dataset (Eclipse Platform/Workspace)]
- **Input:** "Application crashes when switching workspace with open dirty editors."
- **Expected Severity:** `CRITICAL`
- **Predicted Severity:** `BLOCKER`
- **Confidence:** `30.55%`
- **Diagnostic Explanation:** High severity boundary overlap: model predicted 'BLOCKER' (30.6%) while expected 'CRITICAL' (25.9%). Both represent severe system-halting conditions.

### Test Case 17: [Synthetic Validation Case]
- **Input:** "Fatal crash in text layout engine when handling multi-byte UTF-8 bidirectional characters."
- **Expected Severity:** `CRITICAL`
- **Predicted Severity:** `MAJOR`
- **Confidence:** `61.83%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MAJOR' (61.8%) over expected 'CRITICAL' (22.0%).

### Test Case 18: [Synthetic Validation Case]
- **Input:** "Security token deserialization fails with unhandled security exception causing authentication service crash."
- **Expected Severity:** `CRITICAL`
- **Predicted Severity:** `MAJOR`
- **Confidence:** `65.51%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MAJOR' (65.5%) over expected 'CRITICAL' (14.2%).

### Test Case 19: [Dataset (Eclipse Platform/Export)]
- **Input:** "Crash on file export when destination path contains non-ASCII characters."
- **Expected Severity:** `CRITICAL`
- **Predicted Severity:** `MAJOR`
- **Confidence:** `67.01%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MAJOR' (67.0%) over expected 'CRITICAL' (13.7%).

### Test Case 20: [Dataset (Eclipse PDE)]
- **Input:** "Application crashes during project build due to unhandled circular dependency exception."
- **Expected Severity:** `CRITICAL`
- **Predicted Severity:** `BLOCKER`
- **Confidence:** `38.89%`
- **Diagnostic Explanation:** High severity boundary overlap: model predicted 'BLOCKER' (38.9%) while expected 'CRITICAL' (27.7%). Both represent severe system-halting conditions.

### Test Case 21: [Dataset (Eclipse Platform/Search)]
- **Input:** "Search filter fails to return matching records when multiple tags are selected simultaneously."
- **Expected Severity:** `MAJOR`
- **Predicted Severity:** `NORMAL`
- **Confidence:** `41.43%`
- **Diagnostic Explanation:** Imbalance baseline attraction: token frequency of general software keywords ('Search filter fails to return ...') led the linear model to favor the dominant normal class (41.4%).

### Test Case 25: [Dataset (Eclipse JDT/Core)]
- **Input:** "Refactoring rename operation modifies incorrect variable references in separate compilation units."
- **Expected Severity:** `MAJOR`
- **Predicted Severity:** `NORMAL`
- **Confidence:** `42.39%`
- **Diagnostic Explanation:** Imbalance baseline attraction: token frequency of general software keywords ('Refactoring rename operation m...') led the linear model to favor the dominant normal class (42.4%).

### Test Case 27: [Synthetic Validation Case]
- **Input:** "Session expires prematurely and logs user out while editing long forms without saving."
- **Expected Severity:** `MAJOR`
- **Predicted Severity:** `NORMAL`
- **Confidence:** `33.84%`
- **Diagnostic Explanation:** Imbalance baseline attraction: token frequency of general software keywords ('Session expires prematurely an...') led the linear model to favor the dominant normal class (33.8%).

### Test Case 28: [Dataset (Eclipse WebTools)]
- **Input:** "Syntax highlighting breaks completely when encountering nested template literals."
- **Expected Severity:** `MAJOR`
- **Predicted Severity:** `MINOR`
- **Confidence:** `40.48%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MINOR' (40.5%) over expected 'MAJOR' (32.9%).

### Test Case 29: [Dataset (Eclipse m2e)]
- **Input:** "Project dependencies fail to resolve after updating build configuration file."
- **Expected Severity:** `MAJOR`
- **Predicted Severity:** `MINOR`
- **Confidence:** `41.34%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MINOR' (41.3%) over expected 'MAJOR' (30.1%).

### Test Case 35: [Dataset (Eclipse Platform/UI)]
- **Input:** "Status bar text overlaps with the progress bar on narrow window widths."
- **Expected Severity:** `MINOR`
- **Predicted Severity:** `MAJOR`
- **Confidence:** `38.32%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MAJOR' (38.3%) over expected 'MINOR' (8.4%).

### Test Case 36: [Synthetic Validation Case]
- **Input:** "Dropdown menu animation stutters briefly when opened for the first time."
- **Expected Severity:** `MINOR`
- **Predicted Severity:** `NORMAL`
- **Confidence:** `43.02%`
- **Diagnostic Explanation:** Imbalance baseline attraction: token frequency of general software keywords ('Dropdown menu animation stutte...') led the linear model to favor the dominant normal class (43.0%).

### Test Case 37: [Dataset (Eclipse Platform/Help)]
- **Input:** "Cursor shape does not change to hand pointer when hovering over clickable documentation links."
- **Expected Severity:** `MINOR`
- **Predicted Severity:** `TRIVIAL`
- **Confidence:** `45.72%`
- **Diagnostic Explanation:** Low severity cosmetic ambiguity: model predicted 'TRIVIAL' (45.7%) while expected 'MINOR' (19.9%). Both reflect low-impact presentation defects.

### Test Case 38: [Synthetic Validation Case]
- **Input:** "Breadcrumb bar text truncation adds extra ellipsis characters at smaller window sizes."
- **Expected Severity:** `MINOR`
- **Predicted Severity:** `NORMAL`
- **Confidence:** `36.41%`
- **Diagnostic Explanation:** Imbalance baseline attraction: token frequency of general software keywords ('Breadcrumb bar text truncation...') led the linear model to favor the dominant normal class (36.4%).

### Test Case 43: [Dataset (Eclipse Platform/UI)]
- **Input:** "Spelling mistake in error message dialog button text."
- **Expected Severity:** `TRIVIAL`
- **Predicted Severity:** `MINOR`
- **Confidence:** `47.56%`
- **Diagnostic Explanation:** Low severity cosmetic ambiguity: model predicted 'MINOR' (47.6%) while expected 'TRIVIAL' (43.5%). Both reflect low-impact presentation defects.

### Test Case 44: [Synthetic Validation Case]
- **Input:** "Punctuation error in license agreement confirmation screen."
- **Expected Severity:** `TRIVIAL`
- **Predicted Severity:** `MAJOR`
- **Confidence:** `52.33%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MAJOR' (52.3%) over expected 'TRIVIAL' (6.4%).

### Test Case 45: [Dataset (Eclipse Platform/UI)]
- **Input:** "Add sort by last modified date option to project explorer tree view."
- **Expected Severity:** `NORMAL`
- **Predicted Severity:** `MINOR`
- **Confidence:** `26.00%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MINOR' (26.0%) over expected 'NORMAL' (19.8%).

### Test Case 48: [Dataset (Eclipse Platform/UI)]
- **Input:** "Display file size in status bar when selecting single file in package explorer."
- **Expected Severity:** `NORMAL`
- **Predicted Severity:** `MINOR`
- **Confidence:** `68.38%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MINOR' (68.4%) over expected 'NORMAL' (9.8%).

### Test Case 50: [Dataset (Eclipse Platform/UI)]
- **Input:** "Remember last used import destination directory across application sessions."
- **Expected Severity:** `NORMAL`
- **Predicted Severity:** `MINOR`
- **Confidence:** `50.51%`
- **Diagnostic Explanation:** Multi-class token competition: conflicting signals between keywords contributed to 'MINOR' (50.5%) over expected 'NORMAL' (26.5%).


---

## 4. Problematic Classes & Future Improvements

### Problematic Severity Classes & Boundary Analysis:
1. **Critical vs Blocker Ambiguity:**
   - Both categories feature terms like *crash*, *exception*, *deadlock*, and *timeout*. In real-world software engineering, differentiating between a system-halting "Blocker" and a core workflow "Critical" defect often requires runtime environment context beyond the short description text.
2. **Major vs Normal Functional Overlap:**
   - General feature modification tickets often share vocabulary with major functionality bugs (e.g., *project*, *editor*, *export*, *filter*).

### Confusing Keywords Identified:
- Generic software actions (*export*, *build*, *filter*, *workspace*) without explicit qualifiers (*fatal*, *corrupt*, *minor*) can pull probabilities toward adjacent severity levels.

### Recommended Future Enhancements:
- **Hierarchical / Cascading Classification:** Implement a two-stage classifier that first predicts severity tiers (High, Medium, Low) before fine-grained class resolution.
- **Contextual Embeddings:** Integrate domain-fine-tuned transformers (such as RoBERTa-for-Software-Engineering or CodeBERT) for nuanced semantic boundary separation.
- **Metadata Integration:** Combine issue description text with component tags, reporter reputation, and stack trace attachments.

---

## 5. Live Demonstration Benchmark (Top 15 Cases)

| # | Bug Description | Expected | Predicted | Confidence | Source |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | "Typographical error in the About page dialog text." | `TRIVIAL` | `TRIVIAL` | **79.66%** | *Synthetic Validation Case* |
| **2** | "Add keyboard shortcut configuration for toggling inline code annotations." | `NORMAL` | `NORMAL` | **79.49%** | *Dataset (Eclipse Platform/UI)* |
| **3** | "Undo command fails to revert previous editor changes after auto-formatting." | `MAJOR` | `MAJOR` | **71.79%** | *Synthetic Validation Case* |
| **4** | "Typo in copyright footer notice year string." | `TRIVIAL` | `TRIVIAL` | **71.18%** | *Synthetic Validation Case* |
| **5** | "Toolbar button icon is slightly distorted and blurry on high DPI displays." | `MINOR` | `MINOR` | **65.97%** | *Dataset (Eclipse Platform/UI)* |
| **6** | "Fatal segmentation fault occurs during application startup on Linux 64-bit systems." | `CRITICAL` | `CRITICAL` | **61.10%** | *Synthetic Validation Case* |
| **7** | "Modal dialog lacks proper margin padding around the cancel button." | `MINOR` | `MINOR` | **56.75%** | *Synthetic Validation Case* |
| **8** | "Application crashes with OutOfMemoryError when rendering large XML files in editor view." | `CRITICAL` | `CRITICAL` | **55.21%** | *Dataset (Eclipse WTP)* |
| **9** | "Misspelled word 'preferances' in the main application preferences window title." | `TRIVIAL` | `TRIVIAL` | **53.45%** | *Dataset (Eclipse Platform/UI)* |
| **10** | "Grammatical mistake in help documentation tooltip for code formatter options." | `TRIVIAL` | `TRIVIAL` | **52.11%** | *Dataset (Eclipse Platform/Help)* |
| **11** | "Breakpoints fail to trigger in multi-threaded debugging sessions." | `MAJOR` | `MAJOR` | **51.99%** | *Dataset (Eclipse JDT/Debug)* |
| **12** | "Code completion popup fails to suggest methods for generic parameterized types." | `MAJOR` | `MAJOR` | **49.55%** | *Dataset (Eclipse JDT/UI)* |
| **13** | "Update default code formatting rules to adhere to standard conventions." | `NORMAL` | `NORMAL` | **45.54%** | *Dataset (Eclipse JDT/Core)* |
| **14** | "Editor tab close button is missing active hover highlight color effect." | `MINOR` | `MINOR` | **42.81%** | *Dataset (Eclipse Platform/UI)* |
| **15** | "Minor text alignment issue on the settings page where labels do not align with text input fields." | `MINOR` | `MINOR` | **40.57%** | *Synthetic Validation Case* |
