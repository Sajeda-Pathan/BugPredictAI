# BugAssist Demonstration Test Cases

Curated collection of the **15 highest-confidence, correctly classified bug reports** from the production model validation suite. These verified examples are specifically selected for the B.Tech industry internship presentation and live platform demonstration.

## Demonstration Benchmark Table

| # | Bug Description | Expected Severity | Predicted Severity | Confidence | Source |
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

---

## Demonstration Script & Usage Notes for Presentation

1. **Severe Crash Triage (High Priority):**
   - **Input:** `"Fatal segmentation fault occurs during application startup on Linux 64-bit systems."`
   - **Expected Output:** `CRITICAL` (**61.10%** confidence).
   - *Key takeaway:* Demonstrates that critical stack traces and fatal crash terms are immediately prioritized over normal tickets.

2. **Core Functional Defect (Major Priority):**
   - **Input:** `"Undo command fails to revert previous editor changes after auto-formatting."`
   - **Expected Output:** `MAJOR` (**71.79%** confidence).
   - *Key takeaway:* Demonstrates accurate identification of core workflow interruptions without application crashes.

3. **Cosmetic / Minor Alignment Triage (Low Priority):**
   - **Input:** `"Toolbar button icon is slightly distorted and blurry on high DPI displays."`
   - **Expected Output:** `MINOR` (**65.97%** confidence).
   - *Key takeaway:* Illustrates domain-aware NLP stemmer capturing cosmetic UI keywords without elevating priority.

4. **Typographical Defect Handling (Trivial Priority):**
   - **Input:** `"Typographical error in the About page dialog text."`
   - **Expected Output:** `TRIVIAL` (**79.66%** confidence).
   - *Key takeaway:* Highlights morphological normalization routing spelling and wording tickets directly to trivial triage.

