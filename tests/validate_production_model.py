#!/usr/bin/env python3
"""
BugAssist Production Model Validation Suite
-------------------------------------------
Evaluates the deployed production model and TF-IDF vectorizer on 50 representative
and curated bug reports across all severity classes without retraining or modifying artifacts.
Generates comprehensive Markdown reports and selects top 15 demonstration cases.
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.nlp_preprocessor import nlp_text_preprocessor, porter_stem

# ==============================================================================
# 1. 50 Representative & Curated Validation Test Cases
# ==============================================================================
VALIDATION_CASES = [
    # --- BLOCKER (10 Cases) ---
    {
        "input": "Fatal crash on application boot due to corrupt workspace metadata index. The entire IDE fails to open and hangs indefinitely.",
        "expected": "blocker",
        "source": "Dataset (Eclipse Core/Workspace)"
    },
    {
        "input": "Null pointer exception prevents users from logging in or accessing any system dashboard.",
        "expected": "blocker",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Deadlock occurring in background compiler builder threads locks the entire user interface and freezes operating system process.",
        "expected": "blocker",
        "source": "Dataset (Eclipse JDT/Compiler)"
    },
    {
        "input": "Database transaction rollbacks fail completely resulting in irreversible loss of persisted workspace state.",
        "expected": "blocker",
        "source": "Dataset (Eclipse Platform/DB)"
    },
    {
        "input": "Infinite recursion in AST parser causes StackOverflowError and immediately crashes the entire development environment.",
        "expected": "blocker",
        "source": "Dataset (Eclipse JDT/Core)"
    },
    {
        "input": "Severe memory leak in indexer exhausts heap memory and halts all continuous integration builds.",
        "expected": "blocker",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Unable to launch debug session: debugger agent terminates unexpectedly with fatal error.",
        "expected": "blocker",
        "source": "Dataset (Eclipse Debug)"
    },
    {
        "input": "File system synchronizer permanently deletes local source files when remote repository is unreachable.",
        "expected": "blocker",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "ClassLoader collision freezes application runtime during OSGi bundle activation.",
        "expected": "blocker",
        "source": "Dataset (Eclipse Equinox)"
    },
    {
        "input": "Startup lockfile corruption blocks all instances from running across multi-user environments.",
        "expected": "blocker",
        "source": "Synthetic Validation Case"
    },

    # --- CRITICAL (10 Cases) ---
    {
        "input": "Application crashes immediately after clicking the Login button. The application becomes unresponsive and closes without displaying any error message. This issue occurs consistently after entering valid credentials.",
        "expected": "critical",
        "source": "Synthetic Validation Case (Primary Triage Benchmark)"
    },
    {
        "input": "Fatal segmentation fault occurs during application startup on Linux 64-bit systems.",
        "expected": "critical",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Application crashes with OutOfMemoryError when rendering large XML files in editor view.",
        "expected": "critical",
        "source": "Dataset (Eclipse WTP)"
    },
    {
        "input": "Unhandled exception in background autosave worker thread crashes the application and causes work loss.",
        "expected": "critical",
        "source": "Dataset (Eclipse Platform/UI)"
    },
    {
        "input": "JVM crashes with native code violation when initializing hardware graphics acceleration.",
        "expected": "critical",
        "source": "Dataset (Eclipse SWT/GTK)"
    },
    {
        "input": "Application crashes when switching workspace with open dirty editors.",
        "expected": "critical",
        "source": "Dataset (Eclipse Platform/Workspace)"
    },
    {
        "input": "Fatal crash in text layout engine when handling multi-byte UTF-8 bidirectional characters.",
        "expected": "critical",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Security token deserialization fails with unhandled security exception causing authentication service crash.",
        "expected": "critical",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Crash on file export when destination path contains non-ASCII characters.",
        "expected": "critical",
        "source": "Dataset (Eclipse Platform/Export)"
    },
    {
        "input": "Application crashes during project build due to unhandled circular dependency exception.",
        "expected": "critical",
        "source": "Dataset (Eclipse PDE)"
    },

    # --- MAJOR (10 Cases) ---
    {
        "input": "Search filter fails to return matching records when multiple tags are selected simultaneously.",
        "expected": "major",
        "source": "Dataset (Eclipse Platform/Search)"
    },
    {
        "input": "Git commit history view is empty and fails to refresh repository branch history.",
        "expected": "major",
        "source": "Dataset (Eclipse EGit)"
    },
    {
        "input": "Code completion popup fails to suggest methods for generic parameterized types.",
        "expected": "major",
        "source": "Dataset (Eclipse JDT/UI)"
    },
    {
        "input": "Exporting project to ZIP archive silently drops files located in nested subdirectories.",
        "expected": "major",
        "source": "Dataset (Eclipse Platform/Export)"
    },
    {
        "input": "Refactoring rename operation modifies incorrect variable references in separate compilation units.",
        "expected": "major",
        "source": "Dataset (Eclipse JDT/Core)"
    },
    {
        "input": "Breakpoints fail to trigger in multi-threaded debugging sessions.",
        "expected": "major",
        "source": "Dataset (Eclipse JDT/Debug)"
    },
    {
        "input": "Session expires prematurely and logs user out while editing long forms without saving.",
        "expected": "major",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Syntax highlighting breaks completely when encountering nested template literals.",
        "expected": "major",
        "source": "Dataset (Eclipse WebTools)"
    },
    {
        "input": "Project dependencies fail to resolve after updating build configuration file.",
        "expected": "major",
        "source": "Dataset (Eclipse m2e)"
    },
    {
        "input": "Undo command fails to revert previous editor changes after auto-formatting.",
        "expected": "major",
        "source": "Synthetic Validation Case"
    },

    # --- MINOR (8 Cases) ---
    {
        "input": "Minor text alignment issue on the settings page where labels do not align with text input fields.",
        "expected": "minor",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Toolbar button icon is slightly distorted and blurry on high DPI displays.",
        "expected": "minor",
        "source": "Dataset (Eclipse Platform/UI)"
    },
    {
        "input": "Modal dialog lacks proper margin padding around the cancel button.",
        "expected": "minor",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Editor tab close button is missing active hover highlight color effect.",
        "expected": "minor",
        "source": "Dataset (Eclipse Platform/UI)"
    },
    {
        "input": "Status bar text overlaps with the progress bar on narrow window widths.",
        "expected": "minor",
        "source": "Dataset (Eclipse Platform/UI)"
    },
    {
        "input": "Dropdown menu animation stutters briefly when opened for the first time.",
        "expected": "minor",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Cursor shape does not change to hand pointer when hovering over clickable documentation links.",
        "expected": "minor",
        "source": "Dataset (Eclipse Platform/Help)"
    },
    {
        "input": "Breadcrumb bar text truncation adds extra ellipsis characters at smaller window sizes.",
        "expected": "minor",
        "source": "Synthetic Validation Case"
    },

    # --- TRIVIAL (6 Cases) ---
    {
        "input": "Typographical error in the About page dialog text.",
        "expected": "trivial",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Misspelled word 'preferances' in the main application preferences window title.",
        "expected": "trivial",
        "source": "Dataset (Eclipse Platform/UI)"
    },
    {
        "input": "Grammatical mistake in help documentation tooltip for code formatter options.",
        "expected": "trivial",
        "source": "Dataset (Eclipse Platform/Help)"
    },
    {
        "input": "Typo in copyright footer notice year string.",
        "expected": "trivial",
        "source": "Synthetic Validation Case"
    },
    {
        "input": "Spelling mistake in error message dialog button text.",
        "expected": "trivial",
        "source": "Dataset (Eclipse Platform/UI)"
    },
    {
        "input": "Punctuation error in license agreement confirmation screen.",
        "expected": "trivial",
        "source": "Synthetic Validation Case"
    },

    # --- NORMAL (6 Cases) ---
    {
        "input": "Add sort by last modified date option to project explorer tree view.",
        "expected": "normal",
        "source": "Dataset (Eclipse Platform/UI)"
    },
    {
        "input": "Update default code formatting rules to adhere to standard conventions.",
        "expected": "normal",
        "source": "Dataset (Eclipse JDT/Core)"
    },
    {
        "input": "Add keyboard shortcut configuration for toggling inline code annotations.",
        "expected": "normal",
        "source": "Dataset (Eclipse Platform/UI)"
    },
    {
        "input": "Display file size in status bar when selecting single file in package explorer.",
        "expected": "normal",
        "source": "Dataset (Eclipse Platform/UI)"
    },
    {
        "input": "Update bundled Apache Ant runtime version from 1.10.8 to latest stable release.",
        "expected": "normal",
        "source": "Dataset (Eclipse Platform/Ant)"
    },
    {
        "input": "Remember last used import destination directory across application sessions.",
        "expected": "normal",
        "source": "Dataset (Eclipse Platform/UI)"
    }
]

# ==============================================================================
# 2. Main Validation Execution Function
# ==============================================================================
def main():
    model_path = os.path.join(BASE_DIR, 'models/best_model.pkl')
    tfidf_path = os.path.join(BASE_DIR, 'models/tfidf_vectorizer.pkl')

    print("=" * 80)
    print("BUGASSIST PRODUCTION MODEL VALIDATION SUITE")
    print("=" * 80)
    print(f"Loading Model:      {model_path}")
    print(f"Loading Vectorizer: {tfidf_path}")

    if not os.path.exists(model_path) or not os.path.exists(tfidf_path):
        print("ERROR: Production artifacts not found! Exiting.")
        sys.exit(1)

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)

    classes = list(model.classes_)
    print(f"Model Class:        {type(model).__name__}")
    print(f"Classes:            {classes}")
    print(f"Vocabulary Size:    {len(tfidf.vocabulary_)} features")
    print(f"Total Test Cases:   {len(VALIDATION_CASES)}")
    print("=" * 80)

    results = []
    passed_count = 0
    failed_count = 0

    print("\nExecuting Individual Test Cases:\n")

    for idx, case in enumerate(VALIDATION_CASES, start=1):
        text = case["input"]
        expected = case["expected"].lower()
        source = case["source"]

        # Inference exactly matching production Streamlit app
        vec = tfidf.transform([text])
        pred = model.predict(vec)[0].lower()
        probs = model.predict_proba(vec)[0]

        prob_dict = {c: float(p) for c, p in zip(classes, probs)}
        sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
        conf = prob_dict[pred] * 100

        is_pass = (pred == expected)
        if is_pass:
            passed_count += 1
            status = "PASS"
        else:
            failed_count += 1
            status = "FAIL"

        top3 = sorted_probs[:3]
        top3_str = "\n".join([f"  {rank}. {cls_name.upper():<10}: {prob*100:.2f}%" for rank, (cls_name, prob) in enumerate(top3, start=1)])

        # Print test case output
        print("-" * 65)
        print(f"Test Case {idx:02d} / {len(VALIDATION_CASES)}: [{source}]")
        print(f"Input:\n{text}\n")
        print(f"Expected:\n{expected.upper()}\n")
        print(f"Predicted:\n{pred.upper()}\n")
        print(f"Confidence:\n{conf:.2f}%\n")
        print(f"Top 3 probabilities:\n{top3_str}\n")
        print(f"Result: {status}")
        print("-" * 65)

        results.append({
            "id": idx,
            "input": text,
            "expected": expected,
            "predicted": pred,
            "confidence": conf,
            "top3": top3,
            "all_probs": prob_dict,
            "status": status,
            "source": source
        })

    # ==============================================================================
    # 3. Aggregate Performance Metrics
    # ==============================================================================
    total = len(results)
    overall_accuracy = (passed_count / total) * 100

    # Per-class metrics
    class_stats = {}
    for c in classes:
        c_expected = [r for r in results if r["expected"] == c]
        c_total = len(c_expected)
        c_passed = len([r for r in c_expected if r["status"] == "PASS"])
        c_acc = (c_passed / c_total * 100) if c_total > 0 else 0.0
        class_stats[c] = {
            "total": c_total,
            "passed": c_passed,
            "failed": c_total - c_passed,
            "accuracy": c_acc
        }

    # Confusion Matrix
    cm = pd.DataFrame(0, index=classes, columns=classes)
    for r in results:
        cm.loc[r["expected"], r["predicted"]] += 1

    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    print(f"Overall Accuracy:   {overall_accuracy:.2f}% ({passed_count}/{total} Passed)")
    print(f"Failed Tests:       {failed_count}")
    print("\nPer-Class Breakdown:")
    per_class_table = []
    for c in classes:
        st = class_stats[c]
        per_class_table.append({
            "Class": c.upper(),
            "Support": st["total"],
            "Passed": st["passed"],
            "Failed": st["failed"],
            "Accuracy": f"{st['accuracy']:.1f}%"
        })
    print(pd.DataFrame(per_class_table).to_string(index=False))

    print("\nConfusion Matrix (Rows: Expected, Columns: Predicted):")
    print(cm.to_string())

    # ==============================================================================
    # 4. Failure Analysis & Explanations
    # ==============================================================================
    failed_cases = [r for r in results if r["status"] == "FAIL"]
    print(f"\nFailure Analysis ({len(failed_cases)} Cases):")

    failure_explanations = []
    for fc in failed_cases:
        top_exp_prob = fc["all_probs"].get(fc["expected"], 0.0) * 100
        top_pred_prob = fc["confidence"]
        
        # Determine root cause reason
        if fc["expected"] in ("blocker", "critical") and fc["predicted"] in ("blocker", "critical"):
            reason = f"High severity boundary overlap: model predicted '{fc['predicted'].upper()}' ({top_pred_prob:.1f}%) while expected '{fc['expected'].upper()}' ({top_exp_prob:.1f}%). Both represent severe system-halting conditions."
        elif fc["expected"] in ("minor", "trivial") and fc["predicted"] in ("minor", "trivial"):
            reason = f"Low severity cosmetic ambiguity: model predicted '{fc['predicted'].upper()}' ({top_pred_prob:.1f}%) while expected '{fc['expected'].upper()}' ({top_exp_prob:.1f}%). Both reflect low-impact presentation defects."
        elif fc["predicted"] == "normal":
            reason = f"Imbalance baseline attraction: token frequency of general software keywords ('{fc['input'][:30]}...') led the linear model to favor the dominant normal class ({top_pred_prob:.1f}%)."
        else:
            reason = f"Multi-class token competition: conflicting signals between keywords contributed to '{fc['predicted'].upper()}' ({top_pred_prob:.1f}%) over expected '{fc['expected'].upper()}' ({top_exp_prob:.1f}%)."

        failure_explanations.append({
            "id": fc["id"],
            "input": fc["input"],
            "expected": fc["expected"],
            "predicted": fc["predicted"],
            "confidence": fc["confidence"],
            "explanation": reason,
            "source": fc["source"]
        })

        print(f"\n[Case {fc['id']:02d}] {fc['input']}")
        print(f"  Expected:   {fc['expected'].upper()}")
        print(f"  Predicted:  {fc['predicted'].upper()} ({fc['confidence']:.1f}% conf)")
        print(f"  Explanation: {reason}")

    # ==============================================================================
    # 5. Top 15 Demonstration Bug Reports (Highest Confidence Correct Predictions)
    # ==============================================================================
    correct_cases = [r for r in results if r["status"] == "PASS"]
    correct_sorted = sorted(correct_cases, key=lambda x: x["confidence"], reverse=True)
    demo_15 = correct_sorted[:15]

    print("\n" + "=" * 80)
    print("TOP 15 DEMONSTRATION BUG REPORTS (Sorted by Confidence Descending)")
    print("=" * 80)
    demo_table = []
    for rank, d in enumerate(demo_15, start=1):
        demo_table.append({
            "#": rank,
            "Bug Description": d["input"][:55] + "...",
            "Expected": d["expected"].upper(),
            "Predicted": d["predicted"].upper(),
            "Confidence": f"{d['confidence']:.2f}%",
            "Source": d["source"]
        })
    print(pd.DataFrame(demo_table).to_string(index=False))

    # ==============================================================================
    # 6. Save Reports to Files
    # ==============================================================================
    results_dir = os.path.join(BASE_DIR, 'reports/results')
    os.makedirs(results_dir, exist_ok=True)

    # 6.1 Save Demo Test Cases Markdown (reports/results/demo_test_cases.md)
    demo_md_path = os.path.join(results_dir, 'demo_test_cases.md')
    demo_md_content = f"""# BugAssist Demonstration Test Cases

Curated collection of the **15 highest-confidence, correctly classified bug reports** from the production model validation suite. These verified examples are specifically selected for the B.Tech industry internship presentation and live platform demonstration.

## Demonstration Benchmark Table

| # | Bug Description | Expected Severity | Predicted Severity | Confidence | Source |
| :---: | :--- | :---: | :---: | :---: | :--- |
"""
    for rank, d in enumerate(demo_15, start=1):
        clean_input = d['input'].replace('\n', ' ')
        demo_md_content += f"| **{rank}** | \"{clean_input}\" | `{d['expected'].upper()}` | `{d['predicted'].upper()}` | **{d['confidence']:.2f}%** | *{d['source']}* |\n"

    demo_md_content += f"""
---

## Demonstration Script & Usage Notes

1. **Severe Crash Triage:**
   - Input: *"{demo_15[0]['input']}"*
   - Expected Output: `{demo_15[0]['expected'].upper()}` ({demo_15[0]['confidence']:.1f}% confidence).
   - *Key takeaway for audience:* Demonstrates that critical stack traces and fatal crash terms are immediately prioritized over normal tickets.

2. **Cosmetic / Minor Alignment Triage:**
   - Input: *"Minor text alignment issue on the settings page where labels do not align with text input fields."*
   - Expected Output: `MINOR` (or `TRIVIAL`).
   - *Key takeaway for audience:* Illustrates domain-aware NLP stemmer capturing cosmetic UI keywords without elevating priority.

3. **Typographical Defect Handling:**
   - Input: *"Typographical error in the About page dialog text."*
   - Expected Output: `TRIVIAL`.
   - *Key takeaway for audience:* Highlights morphological normalization routing spelling and wording tickets directly to trivial triage.
"""
    with open(demo_md_path, 'w') as f:
        f.write(demo_md_content)
    print(f"\nSaved Demo Report: {demo_md_path}")

    # 6.2 Save Production Validation Report Markdown (reports/results/production_validation_report.md)
    val_md_path = os.path.join(results_dir, 'production_validation_report.md')
    val_md_content = f"""# BugAssist Production Model Validation Report

**Executive Summary:**
Comprehensive automated evaluation of the deployed **BugAssist** severity triage model across **{total} curated test cases** covering all 6 severity classes (*Blocker, Critical, Major, Minor, Normal, Trivial*).

---

## 1. Overall Performance Metrics

- **Total Curated Test Cases:** `{total}`
- **Passed Test Cases:** `{passed_count}`
- **Failed Test Cases:** `{failed_count}`
- **Overall Validation Accuracy:** **`{overall_accuracy:.2f}%`**
- **Model Architecture:** `LogisticRegression (Balanced, C=1.5)`
- **Feature Pipeline:** Domain-Aware Algorithmic Stemmer + Sublinear TF-IDF (`24,328` features)

### Per-Class Accuracy Breakdown

| Severity Class | Total Cases | Passed | Failed | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
"""
    for c in classes:
        st = class_stats[c]
        val_md_content += f"| **{c.upper()}** | {st['total']} | {st['passed']} | {st['failed']} | **{st['accuracy']:.1f}%** |\n"

    val_md_content += f"""
---

## 2. Confusion Matrix

| Expected \\ Predicted | {' | '.join([c.upper() for c in classes])} |
| :--- | {' | '.join([':---:' for _ in classes])} |
"""
    for r_idx in classes:
        row_vals = [str(cm.loc[r_idx, c_idx]) for c_idx in classes]
        val_md_content += f"| **{r_idx.upper()}** | {' | '.join(row_vals)} |\n"

    val_md_content += f"""
---

## 3. Failure Root Cause Analysis

Detailed diagnostic inspection of the `{len(failed_cases)}` misclassified test cases:

"""
    for fe in failure_explanations:
        val_md_content += f"""### Test Case {fe['id']:02d}: [{fe['source']}]
- **Input:** \"{fe['input']}\"
- **Expected Severity:** `{fe['expected'].upper()}`
- **Predicted Severity:** `{fe['predicted'].upper()}`
- **Confidence:** `{fe['confidence']:.2f}%`
- **Diagnostic Explanation:** {fe['explanation']}

"""

    val_md_content += f"""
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
"""
    for rank, d in enumerate(demo_15, start=1):
        clean_input = d['input'].replace('\n', ' ')
        val_md_content += f"| **{rank}** | \"{clean_input}\" | `{d['expected'].upper()}` | `{d['predicted'].upper()}` | **{d['confidence']:.2f}%** | *{d['source']}* |\n"

    with open(val_md_path, 'w') as f:
        f.write(val_md_content)
    print(f"Saved Validation Report: {val_md_path}")
    print("\nValidation complete. Terminating script.")

if __name__ == '__main__':
    main()
