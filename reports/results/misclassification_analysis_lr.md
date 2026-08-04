# Misclassification Analysis - Logistic Regression

Total misclassifications: 2561 out of 8000 samples.

## Common Misclassification Patterns
- **NORMAL** frequently misclassified as **BLOCKER** (118 times)
- **NORMAL** frequently misclassified as **CRITICAL** (273 times)
- **NORMAL** frequently misclassified as **MAJOR** (837 times)
- **NORMAL** frequently misclassified as **MINOR** (664 times)
- **NORMAL** frequently misclassified as **TRIVIAL** (522 times)

## Examples of Critical Misses
**Actual:** CRITICAL | **Predicted:** NORMAL
**Text:** Do all SSL error processing on the main thread

**Actual:** CRITICAL | **Predicted:** MAJOR
**Text:** <tree> causes CPU load spikes when D2D is enabled

**Actual:** CRITICAL | **Predicted:** BLOCKER
**Text:** Lanikai crashes on Cold Start

**Actual:** CRITICAL | **Predicted:** NORMAL
**Text:** Add the ability to hide deprecated methods from Code Assist

**Actual:** CRITICAL | **Predicted:** BLOCKER
**Text:** Build Break - nsplugindefs.h removal

**Actual:** CRITICAL | **Predicted:** NORMAL
**Text:** CyclePerspectiveHandler leaks one image per perspective per switch

**Actual:** CRITICAL | **Predicted:** BLOCKER
**Text:** checksetup.pl HASH reference error with 2.18.5 to 2.20.2/2.22 upgrade

**Actual:** CRITICAL | **Predicted:** MAJOR
**Text:** Control-N from Browser causes multiple errors.

**Actual:** CRITICAL | **Predicted:** MAJOR
**Text:** libpng v1.2.12 contains security bug

**Actual:** CRITICAL | **Predicted:** MAJOR
**Text:** NPE upon save all

