# Completed verification

Tested locally on Windows with Python 3.12.10 and PyTorch 2.6.0 CPU.

- 39 automated tests passed, covering split leakage, source-import filtering,
  labels, manifest changes, threshold selection, mining, retrieval self-exclusion,
  baseline serialization, report generation, API schemas, and index integrity.
- Ruff lint and formatting checks passed for source, tests, and scripts.
- `pip check` reported no broken requirements.
- A distributable Python wheel was built successfully from the final package.
- All six systems completed evaluation on 4,500 real held-out pairs each.
- Independent verification checked all 27,000 saved prediction rows, recomputed
  precision/recall/F1/AP/ROC-AUC, and verified checkpoint hashes.
- Both fine-tuned checkpoints changed 53 parameter tensors versus the base model.
  A legacy non-trainable position-ID buffer omitted by current Transformers was
  explicitly accounted for; trainable parameter names remained consistent.
- Every saved training triplet was checked against training-only entity labels.
- The final neural catalogue index contains 1,000 offers and 384-dimensional vectors.
- Real-model API checks passed: health, identical-pair matching, catalogue search,
  self-exclusion, and invalid-input rejection.
- The supplied positive illustration scored 0.988337 and was predicted as a match.
- The supplied 128 GB versus 256 GB non-match was incorrectly predicted as a match;
  this known failure is documented in `docs/RESULTS.md`.
- The precision–recall plot was generated with Matplotlib and visually inspected.

The test run emitted deprecation warnings from third-party dependencies; there
were no test failures. The source includes a GitHub Actions workflow for a
standalone repository, but remote CI was not executed here.

The experiment is a single-seed CPU study. No production deployment, automatic
external catalogue merging, repeated-seed study, or state-of-the-art result is
claimed. Exact metrics and provenance are in `reports/verified/`.
