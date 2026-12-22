# Changelog

All notable changes to shelf-vision-cv are documented here.
Format follows Keep a Changelog; versions follow Semantic Versioning.

## [0.1.0] - 2026-12-22

### Added
- Initial release: complete from-scratch implementation, test suite,
  synthetic-data evaluation harness with measured results, methodology
  and evaluation documentation, CI workflow, and Dockerfile.

## [0.2.0] - 2026-12-22

### Added
- Adaptive local-mean thresholding (integral image) and morphological
  closing; `detect_products(method="otsu"|"adaptive", close_radius=...)`,
  default unchanged so v0.1 numbers reproduce.
- Real-photo capstone: 81 licence-clean grocery-store photos
  (Grocery Store Dataset, MIT) with manifest, failure taxonomy, and
  audit-flag workload (`eval/run_real_eval.py`,
  `docs/REAL_DATA_RESULTS.md`). No box ground truth exists in the
  source; no real-photo accuracy is claimed.
- Decision-cost sweep (FP glance vs FN missed facing) and temporal
  lighting-drift validation. 12 new tests (38 total); CI runs the
  real-data eval.
