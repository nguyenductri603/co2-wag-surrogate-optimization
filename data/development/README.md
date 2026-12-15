# Data provenance and cohort notes

- `development/data_trainingandvalidation.csv`: local project file containing 101 development cases and their monthly records.
- `development/blindtest.csv`: separate five-case blind set (cases 101–105).
- `fine_tuning/round1_terminal_allphase.csv` and `round2_terminal_allphase.csv`: selected terminal all-phase simulator comparison outputs extracted from the fine-tuning handoff archive.
- `fine_tuning/*evaluation_summary.json` and `dataset_audit.json`: corresponding evaluation and dataset audit records.

Initial training labels use the CO₂ gas-production channel. Fine-tuning comparisons use all-phase component production for the retained-CO₂ objective. Preserve this distinction in analysis and publication. Simulator model decks are not included.
