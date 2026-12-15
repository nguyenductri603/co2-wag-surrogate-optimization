# CO2-WAG surrogate optimization

Research assets for forecasting monthly production and optimizing CO2 water-alternating-gas (WAG) controls for enhanced oil recovery and storage.

## Repository contents

- `src/models/`: TFT, TiDE, and XGBoost surrogate scripts.
- `data/development/`: development, blind-test, and pre-2000 history datasets.
- `data/fine_tuning/`: Round 1 and Round 2 simulator-returned all-phase terminal data and audit summaries.
- `requirements/`: model-specific Python package lists.
- `docs/`: scope and usage notes for the included scripts.
- `manuscript/`: placeholder; the manuscript source was not present in the supplied folder.

## Important data notes

The original development targets include a CO2 gas-production proxy. Fine-tuning terminal targets use all-phase component production, consistent with the stated retention objective. These cohorts and labels should not be mixed without checking the accompanying audit/summary files. The original five-case blind set is separate from the development data.

The simulator DOE/control table (including a standalone `DOE.csv`) was not found in the supplied folder. The repository therefore does not claim to contain a complete, directly reproducible optimization run. The model scripts may reference external project paths and require adaptation before execution.

## Getting started

Choose the matching environment file in `requirements/`, create an isolated Python environment, and install its packages. Review `docs/model_scripts_README.md` and `data/README.md` before running a model. Confirm input column names, units, time windows, and target definitions against the source simulator exports.

## Manuscript

Add the final manuscript file under `manuscript/` when ready. No manuscript was available in the provided source folder, so no document has been uploaded here.
