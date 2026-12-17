# VERITAS

Face-image tampering detection. This repo has the final training notebooks and the inference app.

## Notebooks

Run `01`–`04` on Kaggle with **GPU T4 x2**. Attach:

- Dataset: `ahmedgamal/openforensics-wild-dataset`
- Mask output: `clarenceshanley/veritas-ow-00-generate-masks`

`05` and `06` use that same Wild dataset plus the completed version-7 mask output named inside each notebook.

| Notebook | What it does |
| --- | --- |
| `notebooks/01_prototype_comparison.ipynb` | Trains VERITAS and a matched EfficientNet-B7 baseline on the same 28,000-image subset, then scores all 10,905 test images. |
| `notebooks/02_robustness_stress_test.ipynb` | Scores those saved prototype checkpoints again under JPEG compression, blur, and resize. Does not retrain. |
| `notebooks/03_full_baseline.ipynb` | Full 140,000-image EfficientNet-B7 baseline, using the same pipeline and schedule as the final model. |
| `notebooks/04_full_veritas.ipynb` | Full 140,000-image training of VERITAS, then the same five test conditions. |
| `notebooks/05_multistream_only.ipynb` | Component run: multi-stream features, no segmentation. |
| `notebooks/06_segmentation_only.ipynb` | Component run: segmentation, no multi-stream. |

`01` and `02` are the design runs. `03` and `04` are the full training runs. `03` is the baseline. `04` is the proposed model. `05` and `06` are the component runs used alongside that training.

## App

`veritas-app/` is the inference UI and API. Setup is in [`APP_SETUP.md`](APP_SETUP.md). Put the trained checkpoint in `models/`.
