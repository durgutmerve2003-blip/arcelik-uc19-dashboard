# UC19 · Parts prediction before the technician leaves

Arçelik AI use case 19. Phase 1: descriptive dashboard. Phase 2: a supervised parts-prediction model and an unsupervised van-kit segmentation, added to the same dashboard.

**Live dashboard:** https://durgutmerve2003-blip.github.io/arcelik-uc19-dashboard/

## Files
- `gen_data.py` → generates the dummy dataset in `data/` (with the relationships listed in `data/README_data_dictionary.md`)
- `train_models.py` → trains and tests the models (scikit-learn), writes `data/service_jobs_with_predictions.csv` and `model_output/`
- `build.py` → puts data + predictions into `template.html` and writes `index.html` and `out/uc19_parts_prediction_dashboard.html`
- `UC19_model_note.pdf` → one-page model note
- `model_output/model_results.json`, `model_output/elbow_silhouette.png` → test results and segment charts

## Run it (VS Code terminal)
```
pip install pandas numpy scikit-learn matplotlib scipy
python gen_data.py
python train_models.py
python build.py
```
Then open `index.html` in a browser.

## Model rules followed
- Test set = the 3 most recent months (Aug–Oct 2026), set aside first, no shuffling, used once.
- Columns known only after the visit are dropped (see `LEAKAGE` in `train_models.py`).
- Parts are put on the list with a cost-based threshold, not 0.5.
- Baselines: today's van stock, the phase 1 kit rule, and the fault-code average.
- Number of segments chosen with elbow + silhouette + business sense (k = 6).
