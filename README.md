# UC19 · Parts prediction before the technician leaves

Arçelik AI use case 19. Phase 1: descriptive dashboard. Phase 2: a supervised parts-prediction model and an unsupervised van-kit segmentation, added to the same dashboard. Phase 3: an AI agent (tab 7) that answers a manager's questions by calling tools on the data and the phase 2 models.

**Live dashboard:** https://durgutmerve2003-blip.github.io/arcelik-uc19-dashboard/

## Files
- `gen_data.py` → generates the dummy dataset in `data/` (with the relationships listed in `data/README_data_dictionary.md`)
- `train_models.py` → trains and tests the models (scikit-learn), writes `data/service_jobs_with_predictions.csv` and `model_output/`
- `build.py` → puts data + predictions into `template.html` and writes `index.html` and `out/uc19_parts_prediction_dashboard.html`
- `UC19_model_note.pdf` → one-page model note
- `agent/tools.js` → the agent's 7 tools (search_catalog, predict_parts, first_time_fix, shared_parts, job_stats, get_job, list_segments); they run in the page on the bundled data and phase 2 model outputs
- `agent/chat.js` → chat panel, agent loop, "where the numbers come from" box, 10-question test runner
- `agent/lambda/lambda_function.py` → backend: AWS Lambda (Python, function URL) calling Amazon Bedrock, model Amazon Nova Pro, with the system rules and tool definitions. **No API key exists**: the Lambda role is allowed to call Bedrock through IAM, so there is nothing secret in the browser or in this repo
- `agent/agent_url.txt` → the public Lambda function URL that build.py writes into the page
- `UC19_agent_note.pdf` → one-page agent note (tools, 10 tests, where it fails)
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

## Phase 3 agent: cost control
- Bedrock is billed per token to the AWS account (a few cents for the tests). A monthly AWS Budget with an e-mail alert is set, the Lambda has reserved concurrency 2, each answer is capped at 900 output tokens and 8 tool steps, and the function URL only accepts requests from the dashboard's origin (CORS).
