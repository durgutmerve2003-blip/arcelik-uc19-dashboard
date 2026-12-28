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
- `agent/lambda/lambda_function.py` → backend: AWS Lambda (Python, function URL) with the system rules and tool definitions. It calls Google Gemini (models tried in order: gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemini-3.5-flash). **The API key is only a Lambda environment variable (`GEMINI_API_KEY`, encrypted at rest)**: it is never sent to the browser and is not in this repo. If the key is removed, the same function falls back to Amazon Bedrock (Nova Pro) through IAM, with no key at all
- `agent/uc19_agent_test_results.csv` → the 10 test questions: expected answer, the agent's answer, tools called, automatic check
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
- Gemini free tier: 0 TL per question; the dummy data is not secret.
- AWS: a monthly AWS Budget of 5 USD with an e-mail alert (plus a zero-spend alert); Lambda timeout 3 min, 128 MB.
- Each answer is capped at 2,048 output tokens and 8 tool steps; a conversation at 24 messages; the function URL only accepts requests from the dashboard's origin (CORS).
- Amazon Bedrock was the first choice (no key, IAM only), but a new AWS account starts with a daily token quota of 0 for every model, which only AWS support can raise, so the agent was moved to Gemini. The Bedrock path is still in the code.
