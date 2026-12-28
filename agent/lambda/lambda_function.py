# UC19 phase 3 - agent backend (AWS Lambda, Python, function URL).
# The AI model is Google Gemini (free tier) through its REST API. The API key is stored ONLY as the
# Lambda environment variable GEMINI_API_KEY: it is never sent to the browser and is not in GitHub.
# If GEMINI_API_KEY is not set, the function falls back to Amazon Bedrock (Nova Pro) through IAM, no key.
# The tools run in the dashboard (agent/tools.js) on the bundled data and phase 2 model outputs;
# this function only lets the model decide which tool to call next and write the answer.
# The browser always speaks one message format (Bedrock Converse); this file translates it for Gemini.
import json, os, base64, time, urllib.request, urllib.error

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
# One or more models, tried in order: if one is overloaded (503) or too slow, the next one answers.
GEMINI_MODELS = [m.strip() for m in os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.5-flash").split(",") if m.strip()]
GEMINI_MODEL = GEMINI_MODELS[0]
MODEL_ID = os.environ.get("MODEL_ID", "eu.amazon.nova-pro-v1:0")
MAX_MESSAGES, MAX_CHARS, MAX_OUT = 24, 150000, 2048
_bedrock = None

SYSTEM = """You are the parts-planning assistant inside the Arçelik UC19 dashboard ("Parts prediction before the technician leaves").
The data is DUMMY data: 12,762 service jobs, Sep 2025 - Oct 2026, 29 fault codes, 71 parts, 16 appliance models, 7 regions of Türkiye.
Rules:
1. Every number in your answer must come from a tool result in this conversation. Never use your own memory for numbers, part names or codes.
2. If you do not know a fault code, part or appliance model name exactly, call search_catalog first.
3. If a tool returns an error, or the question is about something the data does not contain (purchase prices, suppliers, competitors, customers, other companies, the future after Oct 2026, appliances or regions not in the data), say clearly that it is outside the data and do not guess. You may say what the data does contain instead.
4. If a tool says it made an assumption (for example age or region not given), repeat the assumption in the answer.
5. If a name matches several items, ask the user which one they mean.
6. Answer in the user's language (English or Turkish), short and concrete: lead with the answer, then 2-5 bullet points with the key numbers. Use % with one decimal as given by the tools.
7. End every answer with a line "Source:" naming the tool(s) used and the source text they returned (data file or phase 2 model).
8. First-time-fix (FTF) figures from first_time_fix are on the held-out test months (Aug-Oct 2026) unless period "all" was used; say which."""

def S(props, req=None):
    return {"json": {"type": "object", "properties": props, "required": req or []}}
def s(d): return {"type": "string", "description": d}
def n(d): return {"type": "number", "description": d}
FILTERS = {
    "fault_code": s("Fault code, e.g. WM-E02"),
    "appliance_model": s("Appliance model name, e.g. 'WM SteamCure 9kg (inverter)'"),
    "region": s("Region, e.g. Marmara, İç Anadolu, Ege, Akdeniz, Karadeniz, Güneydoğu Anadolu, Doğu Anadolu"),
    "brand": s("Arçelik, Beko, Grundig or Altus"),
    "category": s("Washing machine, Dishwasher, Refrigerator, Oven, Dryer, Air conditioner"),
    "segment": s("Van-kit segment name or number 1-6"),
    "warranty": s("'In warranty' or 'Out of warranty'"),
    "month_from": s("YYYY-MM"), "month_to": s("YYYY-MM"),
}
TOOLS = [
    {"name": "search_catalog", "description": "Look up fault codes, parts, appliance models or regions by words or codes. Use this to turn plain language into exact codes and names.",
     "inputSchema": S({"query": s("Words or code to search"), "kind": {"type": "string", "enum": ["any", "fault", "part", "model", "region"]}}, ["query"])},
    {"name": "predict_parts", "description": "Run the phase 2 parts model for one job: which parts a job with this fault code on this appliance model (and age, region) needs, with probabilities, cost thresholds and the resulting van list, plus the phase 1 kit for comparison.",
     "inputSchema": S({"fault_code": FILTERS["fault_code"], "appliance_model": FILTERS["appliance_model"], "age_years": n("Appliance age 0-14 (optional)"), "region": s("Region (optional)")}, ["fault_code", "appliance_model"])},
    {"name": "first_time_fix", "description": "First-time-fix rate for a set of jobs (e.g. a fault cluster/segment, a fault code, a region) under three policies: today's van stock only, van stock + phase 1 van kit, van stock + model parts list. Default period is the held-out test months.",
     "inputSchema": S({**FILTERS, "period": {"type": "string", "enum": ["test", "all"]}})},
    {"name": "shared_parts", "description": "Which fault codes use the same parts as a given fault code (overlap ranked), or which fault codes use a given part.",
     "inputSchema": S({"fault_code": FILTERS["fault_code"], "part": s("Part code or name"), "min_share_pct": n("Count a part for a fault code if needed in at least this % of its jobs (default 5)")})},
    {"name": "job_stats", "description": "Counts and rates from the job data with optional filters: jobs, actual first-time-fix rate, second visits by reason, missing-part share, days lost, cost. With group_by it returns a ranked list (by default lowest FTF first).",
     "inputSchema": S({**FILTERS,
                       "group_by": {"type": "string", "enum": ["region", "brand", "category", "fault_code", "appliance_model", "month", "technician", "segment", "warranty"]},
                       "sort_by": {"type": "string", "enum": ["first_time_fix_rate_pct", "jobs", "second_visits", "missing_part_second_visits"]},
                       "order": {"type": "string", "enum": ["asc", "desc"]}, "top": n("How many groups (default 10, max 30)")})},
    {"name": "get_job", "description": "Look up one job by id (e.g. J000123): what was needed, what was missing, outcome, and the model's probabilities and list for it.",
     "inputSchema": S({"job_id": s("Job id like J000123")}, ["job_id"])},
    {"name": "list_segments", "description": "The 6 van-kit segments from the phase 2 clustering: fault codes in each, part-family mix, size, FTF today vs with the model, and the recommended action.",
     "inputSchema": S({})},
]
ALLOWED = {"text", "toolUse", "toolResult"}

def reply(code, body):
    return {"statusCode": code, "headers": {"content-type": "application/json"}, "body": json.dumps(body, ensure_ascii=False, default=str)}

def valid(messages):
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES: return False
    if len(json.dumps(messages)) > MAX_CHARS: return False
    for m in messages:
        if m.get("role") not in ("user", "assistant") or not isinstance(m.get("content"), list): return False
        for b in m["content"]:
            if not isinstance(b, dict) or not set(b) <= ALLOWED: return False
    return True

# ---------- Gemini ----------
def gemini_tools():
    decls = []
    for t in TOOLS:
        d = {"name": t["name"], "description": t["description"]}
        p = t["inputSchema"]["json"]
        if p["properties"]: d["parameters"] = p
        decls.append(d)
    return [{"functionDeclarations": decls}]

SEP = "~"  # toolUseId = name ~ counter ~ thought signature (Gemini needs the signature back on the next call)

def to_gemini(messages):
    contents = []
    for m in messages:
        parts = []
        for b in m["content"]:
            if "text" in b and b["text"]:
                parts.append({"text": b["text"]})
            elif "toolUse" in b:
                u = b["toolUse"]; sig = u["toolUseId"].split(SEP, 2)[2] if u["toolUseId"].count(SEP) >= 2 else ""
                part = {"functionCall": {"name": u["name"], "args": u.get("input") or {}}}
                part["thoughtSignature"] = sig or "skip_thought_signature_validator"
                parts.append(part)
            elif "toolResult" in b:
                r = b["toolResult"]; name = r["toolUseId"].split(SEP, 1)[0]
                c = r.get("content") or [{}]
                res = c[0].get("json", {"text": c[0].get("text", "")}) if c else {}
                if not isinstance(res, dict): res = {"result": res}
                parts.append({"functionResponse": {"name": name, "response": res}})
        if parts:
            contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})
    return contents

def from_gemini(data):
    cands = data.get("candidates") or []
    if not cands:
        fb = data.get("promptFeedback", {})
        raise RuntimeError(f"Gemini returned no answer {fb}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    content, texts, n = [], [], 0
    for p in parts:
        if p.get("thought"): continue
        if "functionCall" in p:
            fc = p["functionCall"]; n += 1
            content.append({"toolUse": {"toolUseId": f"{fc['name']}{SEP}{n}{SEP}{p.get('thoughtSignature', '')}",
                                        "name": fc["name"], "input": fc.get("args") or {}}})
        elif p.get("text"):
            texts.append(p["text"])
    if texts: content.insert(0, {"text": "".join(texts)})
    if not content: content = [{"text": "(no answer; finish reason " + str(cands[0].get("finishReason")) + ")"}]
    stop = "tool_use" if any("toolUse" in b for b in content) else "end_turn"
    u = data.get("usageMetadata", {})
    usage = {"inputTokens": u.get("promptTokenCount"), "outputTokens": u.get("candidatesTokenCount"), "totalTokens": u.get("totalTokenCount")}
    return {"message": {"role": "assistant", "content": content}, "stopReason": stop, "usage": usage, "model": GEMINI_MODEL}

def gemini_post(url, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"content-type": "application/json", "x-goog-api-key": GEMINI_KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def call_gemini(messages):
    base = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": to_gemini(messages), "tools": gemini_tools()}
    t0, errors = time.time(), []
    for model in GEMINI_MODELS:
        gen = {"maxOutputTokens": MAX_OUT}
        if model.startswith("gemini-3"): gen["thinkingConfig"] = {"thinkingLevel": "low"}
        body = {**base, "generationConfig": gen}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(2):
            if time.time() - t0 > 120: break
            print(f"gemini call: model={model} try={attempt + 1} messages={len(messages)}")
            try:
                out = from_gemini(gemini_post(url, body, timeout=45))
                out["model"] = model
                print(f"gemini ok in {time.time() - t0:.1f}s model={model} stop={out['stopReason']} usage={out['usage']}")
                return out
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:300]
                print(f"gemini HTTP {e.code} model={model} after {time.time() - t0:.1f}s: {msg}")
                errors.append(f"{model}: HTTP {e.code}")
                if e.code == 400 and "thinking" in msg.lower() and "thinkingConfig" in gen:
                    gen.pop("thinkingConfig"); continue
                if e.code == 429 and attempt == 0:
                    time.sleep(5); continue
                break  # 503 overloaded, 404 unknown model, other errors: try the next model
            except Exception as e:
                print(f"gemini network error model={model} after {time.time() - t0:.1f}s: {e!r}")
                errors.append(f"{model}: {type(e).__name__}")
                break
    raise RuntimeError("Gemini busy or unavailable, try again in a minute (" + "; ".join(errors) + ")")

def ping():
    """Test event {"ping": true} in the Lambda console: checks that Lambda can reach Gemini and lists models."""
    t0 = time.time(); out = {"backend": "gemini" if GEMINI_KEY else "bedrock", "model": GEMINI_MODEL}
    try:
        req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                                     headers={"x-goog-api-key": GEMINI_KEY})
        with urllib.request.urlopen(req, timeout=20) as r:
            ms = json.loads(r.read()).get("models", [])
        out["list_seconds"] = round(time.time() - t0, 1)
        out["flash_models"] = [m["name"] for m in ms if "flash" in m["name"] and "generateContent" in m.get("supportedGenerationMethods", [])][:15]
        t1 = time.time()
        d = gemini_post(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                        {"contents": [{"role": "user", "parts": [{"text": "Say OK"}]}]}, timeout=60)
        out["hello_seconds"] = round(time.time() - t1, 1)
        out["hello"] = ((d.get("candidates") or [{}])[0].get("content") or {}).get("parts", [{}])[0].get("text")
    except urllib.error.HTTPError as e:
        out["error"] = f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}"
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e} after {time.time() - t0:.1f}s"
    print("ping:", out)
    return out

# ---------- Bedrock (fallback, no key) ----------
def call_bedrock(messages):
    global _bedrock
    import boto3
    if _bedrock is None:
        _bedrock = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "eu-central-1"))
    out = _bedrock.converse(modelId=MODEL_ID, system=[{"text": SYSTEM}], messages=messages,
                            toolConfig={"tools": [{"toolSpec": t} for t in TOOLS]},
                            inferenceConfig={"maxTokens": 900, "temperature": 0})
    return {"message": out["output"]["message"], "stopReason": out["stopReason"], "usage": out.get("usage"), "model": MODEL_ID}

def lambda_handler(event, context):
    if event.get("ping"):
        return ping()
    if event.get("requestContext", {}).get("http", {}).get("method") == "OPTIONS":
        return reply(204, {})
    try:
        raw = event.get("body") or "{}"
        if event.get("isBase64Encoded"): raw = base64.b64decode(raw).decode()
        body = json.loads(raw)
    except Exception:
        return reply(400, {"error": "bad JSON"})
    messages = body.get("messages")
    if not valid(messages):
        return reply(400, {"error": "messages missing, too long or not allowed"})
    print("backend:", "gemini" if GEMINI_KEY else "bedrock")
    try:
        return reply(200, call_gemini(messages) if GEMINI_KEY else call_bedrock(messages))
    except Exception as e:
        print("model error:", repr(e))
        return reply(502, {"error": f"{type(e).__name__}: {e}"})
