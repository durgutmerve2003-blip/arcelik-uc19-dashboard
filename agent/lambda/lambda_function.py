# UC19 phase 3 - agent backend (AWS Lambda, Python, function URL).
# Calls Amazon Bedrock (Amazon Nova Pro) with the Converse API. There is NO API key anywhere:
# the Lambda execution role is allowed to call Bedrock through IAM. The browser never talks to Bedrock.
# The tools run in the dashboard (agent/tools.js) on the bundled data and phase 2 model outputs;
# this function only lets the model decide which tool to call next and write the answer.
import json, os, base64
import boto3

MODEL_ID = os.environ.get("MODEL_ID", "eu.amazon.nova-pro-v1:0")
client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "eu-central-1"))
MAX_MESSAGES, MAX_CHARS = 24, 120000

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
TOOL_CONFIG = {"tools": [{"toolSpec": t} for t in TOOLS]}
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

def lambda_handler(event, context):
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
    try:
        out = client.converse(modelId=MODEL_ID, system=[{"text": SYSTEM}], messages=messages, toolConfig=TOOL_CONFIG,
                              inferenceConfig={"maxTokens": 900, "temperature": 0})
        return reply(200, {"message": out["output"]["message"], "stopReason": out["stopReason"], "usage": out.get("usage")})
    except Exception as e:
        print("bedrock error:", repr(e))
        return reply(502, {"error": f"{type(e).__name__}: {e}"})
