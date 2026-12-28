"""Pack the dataset, the model predictions and the model results into the dashboard HTML.
Run after gen_data.py and train_models.py."""
import pandas as pd, json, os
H = os.path.dirname(os.path.abspath(__file__)); DD = H + "/data"
jobs = pd.read_csv(f"{DD}/service_jobs_with_predictions.csv", keep_default_na=False)
parts = pd.read_csv(f"{DD}/parts_catalogue.csv"); faults = pd.read_csv(f"{DD}/fault_codes.csv")
techs = pd.read_csv(f"{DD}/technicians.csv"); amodels = pd.read_csv(f"{DD}/appliance_models.csv")
R = json.load(open(f"{H}/model_output/model_results.json", encoding="utf-8"))

months = sorted(jobs.month.unique())
regions = list(techs.region.unique())
cities = sorted(set(techs.city))
brands = ["Arçelik", "Beko", "Grundig", "Altus"]
cats = list(faults.category.unique())
mdl = list(amodels.appliance_model)
reasons = ["", "Missing part", "Wrong diagnosis", "Repair not successful", "Customer not available"]
pidx = {c: i for i, c in enumerate(parts.part_code)}
fidx = {c: i for i, c in enumerate(faults.fault_code)}
tidx = {c: i for i, c in enumerate(techs.technician_id)}
split = lambda s: [pidx[p] for p in s.split("; ")] if s else []
def probs(s):
    out = []
    for kv in (s.split("; ") if s else []):
        k, v = kv.split(":"); out.append([pidx[k], round(float(v) * 100)])
    return out

rows = []
for j in jobs.itertuples():
    rows.append([int(j.job_id[1:]), months.index(j.month), int(j.first_visit_date[-2:]), regions.index(j.region),
                 cities.index(j.city), tidx[j.technician_id], brands.index(j.brand), cats.index(j.category),
                 fidx[j.fault_code], int(j.product_age_years), reasons.index(j.second_visit_reason),
                 int(j.days_to_resolve), split(j.parts_needed), split(j.missing_parts),
                 mdl.index(j.appliance_model), 1 if j.non_part_issue else 0, split(j.model_parts_list), probs(j.model_part_probs)])

# segment names and actions, keyed by the segment's dominant part family
SEG_META = {
 "Motor / drive": ("Drive & motor kit", "Carry brushes and belts only for classic washers and dryers. For inverter washers, let the model trigger a motor control board pick-up before the visit."),
 "Heating": ("Heat & cooling kit", "Put heating elements on every van in hard-water regions and refrigerant kits on southern vans in summer; pick up an inverter board only when the model asks for it."),
 "Mechanical / door": ("Door & mechanical kit", "Pre-order inner door glass for pyrolytic ovens and bearing kits for old washers when the job is booked, instead of finding out on site."),
 "Electronics": ("Electronics boards case", "Boards are expensive (carry only above 25% probability). Keep one boards case per city depot and pick a board up only when the model passes the threshold."),
 "Pump / drain": ("Drain & pump kit", "Cheap parts that are almost always the answer: make this the standard kit on every van. No model needed here."),
 "Seal / water": ("Leak & seal kit", "Carry gaskets, hoses and seals as standard; add the ice-maker unit and auto-dose pump only for side-by-side fridges and AutoDose dishwashers."),
}
fams = R["families"]; segs = []
for s, c in enumerate(R["centers"]):
    top = sorted(range(len(fams)), key=lambda i: -c[i])
    name, action = SEG_META.get(fams[top[0]], (f"Segment {s+1}", ""))
    segs.append(dict(id=s, name=name, action=action, mix=[[fams[i], round(c[i], 3)] for i in top if c[i] > 0.02]))
segment_of = [R["segment_of"][f] for f in faults.fault_code]

# planner grid -> {fault|model: {region: [[part, p0..p14]]}}
grid = {}
for (f, m, a, r), pr in zip(R["grid"]["keys"], R["grid"]["probs"]):
    key = f"{fidx[f]}|{mdl.index(m)}"; g = grid.setdefault(key, {}).setdefault(str(regions.index(r)), {})
    for p, v in pr.items(): g.setdefault(str(pidx[p]), [0] * 15)[int(a)] = round(v * 100)
M = dict(test_months=[months.index(m) for m in R["test_months"]], n_train=R["n_train"], n_test=R["n_test"],
         train_months=R["train_months"], c_sv=R["c_sv"], c_carry=R["c_carry"], kit=R["kit"],
         policies=R["policies"], quality=R["quality"], selection=R["selection"], drivers=R["drivers"], learned=R["learned"],
         by_fault=[dict(d, f=fidx[d["f"]]) for d in R["by_fault"]], missed=[[pidx[p], n] for p, n in R["missed"]],
         over=[[pidx[p], n] for p, n in R["over"]], left=R["left"], elbow=R["elbow"], silhouette=R["silhouette"], K=R["K"],
         segs=segs, segment_of=segment_of, rule_kit={str(fidx[f]): [pidx[p] for p in l] for f, l in R["rule_kit"].items()},
         thr=[round(R["thr"][p], 4) for p in parts.part_code], tier=list(parts.carry_cost_tier), grid=grid,
         fault_models={str(fidx[f]): sorted(mdl.index(m) for m in g.appliance_model.unique()) for f, g in jobs.groupby("fault_code")})
D = dict(months=months, regions=regions, cities=cities, brands=brands, cats=cats, reasons=reasons, models=mdl,
         model_cat=[cats.index(c) for c in amodels.category],
         techs=[[t.technician_id, regions.index(t.region), cities.index(t.city), int(t.tenure_years)] for t in techs.itertuples()],
         faults=[[f.fault_code, f.category, f.fault_description] for f in faults.itertuples()],
         parts=[[p.part_code, p.part_name, float(p.assumed_van_stock_rate)] for p in parts.itertuples()],
         jobs=rows, M=M)
js = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
html = open(f"{H}/template.html", encoding="utf-8").read().replace("/*__DATA__*/null", js)
# phase 3: inline the agent tools and chat panel; the backend URL comes from agent/agent_url.txt (no key: it is a public function URL)
url_f = f"{H}/agent/agent_url.txt"; agent_url = open(url_f).read().strip() if os.path.exists(url_f) else ""
agent_js = open(f"{H}/agent/tools.js", encoding="utf-8").read() + "\n" + open(f"{H}/agent/chat.js", encoding="utf-8").read().replace("/*__AGENT_URL__*/", agent_url)
html = html.replace("/*__AGENT__*/", agent_js.replace("</", "<\\/"))
os.makedirs(f"{H}/out", exist_ok=True)
open(f"{H}/out/uc19_parts_prediction_dashboard.html", "w", encoding="utf-8").write(html)
open(f"{H}/index.html", "w", encoding="utf-8").write(html)
print("html size KB:", len(html.encode()) // 1024)
