"""UC19 phase 2 - models.

1. Supervised: predict which parts a job needs from fault code, appliance model,
   appliance age and region (one classifier per part).
2. Unsupervised: cluster fault codes by the parts they use, to design van kits.

Run:  python gen_data.py  then  python train_models.py  then  python build.py
Outputs: data/service_jobs_with_predictions.csv, model_output/*.json / *.png
"""
import json, os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, roc_auc_score, average_precision_score, log_loss
warnings.filterwarnings("ignore")
H = os.path.dirname(os.path.abspath(__file__)); D = H + "/data"; O = H + "/model_output"
os.makedirs(O, exist_ok=True)
rng = np.random.default_rng(7)

jobs = pd.read_csv(f"{D}/service_jobs.csv", keep_default_na=False)
parts = pd.read_csv(f"{D}/parts_catalogue.csv")
split = lambda s: s.split("; ") if s else []
jobs["need"] = jobs.parts_needed.map(split)
jobs["miss"] = jobs.missing_parts.map(split)

# ------------------------------------------------------------------ 0. rules
# Test data is set aside FIRST and used once, at the end: the 3 most recent months.
TEST_MONTHS = ["2026-08", "2026-09", "2026-10"]
jobs["is_test"] = jobs.month.isin(TEST_MONTHS)
train, test = jobs[~jobs.is_test].copy(), jobs[jobs.is_test].copy()
print(f"train {len(train)} jobs ({train.month.min()}..{train.month.max()}), test {len(test)} jobs ({TEST_MONTHS[0]}..{TEST_MONTHS[-1]}); no shuffling")

# Features known when the job is booked, before the technician leaves.
FEATURES = ["fault_code", "appliance_model", "product_age_years", "region"]
# Dropped because they are only known after the visit (leakage):
LEAKAGE = ["parts_needed_count", "missing_parts", "non_part_issue", "first_time_fix", "second_visit",
           "second_visit_reason", "second_visit_date", "days_to_resolve"]

# Cost-based threshold (not 0.5): carry a part if  p * C_second_visit > (1 - p) * c_carry
C_SV = 900                                  # TL: technician time, travel and a second appointment
C_CARRY = {"L": 30, "M": 90, "H": 300}      # TL: cost of carrying a part that turns out not to be needed
tier = dict(zip(parts.part_code, parts.carry_cost_tier))
thr = {p: C_CARRY[t] / (C_CARRY[t] + C_SV) for p, t in tier.items()}
print("thresholds:", {k: round(v, 3) for k, v in sorted(set((t, C_CARRY[t] / (C_CARRY[t] + C_SV)) for t in C_CARRY))})

# ------------------------------------------------------------------ 1. supervised model
# One logistic regression per part (multi-label). Inputs: one-hot fault code, model, region,
# fault x model and fault x region pairs, age (scaled) and a "new appliance" flag (age <= 1).
# Settings were chosen on a validation slice INSIDE the training months (train Sep-May,
# validate Jun-Jul) - see choose_model() below. The test months are not touched for this.
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
def cat_frame(df):
    return pd.DataFrame({"f": df.fault_code.values, "m": df.appliance_model.values, "r": df.region.values,
                         "fm": (df.fault_code + "|" + df.appliance_model).values, "fr": (df.fault_code + "|" + df.region).values})
def num(df):
    a = df.product_age_years.values.astype(float)[:, None]
    return np.hstack([a / 14.0, (a <= 1).astype(float)])

class PartsModel:
    def __init__(self, kind="lr", C=0.3): self.kind, self.C = kind, C
    def fit(self, tr):
        self.cand = {f: sorted({p for n in g.need for p in n}) for f, g in tr.groupby("fault_code")}
        self.enc = OneHotEncoder(handle_unknown="ignore").fit(cat_frame(tr))
        self.m = {}
        for p in sorted({p for v in self.cand.values() for p in v}):
            fcs = [f for f, v in self.cand.items() if p in v]
            t = tr[tr.fault_code.isin(fcs)]; y = t.need.map(lambda n: p in n).astype(int).values
            if y.min() == y.max(): self.m[p] = (float(y.mean()), set(fcs)); continue
            if self.kind == "lr":
                clf = LogisticRegression(C=self.C, max_iter=3000).fit(self.X(t), y)
            else:
                from sklearn.ensemble import HistGradientBoostingClassifier
                clf = HistGradientBoostingClassifier(categorical_features=[True, True, False, True], max_iter=80,
                                                     learning_rate=.05, max_leaf_nodes=4, min_samples_leaf=60, random_state=0).fit(self.Xh(t), y)
            self.m[p] = (clf, set(fcs))
        return self
    def X(self, df): return sp.hstack([self.enc.transform(cat_frame(df)), num(df)]).tocsr()
    def Xh(self, df):
        return np.column_stack([df[c].map({v: i for i, v in enumerate(cats[c])}) if c != "product_age_years" else df[c]
                                for c in FEATURES]).astype(float)
    def predict(self, df, feat_df=None):
        """{part: probability} per row over the row's candidate parts. Candidates come from df's real
        fault code; feat_df (same rows) lets the driver test shuffle one input without changing the labels."""
        feat_df = df if feat_df is None else feat_df
        X = self.X(feat_df) if self.kind == "lr" else self.Xh(feat_df)
        out = [dict() for _ in range(len(df))]; fc = df.fault_code.values
        for p, (clf, fcs) in self.m.items():
            idx = np.where(np.isin(fc, list(fcs)))[0]
            if not len(idx): continue
            pr = np.full(len(idx), clf) if isinstance(clf, float) else clf.predict_proba(X[idx])[:, 1]
            for i, v in zip(idx, pr): out[i][p] = float(v)
        return out

def pooled(df, probs, cand_):
    y, q = [], []
    for need, d_, f in zip(df.need, probs, df.fault_code):
        for p in cand_.get(f, []): y.append(p in need); q.append(d_.get(p, 0))
    return np.array(y), np.clip(q, 1e-4, 1 - 1e-4)

def choose_model():
    tr, va = train[train.month <= "2026-05"], train[train.month.isin(["2026-06", "2026-07"])]
    cand_tr = {f: sorted({p for n in g.need for p in n}) for f, g in tr.groupby("fault_code")}
    sh = {f: {p: np.mean([p in n for n in g.need]) for p in cand_tr[f]} for f, g in tr.groupby("fault_code")}
    rows = []
    y, qa = pooled(va, [sh.get(f, {}) for f in va.fault_code], cand_tr)
    rows.append(dict(name="Fault-code average", logloss=log_loss(y, qa), auc=roc_auc_score(y, qa)))
    for name, kw in [("Gradient boosting (small trees)", dict(kind="hgb")), ("Logistic regression C=1", dict(kind="lr", C=1.0)),
                     ("Logistic regression C=0.3", dict(kind="lr", C=0.3))]:
        m = PartsModel(**kw).fit(tr); y, q = pooled(va, m.predict(va), cand_tr)
        rows.append(dict(name=name, logloss=log_loss(y, q), auc=roc_auc_score(y, q)))
    for r in rows: print(f"  validation  {r['name']:32s} log loss {r['logloss']:.4f}  AUC {r['auc']:.4f}")
    return rows
cats = {c: sorted(jobs[c].unique()) for c in ["fault_code", "appliance_model", "region"]}
print("model selection on validation months (inside train):")
selection = choose_model()

PM = PartsModel("lr", C=0.3).fit(train)        # final model: all training months
cand = PM.cand
predict = PM.predict
print("part models trained:", len(PM.m))

# baselines learned on TRAIN only
share = {f: {p: np.mean([p in n for n in g.need]) for p in cand[f]} for f, g in train.groupby("fault_code")}
KIT = 0.30
rule_kit = {f: [p for p, s in sh.items() if s >= KIT] for f, sh in share.items()}          # phase 1 rule
avg_list = {f: [p for p, s in sh.items() if s > thr[p]] for f, sh in share.items()}         # average + cost threshold

def policy_lists(df, probs):
    return {"today": [[] for _ in range(len(df))],
            "rule": [rule_kit.get(f, []) for f in df.fault_code],
            "avg": [avg_list.get(f, []) for f in df.fault_code],
            "model": [[p for p, v in pr.items() if v > thr[p]] for pr in probs]}

def evaluate(df, lists):
    """job is fixed first time if every part that was NOT on the van is on the list, and no non-part issue"""
    res = {}
    for k, L in lists.items():
        fixed = np.array([all(m in l for m in miss) and npi == "" for miss, l, npi in zip(df.miss, L, df.non_part_issue)])
        unused = np.array([sum(1 for p in l if p not in need) for need, l in zip(df.need, L)])
        unused_cost = np.array([sum(C_CARRY[tier[p]] for p in l if p not in need) for need, l in zip(df.need, L)])
        covered = np.array([all(p in l for p in need) for need, l in zip(df.need, L)])
        res[k] = dict(ftf=fixed.mean(), sv=int((~fixed).sum()), list_size=np.mean([len(l) for l in L]), unused=unused.mean(),
                      covered=covered.mean(), cost100=100 * ((~fixed).sum() * C_SV + unused_cost.sum()) / len(df), fixed=fixed)
    return res

# ---- final evaluation on the held-out test months (done once)
p_test = predict(test)
L_test = policy_lists(test, p_test)
R = evaluate(test, L_test)
NAMES = {"today": "Today: van stock only", "rule": "Phase 1 rule: van stock + kit (parts in ≥30% of fault code's jobs)",
         "avg": "Average baseline: van stock + parts whose fault-code average beats the cost threshold",
         "model": "Model: van stock + parts whose predicted probability beats the cost threshold"}
for k, r in R.items():
    print(f"{k:6s} FTF {r['ftf']:.3f}  second visits {r['sv']}  list {r['list_size']:.2f}  unused {r['unused']:.2f}  covered {r['covered']:.3f}  cost/100 jobs {r['cost100']:.0f} TL")

# probability quality on test: model vs fault-code average (per part, pooled)
yt, pm, pa = [], [], []
for need, pr, f in zip(test.need, p_test, test.fault_code):
    for p in cand.get(f, []):
        yt.append(p in need); pm.append(pr.get(p, 0)); pa.append(share[f][p])
yt, pm, pa = np.array(yt), np.clip(pm, 1e-4, 1 - 1e-4), np.clip(pa, 1e-4, 1 - 1e-4)
quality = dict(model=dict(auc=roc_auc_score(yt, pm), ap=average_precision_score(yt, pm), logloss=log_loss(yt, pm)),
               avg=dict(auc=roc_auc_score(yt, pa), ap=average_precision_score(yt, pa), logloss=log_loss(yt, pa)))
print("probability quality:", {k: {m: round(v, 3) for m, v in d.items()} for k, d in quality.items()})

# drivers: shuffle one input at a time on test (labels and candidate parts unchanged), measure the rise in log loss
y0, q0 = pooled(test, predict(test), cand); base_ll = log_loss(y0, q0)
drivers = []
for feat in FEATURES:
    vals = []
    for rep in range(5):
        t2 = test.copy(); t2[feat] = rng.permutation(t2[feat].values)
        y1, q1 = pooled(test, predict(test, t2), cand); vals.append(log_loss(y1, q1) - base_ll)
    drivers.append(dict(feature=feat, increase=float(np.mean(vals))))
drivers.sort(key=lambda d: -d["increase"])
print("drivers (log-loss increase when shuffled):", [(d["feature"], round(d["increase"], 4)) for d in drivers])

# examples of what the model learned (built-in relationships it should find)
def p_of(fc, model, age, region, part):
    df = pd.DataFrame([dict(fault_code=fc, appliance_model=model, product_age_years=age, region=region)])
    return predict(df)[0].get(part, 0.0)
learned = [
 dict(rel="Inverter washers have no carbon brushes", text="WM-E02 Drum not spinning: carbon brushes", a="WM Classic 7kg", b="WM SteamCure 9kg (inverter)",
      pa=p_of("WM-E02", "WM Classic 7kg", 6, "Marmara", "P-WM-CB"), pb=p_of("WM-E02", "WM SteamCure 9kg (inverter)", 6, "Marmara", "P-WM-CB")),
 dict(rel="Inverter fridges use an inverter board", text="RF-E01 Not cooling: inverter board", a="RF Classic 2-door", b="RF NoFrost Inverter",
      pa=p_of("RF-E01", "RF Classic 2-door", 5, "Marmara", "P-RF-INV"), pb=p_of("RF-E01", "RF NoFrost Inverter", 5, "Marmara", "P-RF-INV")),
 dict(rel="Old washers wear out bearings", text="WM-E07 Noise / vibration: drum bearing kit", a="age 2", b="age 10",
      pa=p_of("WM-E07", "WM Classic 7kg", 2, "Marmara", "P-WM-BRG"), pb=p_of("WM-E07", "WM Classic 7kg", 10, "Marmara", "P-WM-BRG")),
 dict(rel="Hard water burns heating elements", text="WM-E04 Not heating: heating element", a="Marmara (soft)", b="İç Anadolu (hard)",
      pa=p_of("WM-E04", "WM Classic 7kg", 5, "Marmara", "P-WM-HE"), pb=p_of("WM-E04", "WM Classic 7kg", 5, "İç Anadolu", "P-WM-HE")),
 dict(rel="Humid coast corrodes AC boards", text="AC-E03 Communication error: indoor PCB", a="İç Anadolu (dry)", b="Karadeniz (humid)",
      pa=p_of("AC-E03", "AC Inverter 12k", 4, "İç Anadolu", "P-AC-IPCB"), pb=p_of("AC-E03", "AC Inverter 12k", 4, "Karadeniz", "P-AC-IPCB")),
 dict(rel="Hot south needs more refrigerant", text="AC-E01 Not cooling: refrigerant kit", a="Karadeniz", b="Akdeniz",
      pa=p_of("AC-E01", "AC Inverter 12k", 4, "Karadeniz", "P-GAS"), pb=p_of("AC-E01", "AC Inverter 12k", 4, "Akdeniz", "P-GAS")),
]
for l in learned: print(f"  {l['text']}: {l['a']} {l['pa']:.2f} -> {l['b']} {l['pb']:.2f}")

# where it gets things wrong (test)
fixed_m, fixed_r = R["model"]["fixed"], R["rule"]["fixed"]
by_fault = []
for f, g in test.assign(fm=fixed_m, fr=fixed_r, ft=R["today"]["fixed"]).groupby("fault_code"):
    by_fault.append(dict(f=f, n=len(g), today=g.ft.mean(), rule=g.fr.mean(), model=g.fm.mean()))
missed = {}
over = {}
for need, miss, l, npi in zip(test.need, test.miss, L_test["model"], test.non_part_issue):
    for m in miss:
        if m not in l: missed[m] = missed.get(m, 0) + 1
    for p in l:
        if p not in need: over[p] = over.get(p, 0) + 1
reasons_left = test.assign(fm=fixed_m)[lambda d: ~d.fm]
left = dict(missed_part=int(sum(1 for miss, l in zip(reasons_left.miss, [L_test["model"][i] for i in np.where(~fixed_m)[0]]) if any(m not in l for m in miss))),
            non_part=int((reasons_left.non_part_issue != "").sum()))
print("model failures on test:", left)

# ------------------------------------------------------------------ 2. unsupervised: segments of fault codes
fam = dict(zip(parts.part_code, parts.part_family))
FAMS = list(dict.fromkeys(parts.part_family))
prof = []
for f, g in jobs.groupby("fault_code"):          # descriptive, uses all months (no target to leak)
    v = np.zeros(len(FAMS))
    for n in g.need:
        for p in n: v[FAMS.index(fam[p])] += 1
    prof.append(v / max(1, v.sum()))
FC = sorted(jobs.fault_code.unique()); Xc = np.array(prof)
elbow, sil = [], []
for k in range(2, 10):
    km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(Xc)
    elbow.append(dict(k=k, inertia=float(km.inertia_))); sil.append(dict(k=k, silhouette=float(silhouette_score(Xc, km.labels_))))
print("elbow:", [round(e["inertia"], 3) for e in elbow]); print("silhouette:", [round(s["silhouette"], 3) for s in sil])
K = int(os.environ.get("UC19_K", 6))   # elbow bends at 6; silhouette keeps rising only because 29 points split into tiny groups; 6 kits is what a depot can manage
km = KMeans(n_clusters=K, n_init=50, random_state=0).fit(Xc)
seg_of = dict(zip(FC, km.labels_.tolist()))
jobs["segment"] = jobs.fault_code.map(seg_of)
print("K =", K)
for s in range(K):
    fs = [f for f in FC if seg_of[f] == s]
    print(s, [FAMS[i] + f" {km.cluster_centers_[s][i]:.2f}" for i in np.argsort(-km.cluster_centers_[s])[:3]], fs)

# ------------------------------------------------------------------ 3. predictions for every job (dashboard columns)
p_all = predict(jobs)
L_all = policy_lists(jobs, p_all)
jobs["model_part_probs"] = ["; ".join(f"{p}:{v:.2f}" for p, v in sorted(pr.items(), key=lambda x: -x[1])) for pr in p_all]
jobs["model_parts_list"] = ["; ".join(l) for l in L_all["model"]]
jobs["rule_kit"] = ["; ".join(l) for l in L_all["rule"]]
E = evaluate(jobs, L_all)
jobs["ftf_if_model_list"] = E["model"]["fixed"].astype(int)
jobs["ftf_if_rule_kit"] = E["rule"]["fixed"].astype(int)
jobs["split"] = np.where(jobs.is_test, "test", "train")
keep = [c for c in jobs.columns if c not in ("need", "miss", "is_test")]
jobs[keep].to_csv(f"{D}/service_jobs_with_predictions.csv", index=False)

# planner grid: every fault code x allowed model x age 0..14 x region
combos = jobs[["fault_code", "appliance_model"]].drop_duplicates().sort_values(["fault_code", "appliance_model"])
grid = []
for f, m in combos.itertuples(index=False):
    for a in range(15):
        for r in cats["region"]:
            grid.append(dict(fault_code=f, appliance_model=m, product_age_years=a, region=r))
grid = pd.DataFrame(grid); gp = predict(grid)

out = dict(
    test_months=TEST_MONTHS, train_months=[train.month.min(), train.month.max()], n_train=len(train), n_test=len(test),
    features=FEATURES, leakage=LEAKAGE, c_sv=C_SV, c_carry=C_CARRY, kit=KIT,
    policies=[dict(key=k, name=NAMES[k], **{m: (float(v) if m != "sv" else int(v)) for m, v in r.items() if m != "fixed"}) for k, r in R.items()],
    quality=quality, selection=selection, drivers=drivers, learned=learned, by_fault=by_fault,
    missed=sorted(missed.items(), key=lambda x: -x[1])[:10], over=sorted(over.items(), key=lambda x: -x[1])[:10], left=left,
    elbow=elbow, silhouette=sil, K=K, segment_of=seg_of, families=FAMS, centers=km.cluster_centers_.tolist(),
    rule_kit=rule_kit, thr=thr, grid=dict(keys=grid[["fault_code", "appliance_model", "product_age_years", "region"]].values.tolist(), probs=gp),
)
json.dump(out, open(f"{O}/model_results.json", "w"), ensure_ascii=False, default=float)

# charts for the note
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(8, 2.6))
ax[0].plot([e["k"] for e in elbow], [e["inertia"] for e in elbow], "o-", color="#2a78d6"); ax[0].set_title("Elbow (inertia)"); ax[0].set_xlabel("k")
ax[1].plot([s["k"] for s in sil], [s["silhouette"] for s in sil], "o-", color="#2a78d6"); ax[1].set_title("Silhouette"); ax[1].set_xlabel("k")
for a in ax: a.axvline(K, ls="--", color="#d03b3b", lw=1); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(f"{O}/elbow_silhouette.png", dpi=160)
print("done")
