"""Dummy service-jobs dataset for Arçelik AI use case 19:
Parts prediction before the technician leaves.

All data is synthetic. Seeded, so re-running gives the same files.

Phase 2: the data has REAL, documented relationships built in, so a model has
something to find (see RELATIONSHIPS below and data/README_data_dictionary.md):
  R1  appliance model changes which parts a fault code needs
      (inverter washers have no carbon brushes or belt; inverter fridges use an
      inverter board instead of a start relay; auto-dose dishwashers fail on the
      dosing pump and diverter; pyrolytic ovens break glass, not hinges; ...)
  R2  appliance age raises wear parts (bearings, brushes, belts, gaskets,
      compressor, AC capacitor) and new appliances fail more on electronics
  R3  region: hard water (İç Anadolu, Akdeniz, Güneydoğu, Doğu Anadolu) burns
      heating elements; humid coast (Karadeniz, Ege, Akdeniz, Marmara) corrodes
      AC boards; hot south (Akdeniz, Güneydoğu) needs more refrigerant
  R4  season (not a model feature): summer raises refrigerant jobs
"""
import numpy as np, pandas as pd, os

rng = np.random.default_rng(19)
OUT = os.path.dirname(os.path.abspath(__file__)) + "/data"
os.makedirs(OUT, exist_ok=True)

# ---------------- reference tables ----------------
# part_code: (name, assumed van stock rate, carrying cost tier)
# tier = what it costs to carry the part on a job where it turns out not to be needed
#        L = cheap/common 30 TL, M = mid 90 TL, H = expensive/bulky 300 TL
PARTS = {
 "P-WM-DP":  ("Drain pump (WM)", .92, "L"), "P-WM-FLT": ("Pump filter (WM)", .95, "L"), "P-WM-DH": ("Drain hose (WM)", .88, "L"),
 "P-WM-CB":  ("Carbon brushes", .93, "L"), "P-WM-MOT": ("Drive motor (WM)", .40, "H"), "P-WM-BLT": ("Drive belt (WM)", .90, "L"),
 "P-WM-MCB": ("Motor control board (WM)", .45, "H"), "P-WM-DG": ("Door gasket (WM)", .80, "M"), "P-WM-IH": ("Inlet hose", .94, "L"),
 "P-WM-TSK": ("Tub seal kit", .50, "M"), "P-WM-DD": ("Detergent drawer", .70, "L"), "P-WM-HE": ("Heating element (WM)", .88, "M"),
 "P-NTC":    ("NTC temperature sensor", .95, "L"), "P-WM-DL": ("Door lock (WM)", .93, "L"), "P-WM-DHN": ("Door handle (WM)", .75, "L"),
 "P-WM-MB":  ("Main control board (WM)", .38, "H"), "P-WM-DB": ("Display board (WM)", .45, "M"), "P-PWR": ("Power cable / EMI filter", .85, "L"),
 "P-WM-BRG": ("Drum bearing kit", .35, "H"), "P-WM-SA": ("Shock absorber pair", .82, "M"), "P-WM-CW": ("Counterweight bolt set", .90, "L"),
 "P-DW-DP":  ("Drain pump (DW)", .90, "L"), "P-DW-FS": ("Filter set (DW)", .93, "L"), "P-DW-WP": ("Wash pump (DW)", .62, "M"),
 "P-DW-SA":  ("Spray arm", .85, "L"), "P-DW-DV": ("Diverter valve", .55, "M"), "P-DW-AQ": ("Aquastop hose", .78, "L"),
 "P-DW-DS":  ("Door seal (DW)", .80, "L"), "P-FLS": ("Float switch", .88, "L"), "P-DW-HP": ("Heater pump (DW)", .58, "M"),
 "P-DW-MB":  ("Main control board (DW)", .40, "H"), "P-DW-DB": ("Display board (DW)", .48, "M"), "P-DW-ADP": ("Auto-dose pump (DW)", .40, "M"),
 "P-RF-CMP": ("Compressor (RF)", .25, "H"), "P-RF-SR": ("Start relay (RF)", .92, "L"), "P-GAS": ("Refrigerant recharge kit", .85, "M"),
 "P-RF-TH":  ("Thermostat (RF)", .88, "L"), "P-RF-INV": ("Inverter board (RF)", .35, "H"), "P-RF-DH": ("Defrost heater", .72, "M"),
 "P-RF-DS":  ("Defrost sensor", .90, "L"), "P-RF-EF": ("Evaporator fan", .70, "M"), "P-RF-DT": ("Drain tube heater", .80, "L"),
 "P-RF-WF":  ("Water filter (RF)", .75, "L"), "P-RF-CF": ("Condenser fan", .68, "M"), "P-RF-DG": ("Door gasket (RF)", .62, "M"),
 "P-RF-LED": ("LED lamp (RF)", .95, "L"), "P-RF-IM": ("Ice maker unit", .30, "H"), "P-RF-WV": ("Water inlet valve (RF)", .78, "L"),
 "P-OV-BE":  ("Bottom element (OV)", .80, "M"), "P-OV-TE": ("Top / grill element (OV)", .78, "M"), "P-OV-FE": ("Fan element (OV)", .75, "M"),
 "P-OV-FM":  ("Fan motor (OV)", .70, "M"), "P-OV-TH": ("Oven thermostat", .85, "L"), "P-OV-TS": ("Oven temperature sensor", .88, "L"),
 "P-OV-HG":  ("Door hinge (OV)", .82, "L"), "P-OV-GL": ("Inner door glass (OV)", .22, "H"),
 "P-DR-CU":  ("Condenser unit (DR)", .40, "H"), "P-DR-HE": ("Heating element (DR)", .80, "M"), "P-DR-HPM": ("Heat-pump module (DR)", .25, "H"),
 "P-DR-FM":  ("Fan motor (DR)", .62, "M"), "P-DR-BLT": ("Drive belt (DR)", .92, "L"), "P-DR-TN": ("Belt tensioner (DR)", .82, "L"),
 "P-DR-DP":  ("Drain pump (DR)", .78, "L"),
 "P-AC-CAP": ("Capacitor (AC)", .95, "L"), "P-AC-OPCB": ("Outdoor PCB (AC)", .35, "H"), "P-AC-IPCB": ("Indoor PCB (AC)", .42, "H"),
 "P-AC-CH":  ("Condensate hose", .95, "L"), "P-AC-DPAN": ("Drain pan (AC)", .50, "M"), "P-AC-CBL": ("Interconnect cable (AC)", .88, "L"),
 "P-AC-RC":  ("Remote control (AC)", .82, "L"), "P-AC-RB": ("Receiver board (AC)", .55, "M"),
}
FAMILY = {  # used by the unsupervised model
 "Pump / drain":   ["P-WM-DP", "P-WM-FLT", "P-WM-DH", "P-DW-DP", "P-DW-FS", "P-DW-WP", "P-DR-DP", "P-DW-ADP"],
 "Electronics":    ["P-WM-MCB", "P-WM-MB", "P-WM-DB", "P-DW-MB", "P-DW-DB", "P-RF-INV", "P-AC-OPCB", "P-AC-IPCB", "P-AC-RB", "P-AC-RC", "P-PWR", "P-AC-CBL"],
 "Motor / drive":  ["P-WM-CB", "P-WM-MOT", "P-WM-BLT", "P-OV-FM", "P-DR-FM", "P-DR-BLT", "P-DR-TN", "P-RF-EF", "P-RF-CF"],
 "Heating":        ["P-WM-HE", "P-DW-HP", "P-OV-BE", "P-OV-TE", "P-OV-FE", "P-DR-HE", "P-RF-DH", "P-RF-DT"],
 "Sensor / control": ["P-NTC", "P-RF-TH", "P-RF-DS", "P-OV-TH", "P-OV-TS", "P-FLS", "P-RF-SR", "P-AC-CAP"],
 "Seal / water":   ["P-WM-DG", "P-WM-IH", "P-WM-TSK", "P-WM-DD", "P-DW-SA", "P-DW-DV", "P-DW-AQ", "P-DW-DS", "P-RF-WF", "P-RF-WV", "P-RF-DG", "P-AC-CH", "P-AC-DPAN"],
 "Mechanical / door": ["P-WM-DL", "P-WM-DHN", "P-WM-BRG", "P-WM-SA", "P-WM-CW", "P-OV-HG", "P-OV-GL", "P-RF-LED", "P-RF-IM"],
 "Sealed system":  ["P-RF-CMP", "P-GAS", "P-DR-CU", "P-DR-HPM"],
}
PART_FAMILY = {p: f for f, ps in FAMILY.items() for p in ps}
assert set(PART_FAMILY) == set(PARTS), set(PARTS) ^ set(PART_FAMILY)

# appliance model series per category: (share, age scale) - newer platforms are younger
MODELS = {
 "Washing machine": {"WM Classic 7kg": (.45, 2.3), "WM SteamCure 9kg (inverter)": (.35, 1.5), "WM Compact 6kg": (.20, 2.1)},
 "Dishwasher":      {"DW Standard 60": (.50, 2.2), "DW AutoDose 60": (.30, 1.4), "DW Slim 45": (.20, 2.0)},
 "Refrigerator":    {"RF Classic 2-door": (.45, 2.6), "RF NoFrost Inverter": (.40, 1.6), "RF Side-by-Side": (.15, 1.8)},
 "Oven":            {"OV Multifunction": (.60, 2.2), "OV Pyrolytic": (.40, 1.7)},
 "Dryer":           {"DR Condenser": (.55, 2.2), "DR Heat-pump": (.45, 1.5)},
 "Air conditioner": {"AC On/Off 12k": (.40, 2.6), "AC Inverter 12k": (.40, 1.6), "AC Inverter 18k": (.20, 1.6)},
}

# fault_code: (category, description, default {part: prob}, extra non-part failure risk, allowed models or None)
FAULTS = {
 "WM-E01": ("Washing machine", "Not draining",            {"P-WM-DP": .70, "P-WM-FLT": .25, "P-WM-DH": .10}, 0.00, None),
 "WM-E02": ("Washing machine", "Drum not spinning",       {"P-WM-CB": .50, "P-WM-MOT": .15, "P-WM-BLT": .35, "P-WM-MCB": .08}, .03, None),
 "WM-E03": ("Washing machine", "Leaking water",           {"P-WM-DG": .50, "P-WM-IH": .20, "P-WM-TSK": .20, "P-WM-DD": .10}, .03, None),
 "WM-E04": ("Washing machine", "Not heating",             {"P-WM-HE": .65, "P-NTC": .40}, 0.00, None),
 "WM-E05": ("Washing machine", "Door will not lock/open", {"P-WM-DL": .80, "P-WM-DHN": .20}, 0.00, None),
 "WM-E06": ("Washing machine", "No power / electronic fault", {"P-WM-MB": .50, "P-WM-DB": .25, "P-PWR": .15}, .06, None),
 "WM-E07": ("Washing machine", "Noise / vibration",       {"P-WM-BRG": .45, "P-WM-SA": .40, "P-WM-CW": .10}, .02, None),
 "DW-E01": ("Dishwasher", "Not draining",                 {"P-DW-DP": .65, "P-DW-FS": .35}, 0.00, None),
 "DW-E02": ("Dishwasher", "Poor wash result",             {"P-DW-WP": .40, "P-DW-SA": .45, "P-DW-DV": .10}, .04, None),
 "DW-E03": ("Dishwasher", "Water leak / aquastop",        {"P-DW-AQ": .55, "P-DW-DS": .30, "P-FLS": .25}, .02, None),
 "DW-E04": ("Dishwasher", "Not heating",                  {"P-DW-HP": .60, "P-NTC": .35}, .01, None),
 "DW-E05": ("Dishwasher", "Control fault",                {"P-DW-MB": .60, "P-DW-DB": .25}, .05, None),
 "RF-E01": ("Refrigerator", "Not cooling",                {"P-RF-CMP": .25, "P-RF-SR": .55, "P-GAS": .30, "P-RF-TH": .25}, .06, None),
 "RF-E02": ("Refrigerator", "Frost build-up (No Frost)",  {"P-RF-DH": .55, "P-RF-DS": .40, "P-RF-EF": .20}, .03, ["RF NoFrost Inverter", "RF Side-by-Side"]),
 "RF-E03": ("Refrigerator", "Water inside cabinet",       {"P-RF-DT": .40, "P-RF-WF": .15}, .01, None),
 "RF-E04": ("Refrigerator", "Noisy fan",                  {"P-RF-EF": .60, "P-RF-CF": .40}, .01, None),
 "RF-E05": ("Refrigerator", "Door seal / light",          {"P-RF-DG": .55, "P-RF-LED": .35}, 0.00, None),
 "RF-E06": ("Refrigerator", "Ice maker not working",      {"P-RF-IM": .55, "P-RF-WV": .45}, .03, ["RF Side-by-Side"]),
 "OV-E01": ("Oven", "Not heating",                        {"P-OV-BE": .40, "P-OV-TE": .35, "P-OV-FE": .30}, .01, None),
 "OV-E02": ("Oven", "Fan not working",                    {"P-OV-FM": .75}, 0.00, None),
 "OV-E03": ("Oven", "Temperature wrong",                  {"P-OV-TH": .55, "P-OV-TS": .45}, .03, None),
 "OV-E04": ("Oven", "Door glass / hinge",                 {"P-OV-HG": .70, "P-OV-GL": .20}, 0.00, None),
 "DR-E01": ("Dryer", "Not drying",                        {"P-DR-CU": .40, "P-DR-HE": .40, "P-DR-FM": .25, "P-NTC": .20}, .05, None),
 "DR-E02": ("Dryer", "Drum not turning",                  {"P-DR-BLT": .70, "P-DR-TN": .30}, 0.00, None),
 "DR-E03": ("Dryer", "Water tank error",                  {"P-DR-DP": .65, "P-FLS": .35}, .01, None),
 "AC-E01": ("Air conditioner", "Not cooling",             {"P-GAS": .45, "P-AC-CAP": .55, "P-AC-OPCB": .05}, .04, None),
 "AC-E02": ("Air conditioner", "Water dripping indoors",  {"P-AC-CH": .55, "P-AC-DPAN": .25}, .01, None),
 "AC-E03": ("Air conditioner", "Communication error",     {"P-AC-IPCB": .35, "P-AC-OPCB": .30, "P-AC-CBL": .25}, .05, None),
 "AC-E04": ("Air conditioner", "No response to remote",   {"P-AC-RC": .50, "P-AC-RB": .45}, .02, None),
}
# R1: model overrides - the parts map for (fault code, model) replaces the default
MODEL_OVERRIDE = {
 ("WM-E02", "WM SteamCure 9kg (inverter)"): {"P-WM-MOT": .35, "P-WM-MCB": .55},              # direct drive: no brushes, no belt
 ("WM-E06", "WM SteamCure 9kg (inverter)"): {"P-WM-MB": .45, "P-WM-MCB": .35, "P-WM-DB": .20},
 ("DW-E02", "DW AutoDose 60"):              {"P-DW-ADP": .50, "P-DW-DV": .40, "P-DW-SA": .20},
 ("DW-E02", "DW Slim 45"):                  {"P-DW-SA": .60, "P-DW-WP": .30, "P-DW-DV": .10},
 ("DW-E05", "DW AutoDose 60"):              {"P-DW-MB": .70, "P-DW-DB": .20, "P-DW-ADP": .25},
 ("RF-E01", "RF NoFrost Inverter"):         {"P-RF-INV": .55, "P-RF-CMP": .20, "P-GAS": .30, "P-RF-DS": .10},  # no start relay / mech. thermostat
 ("RF-E01", "RF Side-by-Side"):             {"P-RF-INV": .50, "P-RF-CMP": .20, "P-GAS": .35},
 ("OV-E04", "OV Pyrolytic"):                {"P-OV-GL": .60, "P-OV-HG": .30},
 ("DR-E01", "DR Heat-pump"):                {"P-DR-HPM": .35, "P-DR-CU": .30, "P-DR-FM": .30, "P-NTC": .25},  # no heating element
 ("AC-E01", "AC Inverter 12k"):             {"P-GAS": .45, "P-AC-OPCB": .45, "P-AC-CAP": .05},
 ("AC-E01", "AC Inverter 18k"):             {"P-GAS": .50, "P-AC-OPCB": .45, "P-AC-CAP": .05},
}
WEAR = {"P-WM-CB", "P-WM-BRG", "P-WM-SA", "P-WM-DG", "P-WM-BLT", "P-WM-MOT", "P-WM-TSK", "P-RF-CMP", "P-RF-DG",
        "P-AC-CAP", "P-DR-BLT", "P-DR-TN", "P-OV-HG", "P-DW-WP"}
EARLY_ELEC = {"P-WM-MB", "P-WM-MCB", "P-WM-DB", "P-DW-MB", "P-DW-DB", "P-RF-INV", "P-AC-OPCB", "P-AC-IPCB", "P-AC-RB"}
HARD_WATER = {"İç Anadolu", "Akdeniz", "Güneydoğu Anadolu", "Doğu Anadolu"}
HUMID = {"Karadeniz", "Ege", "Akdeniz", "Marmara"}
HOT = {"Akdeniz", "Güneydoğu Anadolu"}

logit = lambda p: np.log(p / (1 - p)); sig = lambda x: 1 / (1 + np.exp(-x))
def part_probs(fc, model, age, region, month):
    pm = dict(MODEL_OVERRIDE.get((fc, model), FAULTS[fc][2]))
    out = {}
    for p, pr in pm.items():
        x = logit(pr)
        if p in WEAR: x += 0.22 * (age - 4)                                    # R2 wear with age
        if p in EARLY_ELEC: x += 0.9 if age <= 1 else -0.05 * age              # R2 early-life electronics
        if region in HARD_WATER and p in ("P-WM-HE", "P-DW-HP", "P-DR-HE"): x += 1.3   # R3 limescale
        if region in HARD_WATER and p == "P-NTC": x -= 0.6
        if region in HUMID and p in ("P-AC-IPCB", "P-AC-OPCB", "P-AC-CBL"): x += 0.8    # R3 humidity
        if region in HOT and p == "P-GAS": x += 0.8                             # R3 heat
        if month in (6, 7, 8) and p == "P-GAS": x += 0.4                       # R4 season
        out[p] = float(sig(x))
    return out

CATEGORY_MIX = {"Washing machine": .30, "Refrigerator": .24, "Dishwasher": .16, "Oven": .10, "Dryer": .07, "Air conditioner": .13}
REGIONS = {  # weight, van-stock modifier, extra lead days for missing parts, cities
 "Marmara":            (.30, +.04, 0, ["İstanbul", "Bursa", "Kocaeli"]),
 "İç Anadolu":         (.18, +.01, 1, ["Ankara", "Konya", "Kayseri"]),
 "Ege":                (.15, +.03, 0, ["İzmir", "Manisa", "Aydın"]),
 "Akdeniz":            (.14, .00, 1, ["Antalya", "Adana", "Mersin"]),
 "Karadeniz":          (.09, -.07, 2, ["Samsun", "Trabzon"]),
 "Güneydoğu Anadolu":  (.08, -.10, 3, ["Gaziantep", "Diyarbakır"]),
 "Doğu Anadolu":       (.06, -.13, 4, ["Erzurum", "Van"]),
}
BRANDS = {"Arçelik": .45, "Beko": .38, "Grundig": .10, "Altus": .07}
MONTHS = pd.period_range("2025-09", "2026-10", freq="M")   # 14 months
def season(cat, m):  # m = calendar month 1..12
    if cat == "Air conditioner": return [0.2,0.2,0.3,0.5,1.0,2.2,3.0,2.8,1.4,0.5,0.3,0.2][m-1]
    if cat == "Refrigerator":    return [0.85,0.85,0.9,0.95,1.05,1.3,1.5,1.45,1.15,1.0,0.9,0.85][m-1]
    if cat == "Oven":            return [1.1,1.0,1.0,0.95,0.9,0.85,0.85,0.85,0.95,1.05,1.15,1.25][m-1]
    return 1.0

techs = []
for reg, (w, *_ , cities) in REGIONS.items():
    n = max(3, round(w * 64))
    for i in range(n):
        techs.append(dict(technician_id=f"T-{len(techs)+1:03d}", region=reg, city=cities[i % len(cities)],
                          tenure_years=int(rng.integers(1, 16)), _skill=rng.normal(0, 0.035), _diag=rng.normal(0, 0.012)))
techs[5]["_skill"] -= .10; techs[5]["_diag"] += .03
techs[40]["_skill"] -= .08
techs[12]["_skill"] += .06
tech_df = pd.DataFrame(techs)
tech_by_region = {r: tech_df[tech_df.region == r].reset_index(drop=True) for r in REGIONS}
reg_names = list(REGIONS); reg_p = np.array([v[0] for v in REGIONS.values()]); reg_p /= reg_p.sum()

jobs, lines = [], []
jid = 0
for mi, per in enumerate(MONTHS):
    trend = 0.012 * mi / (len(MONTHS) - 1)
    for cat, cw in CATEGORY_MIX.items():
        n = rng.poisson(880 * cw * season(cat, per.month))
        mnames = list(MODELS[cat]); mp = np.array([MODELS[cat][m][0] for m in mnames])
        for _ in range(n):
            jid += 1
            reg = rng.choice(reg_names, p=reg_p)
            _, rmod, rlead, _c = REGIONS[reg]
            tt = tech_by_region[reg]; t = tt.iloc[int(rng.integers(len(tt)))]
            model = rng.choice(mnames, p=mp / mp.sum())
            faults = [f for f, v in FAULTS.items() if v[0] == cat and (v[4] is None or model in v[4])]
            fw = np.array([1.6 if f.endswith(("E01", "E02")) else 1.0 for f in faults])
            fc = rng.choice(faults, p=fw / fw.sum())
            fdesc, extra = FAULTS[fc][1], FAULTS[fc][3]
            brand = rng.choice(list(BRANDS), p=list(BRANDS.values()))
            age = int(min(14, rng.gamma(2.2, MODELS[cat][model][1])))
            day = int(rng.integers(1, per.days_in_month + 1))
            d1 = pd.Timestamp(per.year, per.month, day)
            probs = part_probs(fc, model, age, reg, per.month)
            needed = [p for p, pr in probs.items() if rng.random() < pr]
            missing = []
            for p in needed:
                stock = np.clip(PARTS[p][1] + 0.09 + rmod + t._skill + trend, 0.05, 0.99)
                on_van = rng.random() < stock
                if not on_van: missing.append(p)
                lines.append(dict(job_id=f"J{jid:06d}", part_code=p, part_name=PARTS[p][0], qty=2 if p == "P-WM-SA" else 1,
                                  on_van_first_visit="Y" if on_van else "N"))
            # non-part outcome is drawn for every job (so it is independent of the parts)
            r = rng.random()
            p_diag, p_fail, p_cust = 0.025 + t._diag + extra * .5, 0.015 + extra * .5, 0.015
            other = ("Wrong diagnosis" if r < p_diag else "Repair not successful" if r < p_diag + p_fail
                     else "Customer not available" if r < p_diag + p_fail + p_cust else "")
            reason = "Missing part" if missing else other
            ftf = reason == ""
            if reason == "Missing part":
                lead = int(rng.integers(2, 8)) + rlead + (3 if any(PARTS[p][1] < .4 for p in missing) else 0)
            elif reason: lead = int(rng.integers(1, 5))
            else: lead = 0
            jobs.append(dict(
                job_id=f"J{jid:06d}", first_visit_date=d1.date().isoformat(), month=str(per),
                region=reg, city=t.city, technician_id=t.technician_id, brand=brand, category=cat,
                appliance_model=model, fault_code=fc, fault_description=fdesc, product_age_years=age,
                warranty="In warranty" if age < 3 else "Out of warranty",
                parts_needed_count=len(needed), parts_needed="; ".join(needed), missing_parts="; ".join(missing),
                non_part_issue=other,
                first_time_fix=int(ftf), second_visit=int(not ftf), second_visit_reason=reason,
                second_visit_date=(d1 + pd.Timedelta(days=lead)).date().isoformat() if not ftf else "",
                days_to_resolve=lead))

jobs = pd.DataFrame(jobs).sort_values(["first_visit_date", "job_id"]).reset_index(drop=True)
lines = pd.DataFrame(lines)
parts = pd.DataFrame([dict(part_code=k, part_name=v[0], part_family=PART_FAMILY[k], assumed_van_stock_rate=v[1],
                           carry_cost_tier=v[2]) for k, v in PARTS.items()])
faults = pd.DataFrame([dict(fault_code=k, category=v[0], fault_description=v[1]) for k, v in FAULTS.items()])
models = pd.DataFrame([dict(appliance_model=m, category=c, share_in_category=v[0]) for c, d in MODELS.items() for m, v in d.items()])

jobs.to_csv(f"{OUT}/service_jobs.csv", index=False)
lines.to_csv(f"{OUT}/job_parts.csv", index=False)
parts.to_csv(f"{OUT}/parts_catalogue.csv", index=False)
faults.to_csv(f"{OUT}/fault_codes.csv", index=False)
models.to_csv(f"{OUT}/appliance_models.csv", index=False)
tech_df.drop(columns=["_skill", "_diag"]).to_csv(f"{OUT}/technicians.csv", index=False)
if __name__ == "__main__":
    print(len(jobs), "jobs,", len(lines), "part lines")
    print("FTF overall:", round(jobs.first_time_fix.mean() * 100, 1))
    print(jobs.groupby("fault_code").first_time_fix.mean().sort_values().round(3).head(10))
    print(jobs.second_visit_reason.value_counts())
    print(jobs.groupby("month").size().values)
