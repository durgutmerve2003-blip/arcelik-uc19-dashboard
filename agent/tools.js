/* UC19 phase 3 - agent tools.
   Every number the agent gives comes from one of these functions. They read the dashboard's own
   bundled data (D: service_jobs_with_predictions.csv + model_results.json, packed by build.py) and the
   phase 2 parts model's prediction grid. Same definitions as the dashboard pages.
   Works in the browser (window.makeUC19Tools) and in Node (module.exports) for testing. */
(function (root) {
"use strict";
function makeUC19Tools(D) {
  const MR = D.M, MDL = D.models, MONTHS = D.months, REG = D.regions, F = D.faults, P = D.parts, RS = D.reasons, B = D.brands, CATS = D.cats, T = D.techs;
  const TEST = new Set(MR.test_months), MISSING = RS.indexOf("Missing part"), C_SV = MR.c_sv;
  const COST = MR.c_carry; // {L,M,H} TL
  const JOBS = D.jobs.map(a => {
    const kit = MR.rule_kit[a[8]] || [], ml = a[16], npi = a[15] === 1;
    return { num: a[0], id: "J" + String(a[0]).padStart(6, "0"), m: a[1], day: a[2], r: a[3], city: a[4], t: a[5], b: a[6], c: a[7], f: a[8], age: a[9],
      rs: a[10], days: a[11], need: a[12], miss: a[13], md: a[14], npi, ml, mp: a[17], ftf: a[10] === 0, war: a[9] < 3 ? 0 : 1, test: TEST.has(a[1]),
      fixRule: !npi && a[13].every(p => kit.includes(p)), fixModel: !npi && a[13].every(p => ml.includes(p)), seg: MR.segment_of[a[8]] };
  });
  const SRC_DATA = "service_jobs_with_predictions.csv (12,762 dummy jobs, Sep 2025 – Oct 2026)";
  const SRC_MODEL = "Phase 2 parts model (one logistic regression per part; inputs fault code, appliance model, age, region; trained on Sep 2025 – Jul 2026)";
  const SRC_TEST = "held-out test months Aug–Oct 2026 (set aside before training, as on the Model page)";
  const r1 = x => Math.round(x * 1000) / 10;              // share -> % with 1 decimal
  const norm = s => String(s ?? "").toLocaleLowerCase("tr").normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/ı/g, "i").replace(/[^a-z0-9]+/g, " ").trim();
  const err = (msg, extra) => ({ error: msg, ...extra });

  // ---------- name resolution (plain language -> codes) ----------
  function findFault(q) {
    if (q == null || q === "") return -1;
    const n = norm(q), byCode = F.findIndex(f => norm(f[0]) === n);
    if (byCode >= 0) return byCode;
    const hits = F.map((f, i) => [i, norm(f[0] + " " + f[1] + " " + f[2])]).filter(([, s]) => n.split(" ").every(w => s.includes(w)));
    return hits.length === 1 ? hits[0][0] : (hits.length > 1 ? -2 : -1);
  }
  function findModel(q) {
    if (q == null || q === "") return -1;
    const n = norm(q), exact = MDL.findIndex(m => norm(m) === n);
    if (exact >= 0) return exact;
    const hits = MDL.map((m, i) => [i, norm(m)]).filter(([, s]) => n.split(" ").every(w => s.includes(w)));
    return hits.length === 1 ? hits[0][0] : (hits.length > 1 ? -2 : -1);
  }
  function findRegion(q) {
    if (q == null || q === "") return -1;
    const n = norm(q); const i = REG.findIndex(r => norm(r) === n);
    return i >= 0 ? i : REG.findIndex(r => norm(r).startsWith(n) || n.startsWith(norm(r)));
  }
  function findPart(q) {
    if (q == null || q === "") return -1;
    const n = norm(q), byCode = P.findIndex(p => norm(p[0]) === n);
    if (byCode >= 0) return byCode;
    const hits = P.map((p, i) => [i, norm(p[0] + " " + p[1])]).filter(([, s]) => n.split(" ").every(w => s.includes(w)));
    return hits.length === 1 ? hits[0][0] : (hits.length > 1 ? -2 : -1);
  }
  function findSegment(q) {
    if (q == null || q === "") return -1;
    if (/^\d+$/.test(String(q).trim())) { const k = +q - 1; return k >= 0 && k < MR.segs.length ? k : -1; }
    const n = norm(q); return MR.segs.findIndex(s => norm(s.name).includes(n) || n.includes(norm(s.name)));
  }
  const candParts = q => P.map((p, i) => [i, norm(p[0] + " " + p[1])]).filter(([, s]) => norm(q).split(" ").every(w => s.includes(w))).map(([i]) => partInfo(i));
  const candFaults = q => F.map((f, i) => [i, norm(f.join(" "))]).filter(([, s]) => norm(q).split(" ").every(w => s.includes(w))).map(([i]) => F[i][0] + " " + F[i][1] + ": " + F[i][2]);
  const faultInfo = i => ({ fault_code: F[i][0], category: F[i][1], description: F[i][2], segment: MR.segs[MR.segment_of[i]].name });
  const partInfo = i => ({ part_code: P[i][0], part_name: P[i][1] });
  const modelsFor = fi => (MR.fault_models[fi] || []).map(m => MDL[m]);
  const monthIdx = s => { if (!s) return -1; const i = MONTHS.indexOf(String(s).slice(0, 7)); return i; };

  function resolveFilters(a) {
    const f = {}, used = {};
    if (a.fault_code) { const i = findFault(a.fault_code); if (i < 0) return err(i === -2 ? `"${a.fault_code}" matches several fault codes; use the code` : `Fault code "${a.fault_code}" is not in the data`, { valid_fault_codes: F.map(x => x[0]) }); f.f = i; used.fault_code = F[i][0]; }
    if (a.appliance_model) { const i = findModel(a.appliance_model); if (i < 0) return err(`Appliance model "${a.appliance_model}" is not in the data`, { valid_models: MDL }); f.md = i; used.appliance_model = MDL[i]; }
    if (a.region) { const i = findRegion(a.region); if (i < 0) return err(`Region "${a.region}" is not in the data`, { valid_regions: REG }); f.r = i; used.region = REG[i]; }
    if (a.brand) { const i = B.findIndex(x => norm(x) === norm(a.brand)); if (i < 0) return err(`Brand "${a.brand}" is not in the data`, { valid_brands: B }); f.b = i; used.brand = B[i]; }
    if (a.category) { const i = CATS.findIndex(x => norm(x) === norm(a.category) || norm(x).includes(norm(a.category))); if (i < 0) return err(`Category "${a.category}" is not in the data`, { valid_categories: CATS }); f.c = i; used.category = CATS[i]; }
    if (a.segment) { const i = findSegment(a.segment); if (i < 0) return err(`Segment "${a.segment}" not found`, { valid_segments: MR.segs.map((s, k) => `${k + 1}. ${s.name}`) }); f.seg = i; used.segment = MR.segs[i].name; }
    if (a.warranty) { const w = /out/i.test(a.warranty) ? 1 : 0; f.war = w; used.warranty = w ? "Out of warranty" : "In warranty"; }
    const lo = monthIdx(a.month_from), hi = monthIdx(a.month_to);
    if (a.month_from && lo < 0 || a.month_to && hi < 0) return err(`Months must be between ${MONTHS[0]} and ${MONTHS[MONTHS.length - 1]} (YYYY-MM)`);
    f.lo = lo < 0 ? 0 : lo; f.hi = hi < 0 ? MONTHS.length - 1 : hi;
    used.months = `${MONTHS[f.lo]} to ${MONTHS[f.hi]}`;
    return { f, used };
  }
  const pass = (j, f) => j.m >= f.lo && j.m <= f.hi && (f.f == null || j.f === f.f) && (f.md == null || j.md === f.md) && (f.r == null || j.r === f.r) &&
    (f.b == null || j.b === f.b) && (f.c == null || j.c === f.c) && (f.seg == null || j.seg === f.seg) && (f.war == null || j.war === f.war);

  function agg(rows) {
    const a = { jobs: rows.length, ftf: 0, sv: 0, svMiss: 0, missDays: 0, reasons: {} };
    for (const j of rows) { if (j.ftf) a.ftf++; else { a.sv++; a.reasons[RS[j.rs]] = (a.reasons[RS[j.rs]] || 0) + 1; } if (j.rs === MISSING) { a.svMiss++; a.missDays += j.days; } }
    return { jobs: a.jobs, first_time_fix_rate_pct: a.jobs ? r1(a.ftf / a.jobs) : null, second_visits: a.sv, second_visits_by_reason: a.reasons,
      missing_part_share_of_second_visits_pct: a.sv ? r1(a.svMiss / a.sv) : null, avg_days_lost_per_missing_part: a.svMiss ? Math.round(a.missDays / a.svMiss * 10) / 10 : null,
      cost_of_missing_part_visits_TL: a.svMiss * C_SV };
  }

  // ---------- tools ----------
  const tools = {
    search_catalog(a) {
      const n = norm(a.query), kind = a.kind || "any", out = {};
      const match = s => n.split(" ").every(w => norm(s).includes(w));
      if (kind === "any" || kind === "fault") out.fault_codes = F.map((f, i) => [f, i]).filter(([f]) => match(f.join(" "))).slice(0, 10).map(([, i]) => ({ ...faultInfo(i), appliance_models: modelsFor(i), jobs: JOBS.filter(j => j.f === i).length }));
      if (kind === "any" || kind === "part") out.parts = P.map((p, i) => [p, i]).filter(([p]) => match(p[0] + " " + p[1])).slice(0, 10).map(([p, i]) => ({ ...partInfo(i), van_stock_rate_pct: r1(p[2]), carry_cost_tier: MR.tier[i], carry_cost_TL: COST[MR.tier[i]], carry_threshold_pct: r1(MR.thr[i]) }));
      if (kind === "any" || kind === "model") out.appliance_models = MDL.map((m, i) => [m, i]).filter(([m, i]) => match(m + " " + CATS[D.model_cat[i]])).slice(0, 10).map(([m, i]) => ({ appliance_model: m, category: CATS[D.model_cat[i]] }));
      if (kind === "any" || kind === "region") out.regions = REG.filter(r => match(r));
      const nHits = Object.values(out).reduce((s, v) => s + v.length, 0);
      return { query: a.query, ...out, note: nHits ? undefined : `Nothing in the catalogue matches. The data has ${F.length} fault codes, ${P.length} parts, ${MDL.length} appliance models, ${REG.length} regions, ${B.length} brands.`,
        source: "fault_codes.csv, parts_catalogue.csv, appliance_models.csv (reference tables)" };
    },

    predict_parts(a) {
      const fi = findFault(a.fault_code); if (fi < 0) return err(fi === -2 ? `"${a.fault_code}" matches several fault codes; ask which one` : `Fault code "${a.fault_code}" is not in the data`, fi === -2 ? { candidates: candFaults(a.fault_code) } : { valid_fault_codes: F.map(x => x[0]) });
      const mi = findModel(a.appliance_model); if (mi < 0) return err(`Appliance model "${a.appliance_model}" is not in the data`, { models_seen_with_this_fault: modelsFor(fi) });
      const g = MR.grid[`${fi}|${mi}`];
      if (!g) return err(`${MDL[mi]} never had fault ${F[fi][0]} in the data, so the model has no prediction for this pair`, { models_seen_with_this_fault: modelsFor(fi) });
      const assumptions = [];
      let age = a.age_years;
      if (age == null || age === "") { const ages = JOBS.filter(j => j.f === fi && j.md === mi).map(j => j.age).sort((x, y) => x - y); age = ages[Math.floor(ages.length / 2)]; assumptions.push(`age not given: used the median age of these jobs (${age} years)`); }
      age = Math.round(+age); if (!(age >= 0 && age <= 14)) return err("The model was trained on appliances aged 0–14 years only; outside that it would be guessing");
      let regs;
      if (a.region) { const ri = findRegion(a.region); if (ri < 0) return err(`Region "${a.region}" is not in the data`, { valid_regions: REG }); regs = [ri]; }
      else { regs = REG.map((_, i) => i); assumptions.push("region not given: probabilities averaged over the 7 regions"); }
      const probs = {};
      for (const ri of regs) { const gr = g[ri]; if (!gr) continue; for (const p in gr) probs[p] = (probs[p] || 0) + gr[p][age] / 100 / regs.length; }
      const kit = MR.rule_kit[fi] || [];
      const parts = Object.entries(probs).map(([p, v]) => ({ ...partInfo(+p), probability_pct: r1(v), carry_threshold_pct: r1(MR.thr[p]), carry_cost_tier: MR.tier[p], on_model_list: v > MR.thr[p], in_phase1_kit: kit.includes(+p) }))
        .sort((x, y) => y.probability_pct - x.probability_pct);
      const hist = JOBS.filter(j => j.f === fi && j.md === mi);
      return { fault: faultInfo(fi), appliance_model: MDL[mi], age_years: age, region: a.region ? REG[regs[0]] : "all regions (average)", assumptions,
        parts, model_parts_list: parts.filter(p => p.on_model_list).map(p => p.part_name), phase1_kit: kit.map(p => P[p][1]),
        rule: "A part goes on the list when probability > its carry threshold = carry cost / (carry cost + 900 TL second-visit cost)",
        history: { jobs_with_this_fault_and_model: hist.length, actual_first_time_fix_pct: hist.length ? r1(hist.filter(j => j.ftf).length / hist.length) : null },
        source: SRC_MODEL + "; history from " + SRC_DATA };
    },

    first_time_fix(a) {
      const rf = resolveFilters(a); if (rf.error) return rf;
      const period = a.period === "all" ? "all" : "test";
      const rows = JOBS.filter(j => pass(j, rf.f) && (period === "all" || j.test));
      if (!rows.length) return err("No jobs match these filters" + (period === "test" ? " in the test months (Aug–Oct 2026); try period 'all'" : ""), { filters: rf.used });
      const n = rows.length, today = rows.filter(j => j.ftf).length, rule = rows.filter(j => j.fixRule).length, model = rows.filter(j => j.fixModel).length;
      const avg = k => Math.round(rows.reduce((s, j) => s + k(j).length, 0) / n * 100) / 100;
      return { filters: rf.used, period: period === "test" ? SRC_TEST : "all months (includes training months, so the model is not tested fairly here)", jobs: n,
        ftf_today_van_stock_only_pct: r1(today / n), ftf_with_phase1_van_kit_pct: r1(rule / n), ftf_with_model_parts_list_pct: r1(model / n),
        second_visits: { today: n - today, with_phase1_kit: n - rule, with_model_list: n - model },
        avg_parts_added: { phase1_kit: avg(j => MR.rule_kit[j.f] || []), model_list: avg(j => j.ml) },
        definition: "A job counts as fixed first time if every part missing from the van was on the list and there was no non-part issue (wrong diagnosis, failed repair, customer absent).",
        source: SRC_DATA + "; columns parts_needed, missing_parts, non_part_issue, model_parts_list, rule_kit" };
    },

    shared_parts(a) {
      const minShare = (a.min_share_pct ?? 5) / 100;
      const use = new Map(); // fault -> Map(part -> count)
      const nF = new Array(F.length).fill(0);
      for (const j of JOBS) { nF[j.f]++; if (!use.has(j.f)) use.set(j.f, new Map()); const u = use.get(j.f); for (const p of j.need) u.set(p, (u.get(p) || 0) + 1); }
      const setOf = fi => new Set([...(use.get(fi) || new Map())].filter(([, c]) => c / nF[fi] >= minShare).map(([p]) => p));
      if (a.part) {
        const pi = findPart(a.part); if (pi < 0) return err(pi === -2 ? `"${a.part}" matches several parts; ask which one or call again with a part code` : `Part "${a.part}" is not in the parts catalogue`, pi === -2 ? { candidates: candParts(a.part) } : {});
        const rows = F.map((_, fi) => ({ fi, c: (use.get(fi) || new Map()).get(pi) || 0 })).filter(x => x.c > 0).sort((x, y) => y.c / nF[y.fi] - x.c / nF[x.fi])
          .map(x => ({ ...faultInfo(x.fi), jobs_needing_part: x.c, share_of_fault_jobs_pct: r1(x.c / nF[x.fi]) }));
        return { part: partInfo(pi), fault_codes_using_it: rows, source: SRC_DATA + " (parts_needed column, all months)" };
      }
      const fi = findFault(a.fault_code); if (fi < 0) return err(fi === -2 ? `"${a.fault_code}" matches several fault codes; ask which one` : `Fault code "${a.fault_code}" is not in the data`, fi === -2 ? { candidates: candFaults(a.fault_code) } : { valid_fault_codes: F.map(x => x[0]) });
      const mine = setOf(fi);
      const own = [...mine].map(p => ({ ...partInfo(p), share_of_jobs_pct: r1(use.get(fi).get(p) / nF[fi]) })).sort((x, y) => y.share_of_jobs_pct - x.share_of_jobs_pct);
      const others = F.map((_, k) => k).filter(k => k !== fi).map(k => { const s = setOf(k), sh = [...mine].filter(p => s.has(p)); return { k, sh, jac: sh.length / new Set([...mine, ...s]).size }; })
        .filter(x => x.sh.length).sort((x, y) => y.jac - x.jac || y.sh.length - x.sh.length)
        .map(x => ({ ...faultInfo(x.k), shared_parts: x.sh.map(p => P[p][1]), overlap_pct: r1(x.jac) }));
      return { fault: faultInfo(fi), its_parts: own, fault_codes_sharing_parts: others,
        note: others.length ? undefined : "No other fault code uses any of these parts.",
        method: `A part counts for a fault code if it is needed in at least ${minShare * 100}% of that code's jobs. Overlap = shared parts / all parts of the two codes (Jaccard).`,
        source: SRC_DATA + " (parts_needed column, all months)" };
    },

    job_stats(a) {
      const rf = resolveFilters(a); if (rf.error) return rf;
      const rows = JOBS.filter(j => pass(j, rf.f));
      if (!rows.length) return err("No jobs match these filters", { filters: rf.used });
      const out = { filters: rf.used, overall: agg(rows), source: SRC_DATA };
      if (a.group_by) {
        const keyFns = { region: j => REG[j.r], brand: j => B[j.b], category: j => CATS[j.c], fault_code: j => F[j.f][0], appliance_model: j => MDL[j.md], month: j => MONTHS[j.m],
          technician: j => T[j.t][0], segment: j => MR.segs[j.seg].name, warranty: j => j.war ? "Out of warranty" : "In warranty" };
        const kf = keyFns[a.group_by]; if (!kf) return err(`group_by must be one of ${Object.keys(keyFns).join(", ")}`);
        const m = new Map(); for (const j of rows) { const k = kf(j); if (!m.has(k)) m.set(k, []); m.get(k).push(j); }
        const sortBy = a.sort_by || "first_time_fix_rate_pct", asc = a.sort_by ? a.order === "asc" : true;
        let g = [...m].map(([k, rs]) => { const s = agg(rs); return { [a.group_by]: k, ...(a.group_by === "fault_code" ? { description: F[findFault(k)][2] } : {}), jobs: s.jobs,
          first_time_fix_rate_pct: s.first_time_fix_rate_pct, second_visits: s.second_visits, missing_part_second_visits: s.second_visits_by_reason["Missing part"] || 0,
          flagged_ftf_below_70_with_30_jobs: s.jobs >= 30 && s.first_time_fix_rate_pct < 70 }; });
        if (!(sortBy in g[0])) return err(`sort_by must be one of jobs, first_time_fix_rate_pct, second_visits, missing_part_second_visits`);
        g.sort((x, y) => (asc ? 1 : -1) * (x[sortBy] - y[sortBy]));
        out.groups_total = g.length; out.groups = g.slice(0, Math.min(+a.top || 10, 30)); out.ranked_by = `${sortBy} ${asc ? "ascending" : "descending"}`;
      }
      return out;
    },

    get_job(a) {
      const n = parseInt(String(a.job_id || "").replace(/\D/g, ""), 10), j = JOBS.find(x => x.num === n);
      if (!j) return err(`Job "${a.job_id}" is not in the data (ids J000001–J${String(JOBS.length).padStart(6, "0")})`);
      return { job_id: j.id, date: `${MONTHS[j.m]}-${String(j.day).padStart(2, "0")}`, split: j.test ? "test" : "train", region: REG[j.r], city: D.cities[j.city], technician: T[j.t][0], brand: B[j.b],
        appliance_model: MDL[j.md], age_years: j.age, fault: faultInfo(j.f), parts_needed: j.need.map(p => P[p][1]), parts_missing_from_van: j.miss.map(p => P[p][1]),
        non_part_issue: j.npi, outcome: j.ftf ? "fixed on first visit" : `second visit: ${RS[j.rs]} (${j.days} days to resolve)`,
        model_probabilities: j.mp.map(([p, v]) => ({ part: P[p][1], probability_pct: v })), model_parts_list: j.ml.map(p => P[p][1]),
        model_list_would_fix_first_time: j.fixModel, phase1_kit_would_fix_first_time: j.fixRule, source: SRC_DATA + " (one row) and " + SRC_MODEL };
    },

    list_segments() {
      return { k: MR.K, chosen_by: "elbow + silhouette + business sense (6 kits a depot can manage)",
        segments: MR.segs.map((s, k) => { const rs = JOBS.filter(j => j.seg === k), tr = rs.filter(j => j.test);
          return { number: k + 1, name: s.name, fault_codes: F.map((f, i) => i).filter(i => MR.segment_of[i] === k).map(i => F[i][0] + " " + F[i][2]),
            part_family_mix: s.mix.map(([fam, v]) => `${fam} ${Math.round(v * 100)}%`), jobs: rs.length, actual_ftf_pct: r1(rs.filter(j => j.ftf).length / rs.length),
            test_ftf_today_pct: r1(tr.filter(j => j.ftf).length / tr.length), test_ftf_with_model_pct: r1(tr.filter(j => j.fixModel).length / tr.length), action: s.action }; }),
        source: "Phase 2 k-means segmentation of fault codes by part-family mix (model_results.json) + " + SRC_DATA };
    },
  };

  return {
    names: Object.keys(tools),
    run(name, args) {
      if (!tools[name]) return err(`Unknown tool ${name}`);
      try { return JSON.parse(JSON.stringify(tools[name](args || {}))); } catch (e) { return err("Tool failed: " + e.message); }
    },
  };
}
if (typeof module !== "undefined" && module.exports) module.exports = makeUC19Tools; else root.makeUC19Tools = makeUC19Tools;
})(typeof window !== "undefined" ? window : globalThis);
