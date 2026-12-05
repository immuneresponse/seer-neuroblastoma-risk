(function () {
  "use strict";

  const PALETTE = [
    "#059669", // emerald
    "#0284c7", // blue
    "#d97706", // amber
    "#dc2626", // crimson
    "#7c3aed", // violet
    "#475569", // slate
  ];

  const RISK_META = {
    L: { label: "Low Risk", cls: "risk-L", color: "#059669" },
    I: { label: "Intermediate Risk", cls: "risk-I", color: "#d97706" },
    H: { label: "High Risk", cls: "risk-H", color: "#dc2626" },
  };

  const PRESETS = [
    {
      name: "Infant Thoracic Localized",
      age: "<1 year",
      stage: "Localized",
      site: "Thoracic",
      sex: "Female",
      race: "Non-Hispanic White",
    },
    {
      name: "Infant Adrenal Distant (MS/4S-like)",
      age: "<1 year",
      stage: "Distant",
      site: "Adrenal",
      sex: "Male",
      race: "Hispanic",
    },
    {
      name: "Toddler Adrenal Distant",
      age: "1-4 years",
      stage: "Distant",
      site: "Adrenal",
      sex: "Male",
      race: "Non-Hispanic White",
    },
    {
      name: "Older Child Metastatic",
      age: "10-14 years",
      stage: "Distant",
      site: "Adrenal",
      sex: "Male",
      race: "Non-Hispanic Black",
    },
  ];

  const state = {
    bundle: null,
    selection: {
      age: "<1 year",
      stage: "Localized",
      site: "Thoracic",
      sex: "Female",
      race: "Non-Hispanic White",
    },
    kmTab: "Risk Tertiles (Test Set, n=627)",
    kmShowCI: true,
    shapFeature: "stage",
  };

  function fmtP(p) {
    if (p === null || p === undefined || Number.isNaN(p)) return "—";
    if (p < 1e-4) return p.toExponential(2);
    return p.toFixed(4);
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
  }

  async function loadBundle() {
    if (window.SEER_NBS_BUNDLE) {
      return window.SEER_NBS_BUNDLE;
    }
    const resp = await fetch("data/model_bundle.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json();
  }

  function renderHeroKpis(meta) {
    const lgb = state.bundle.models[0];
    const testG = state.bundle.risk_km_test.groups;
    const kpis = [
      {
        label: "Cohort Size (SEER 2000–2022)",
        value: `${meta.unique_patients.toLocaleString()}`,
        note: `${meta.raw_rows.toLocaleString()} records · ${meta.duplicate_patients} duplicate IDs deduplicated`,
      },
      {
        label: "Harmonized Stage Coverage",
        value: `${meta.harmonized_stage_completeness_pct}%`,
        note: "Combined 2004+ + Summary 2000 + Historic A",
      },
      {
        label: "LightGBM Hold-Out Test AUC",
        value: lgb.test_auc.toFixed(3),
        note: `5-fold CV: ${lgb.cv_auc_mean.toFixed(3)} ± ${lgb.cv_auc_std.toFixed(3)} · Brier ${lgb.test_brier.toFixed(3)}`,
      },
      {
        label: "Test Risk Tier 5-Yr OS",
        value: `${testG["Low Risk"].km_5y}% / ${testG["High Risk"].km_5y}%`,
        note: `Low vs High Risk · Log-rank p = ${fmtP(state.bundle.risk_km_test.logrank_p)}`,
      },
      {
        label: "Observed 5-Yr KM OS (All)",
        value: `${meta.overall_km_5y_os}%`,
        note: `Cause-specific 5-yr survival: ${meta.overall_km_5y_css}%`,
      },
    ];
    const el = document.getElementById("hero-kpis");
    el.innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${esc(k.label)}</div>
        <div class="kpi-value">${esc(k.value)}</div>
        <div class="kpi-note">${esc(k.note)}</div>
      </div>`
      )
      .join("");
  }

  function renderCalculatorControls() {
    const orders = state.bundle.meta.feature_orders;
    const presetsEl = document.getElementById("preset-bar");
    presetsEl.innerHTML =
      `<span class="preset-label">Clinical Vignettes:</span>` +
      PRESETS.map(
        (p, idx) =>
          `<button type="button" class="btn-chip" data-preset="${idx}">${esc(p.name)}</button>`
      ).join("");

    presetsEl.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[Number(btn.dataset.preset)];
        state.selection = {
          age: p.age,
          stage: p.stage,
          site: p.site,
          sex: p.sex,
          race: p.race,
        };
        renderCalculatorControls();
        renderCalculatorOutput();
      });
    });

    const fields = [
      { key: "age", label: "Age at Diagnosis", hint: "SEER categorical recode", opts: orders.age_grp },
      { key: "stage", label: "Harmonized SEER Stage", hint: "94.3% non-missing", opts: orders.stage },
      { key: "site", label: "Primary Tumor Site", hint: "ICD-O-3 anatomic group", opts: orders.site_grp },
      { key: "sex", label: "Biological Sex", hint: "At diagnosis", opts: orders.Sex },
      { key: "race", label: "Race / Ethnicity", hint: "SEER origin recode", opts: orders.race_grp },
    ];

    const host = document.getElementById("calc-fields");
    host.innerHTML = fields
      .map(
        (f) => `
      <div class="field-group">
        <div class="field-label">
          <span>${esc(f.label)}</span>
          <span class="field-hint">${esc(f.hint)}</span>
        </div>
        <div class="pill-options">
          ${f.opts
            .map(
              (o) =>
                `<button type="button" class="pill-opt ${
                  state.selection[f.key] === o ? "active" : ""
                }" data-field="${f.key}" data-val="${esc(o)}">${esc(o)}</button>`
            )
            .join("")}
        </div>
      </div>`
      )
      .join("");

    host.querySelectorAll(".pill-opt").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selection[btn.dataset.field] = btn.dataset.val;
        renderCalculatorControls();
        renderCalculatorOutput();
      });
    });
  }

  function renderGaugeSvg(prob, color) {
    const pct = Math.round(prob * 1000) / 10;
    const r = 58;
    const cx = 78;
    const cy = 76;
    const circ = Math.PI * r;
    const dash = Math.max(0, Math.min(1, prob)) * circ;
    return `
      <svg viewBox="0 0 156 96" width="156" height="96" aria-label="Predicted 5-year survival gauge">
        <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}"
              fill="none" stroke="#e2e8f0" stroke-width="13" stroke-linecap="round"/>
        <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}"
              fill="none" stroke="${color}" stroke-width="13" stroke-linecap="round"
              stroke-dasharray="${dash.toFixed(1)} ${circ.toFixed(1)}"/>
        <text x="${cx}" y="${cy - 12}" text-anchor="middle" font-family="ui-monospace, monospace"
              font-size="24" font-weight="800" fill="#0f172a">${pct.toFixed(1)}%</text>
        <text x="${cx}" y="${cy + 7}" text-anchor="middle" font-size="10.5" font-weight="600"
              fill="#64748b">5-Yr Survival Prob</text>
      </svg>`;
  }

  function renderWaterfallSvg(profile) {
    const baseLogit = state.bundle.meta.base_logit;
    const baseProb = sigmoid(baseLogit);
    const names = [
      `Age: ${state.selection.age}`,
      `Stage: ${state.selection.stage}`,
      `Site: ${state.selection.site}`,
      `Sex: ${state.selection.sex}`,
      `Race: ${state.selection.race}`,
    ];
    const contribs = profile.s.map((v, i) => ({ name: names[i], shap: v }));
    contribs.sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap));

    let cur = baseLogit;
    const steps = contribs.map((c) => {
      const start = cur;
      const end = cur + c.shap;
      cur = end;
      return { ...c, start, end, probEnd: sigmoid(end) };
    });

    const allVals = [baseLogit, cur, ...steps.map((s) => s.start), ...steps.map((s) => s.end)];
    const minV = Math.min(...allVals, -1.2) - 0.35;
    const maxV = Math.max(...allVals, 2.8) + 0.35;

    const W = 560;
    const H = 250;
    const padL = 170;
    const padR = 112;
    const padT = 26;
    const padB = 34;
    const plotW = W - padL - padR;
    const xScale = (v) => padL + ((v - minV) / (maxV - minV)) * plotW;
    const rowH = (H - padT - padB) / (steps.length + 2);

    const baseX = xScale(baseLogit);
    const finalX = xScale(cur);

    let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Exact TreeSHAP waterfall plot">`;
    [-2, -1, 0, 1, 2, 3].forEach((tick) => {
      if (tick >= minV && tick <= maxV) {
        const tx = xScale(tick);
        svg += `<line x1="${tx}" y1="${padT}" x2="${tx}" y2="${H - padB}" stroke="${
          tick === 0 ? "#94a3b8" : "#eef2f6"
        }" stroke-dasharray="${tick === 0 ? "3,3" : "none"}" stroke-width="1"/>`;
        svg += `<text x="${tx}" y="${H - padB + 14}" text-anchor="middle" font-size="10" fill="#64748b" font-family="ui-monospace, monospace">${
          tick > 0 ? "+" + tick : tick
        }</text>`;
      }
    });
    svg += `<text x="${padL + plotW / 2}" y="${H - 4}" text-anchor="middle" font-size="10.5" fill="#64748b">SHAP Log-Odds Contribution to 5-Year Survival</text>`;

    const y0 = padT + rowH * 0.5;
    svg += `<text x="${padL - 8}" y="${y0 + 3}" text-anchor="end" font-size="11" font-weight="600" fill="#475569">Baseline E[f(x)]</text>`;
    svg += `<circle cx="${baseX}" cy="${y0}" r="4.5" fill="#475569"/>`;
    svg += `<text x="${W - padR + 8}" y="${y0 + 3}" font-size="10.5" font-family="ui-monospace, monospace" fill="#475569">${(
      baseProb * 100
    ).toFixed(1)}% (${baseLogit >= 0 ? "+" : ""}${baseLogit.toFixed(2)})</text>`;

    steps.forEach((s, idx) => {
      const yc = padT + rowH * (idx + 1.5);
      const x1 = xScale(s.start);
      const x2 = xScale(s.end);
      const bx = Math.min(x1, x2);
      const bw = Math.max(2, Math.abs(x2 - x1));
      const pos = s.shap >= 0;
      const fill = pos ? "#059669" : "#dc2626";
      const prevY = padT + rowH * (idx + 0.5);

      svg += `<line x1="${x1}" y1="${prevY + 6}" x2="${x1}" y2="${yc - 7}" stroke="#cbd5e1" stroke-dasharray="2,2" stroke-width="1"/>`;
      svg += `<text x="${padL - 8}" y="${yc + 3}" text-anchor="end" font-size="11" fill="#0f172a">${esc(
        s.name
      )}</text>`;
      svg += `<rect x="${bx}" y="${yc - 8}" width="${bw}" height="16" rx="3" fill="${fill}" opacity="0.88"/>`;
      const sign = pos ? "+" : "";
      svg += `<text x="${W - padR + 8}" y="${yc + 3}" font-size="10.5" font-weight="700" font-family="ui-monospace, monospace" fill="${fill}">${sign}${s.shap.toFixed(
        3
      )}</text>`;
    });

    const yf = padT + rowH * (steps.length + 1.5);
    const prevYf = padT + rowH * (steps.length + 0.5);
    svg += `<line x1="${finalX}" y1="${prevYf + 6}" x2="${finalX}" y2="${yf - 7}" stroke="#94a3b8" stroke-dasharray="2,2" stroke-width="1"/>`;
    svg += `<text x="${padL - 8}" y="${yf + 3}" text-anchor="end" font-size="11.5" font-weight="800" fill="#0b1f3a">Final Prediction f(x)</text>`;
    svg += `<circle cx="${finalX}" cy="${yf}" r="5" fill="#0b1f3a"/>`;
    svg += `<text x="${W - padR + 8}" y="${yf + 3}" font-size="11" font-weight="800" font-family="ui-monospace, monospace" fill="#0b1f3a">${(
      profile.p * 100
    ).toFixed(1)}% (${cur >= 0 ? "+" : ""}${cur.toFixed(2)})</text>`;

    svg += `</svg>`;
    return svg;
  }

  function renderCalculatorOutput() {
    const s = state.selection;
    const key = `${s.age}|${s.stage}|${s.site}|${s.sex}|${s.race}`;
    const prof = state.bundle.profiles[key];
    const rm = RISK_META[prof.r];
    const cut = state.bundle.meta.tertile_cutoffs;

    document.getElementById("calc-gauge").innerHTML = renderGaugeSvg(prof.p, rm.color);
    const pill = document.getElementById("calc-risk-pill");
    pill.className = `risk-pill ${rm.cls}`;
    pill.textContent = `${rm.label} (Tertile Cutoffs: Low ≥${Math.round(
      cut.low_min * 100
    )}%, High <${Math.round(cut.intermediate_min * 100)}%)`;

    document.getElementById("calc-consensus").innerHTML = `
      <div class="mini-stat">
        <div class="mini-stat-lbl">LightGBM (Primary)</div>
        <div class="mini-stat-val">${(prof.p * 100).toFixed(1)}%</div>
      </div>
      <div class="mini-stat">
        <div class="mini-stat-lbl">Random Forest (Bal)</div>
        <div class="mini-stat-val">${(prof.rf * 100).toFixed(1)}%</div>
      </div>
      <div class="mini-stat">
        <div class="mini-stat-lbl">Logistic Regression</div>
        <div class="mini-stat-val">${(prof.lr * 100).toFixed(1)}%</div>
      </div>`;

    const stratumKey = `${s.age}|${s.stage}|${s.site}`;
    const stratum = state.bundle.strata_stats[stratumKey];
    const strataEl = document.getElementById("calc-strata");
    if (stratum) {
      strataEl.innerHTML = `<strong>Empirical SEER Stratum (${esc(s.age)} · ${esc(
        s.stage
      )} · ${esc(s.site)}):</strong> <span class="mono">${
        stratum.n
      }</span> patients in SEER (2000–2022) with observed 5-year Kaplan–Meier OS of <strong class="mono">${
        stratum.km_5y
      }%</strong>.`;
    } else {
      strataEl.innerHTML = `<strong>Empirical SEER Stratum (${esc(s.age)} · ${esc(
        s.stage
      )} · ${esc(
        s.site
      )}):</strong> Fewer than 11 patients in this 3-way stratum (suppressed per SEER DUA); risk estimate relies on LightGBM generalized effects.`;
    }

    document.getElementById("shap-waterfall").innerHTML = renderWaterfallSvg(prof);
  }

  function exportCurrentProfileJson() {
    const s = state.selection;
    const key = `${s.age}|${s.stage}|${s.site}|${s.sex}|${s.race}`;
    const prof = state.bundle.profiles[key];
    const rm = RISK_META[prof.r];
    const payload = {
      model: "SEER Pediatric Neuroblastoma Diagnosis-Time LightGBM + TreeSHAP (2000-2022)",
      companion_system: "https://neuroblastoma.netlify.app/",
      inputs: { ...s },
      predictions: {
        risk_tier: rm.label,
        lightgbm_5yr_os_prob: prof.p,
        random_forest_5yr_os_prob: prof.rf,
        logistic_regression_5yr_os_prob: prof.lr,
      },
      shap_log_odds: {
        base_logit: state.bundle.meta.base_logit,
        age: prof.s[0],
        stage: prof.s[1],
        site: prof.s[2],
        sex: prof.s[3],
        race: prof.s[4],
      },
      disclaimer: "For epidemiological research only; SEER excludes MYCN, ploidy, and 11q biomarkers.",
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "seer_neuroblastoma_risk_profile.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function getKmDataset() {
    const b = state.bundle;
    if (state.kmTab === "Risk Tertiles (Test Set, n=627)") return b.risk_km_test;
    if (state.kmTab === "Risk Tertiles (Full Cohort, n=3,272)") return b.risk_km_full;
    return b.subgroup_km[state.kmTab];
  }

  function renderKmSection() {
    const tabs = [
      "Risk Tertiles (Test Set, n=627)",
      "Risk Tertiles (Full Cohort, n=3,272)",
      "Age Group",
      "Harmonized Stage",
      "Primary Site",
      "Race/Ethnicity",
      "Sex",
      "Diagnosis Era (2000-2022)",
    ];
    const tabHost = document.getElementById("km-tabs");
    tabHost.innerHTML = tabs
      .map(
        (t) =>
          `<button type="button" class="tab-btn ${
            state.kmTab === t ? "active" : ""
          }" data-kmtab="${esc(t)}">${esc(t)}</button>`
      )
      .join("");

    tabHost.querySelectorAll("[data-kmtab]").forEach((b) => {
      b.addEventListener("click", () => {
        state.kmTab = b.dataset.kmtab;
        renderKmSection();
      });
    });

    const ds = getKmDataset();
    document.getElementById("km-logrank").textContent = `Log-rank p = ${fmtP(ds.logrank_p)}`;

    const entries = Object.entries(ds.groups);
    const W = 700;
    const H = 340;
    const padL = 54;
    const padR = 16;
    const padT = 18;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const x = (m) => padL + (m / 120) * plotW;
    const y = (s) => padT + ((100 - s) / 100) * plotH;

    let svg = `<svg id="km-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Kaplan-Meier survival curves">`;

    [0, 20, 40, 60, 80, 100].forEach((val) => {
      const yy = y(val);
      svg += `<line x1="${padL}" y1="${yy}" x2="${W - padR}" y2="${yy}" stroke="#e9eef5" stroke-width="1"/>`;
      svg += `<text x="${padL - 8}" y="${yy + 3.5}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="ui-monospace, monospace">${val}%</text>`;
    });

    [0, 24, 48, 60, 84, 108, 120].forEach((m) => {
      const xx = x(m);
      const is60 = m === 60;
      svg += `<line x1="${xx}" y1="${padT}" x2="${xx}" y2="${H - padB}" stroke="${
        is60 ? "#94a3b8" : "#f1f5f9"
      }" stroke-dasharray="${is60 ? "4,4" : "none"}" stroke-width="1"/>`;
      svg += `<text x="${xx}" y="${H - padB + 16}" text-anchor="middle" font-size="10.5" fill="${
        is60 ? "#0f172a" : "#64748b"
      }" font-weight="${is60 ? "700" : "400"}" font-family="ui-monospace, monospace">${m}m</text>`;
    });
    svg += `<text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">Follow-Up Time (Months)</text>`;

    if (state.kmShowCI) {
      entries.forEach(([, g], idx) => {
        const col = PALETTE[idx % PALETTE.length];
        const ptsTop = g.months.map((m, i) => `${x(m).toFixed(1)},${y(g.ci_upper[i]).toFixed(1)}`);
        const ptsBot = g.months
          .slice()
          .reverse()
          .map((m, i) => {
            const ri = g.months.length - 1 - i;
            return `${x(m).toFixed(1)},${y(g.ci_lower[ri]).toFixed(1)}`;
          });
        svg += `<polygon points="${ptsTop.concat(ptsBot).join(" ")}" fill="${col}" opacity="0.12"/>`;
      });
    }

    entries.forEach(([, g], idx) => {
      const col = PALETTE[idx % PALETTE.length];
      let d = "";
      g.months.forEach((m, i) => {
        const xx = x(m).toFixed(1);
        const yy = y(g.survival[i]).toFixed(1);
        if (i === 0) {
          d += `M ${xx} ${yy}`;
        } else {
          const prevY = y(g.survival[i - 1]).toFixed(1);
          d += ` L ${xx} ${prevY} L ${xx} ${yy}`;
        }
      });
      svg += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.4"/>`;
    });

    svg += `<line id="km-crosshair" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="#0f172a" stroke-width="1" stroke-dasharray="2,2" visibility="hidden"/>`;
    svg += `<rect id="km-overlay" x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair"/>`;
    svg += `</svg>`;

    document.getElementById("km-chart").innerHTML = svg;

    document.getElementById("km-legend").innerHTML = entries
      .map(([name, g], idx) => {
        const col = PALETTE[idx % PALETTE.length];
        return `<span style="display:inline-flex;align-items:center;gap:6px;margin-right:14px;margin-bottom:4px;font-size:0.8rem;">
          <span style="width:12px;height:3px;background:${col};display:inline-block;border-radius:2px;"></span>
          <strong>${esc(name)}</strong>
          <span class="mono" style="color:#475569;">(n=${g.n.toLocaleString()}, 5-yr OS: ${g.km_5y}% [${g.km_5y_ci[0]}–${g.km_5y_ci[1]}%])</span>
        </span>`;
      })
      .join("");

    const monthsAtRisk = ["0", "24", "48", "60", "84", "108", "120"];
    document.getElementById("km-at-risk").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Stratum</th>
            ${monthsAtRisk.map((m) => `<th class="num">${m}m</th>`).join("")}
            <th class="num">5-Yr KM OS (95% CI)</th>
          </tr>
        </thead>
        <tbody>
          ${entries
            .map(([name, g], idx) => {
              const col = PALETTE[idx % PALETTE.length];
              return `<tr>
                <td><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${col};margin-right:6px;"></span><strong>${esc(
                name
              )}</strong></td>
                ${monthsAtRisk
                  .map((m) => {
                    const val = g.at_risk[m];
                    return `<td class="num">${typeof val === "number" ? val.toLocaleString() : esc(val)}</td>`;
                  })
                  .join("")}
                <td class="num"><strong>${g.km_5y}%</strong> (${g.km_5y_ci[0]}–${g.km_5y_ci[1]}%)</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

    const overlay = document.getElementById("km-overlay");
    const crosshair = document.getElementById("km-crosshair");
    const readout = document.getElementById("km-hover-readout");
    overlay.addEventListener("mousemove", (evt) => {
      const rect = overlay.getBoundingClientRect();
      const relX = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
      const stepIdx = Math.round((relX * 120) / 3);
      const monthSnap = stepIdx * 3;
      const cx = x(monthSnap);
      crosshair.setAttribute("x1", cx);
      crosshair.setAttribute("x2", cx);
      crosshair.setAttribute("visibility", "visible");
      const parts = entries.map(([name, g], idx) => {
        const col = PALETTE[idx % PALETTE.length];
        return `<span style="color:${col};font-weight:700;">${esc(name)}: ${g.survival[
          stepIdx
        ].toFixed(1)}%</span>`;
      });
      readout.innerHTML = `<span class="mono" style="font-weight:700;">Month ${monthSnap}:</span> ${parts.join(
        " &nbsp;|&nbsp; "
      )}`;
    });
    overlay.addEventListener("mouseleave", () => {
      crosshair.setAttribute("visibility", "hidden");
      readout.textContent = "Hover over the survival plot to inspect survival probability at any follow-up month.";
    });
  }

  function renderModelValidation() {
    const models = state.bundle.models;
    const W = 420;
    const H = 310;
    const pad = { l: 48, r: 16, t: 18, b: 40 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const rx = (v) => pad.l + v * pw;
    const ry = (v) => pad.t + (1 - v) * ph;

    let rocSvg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="ROC curve comparison">`;
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      rocSvg += `<line x1="${rx(t)}" y1="${pad.t}" x2="${rx(t)}" y2="${H - pad.b}" stroke="#f1f5f9"/>`;
      rocSvg += `<line x1="${pad.l}" y1="${ry(t)}" x2="${W - pad.r}" y2="${ry(t)}" stroke="#f1f5f9"/>`;
      rocSvg += `<text x="${rx(t)}" y="${H - pad.b + 15}" text-anchor="middle" font-size="10" fill="#64748b" font-family="ui-monospace, monospace">${t.toFixed(
        2
      )}</text>`;
      rocSvg += `<text x="${pad.l - 7}" y="${ry(t) + 3}" text-anchor="end" font-size="10" fill="#64748b" font-family="ui-monospace, monospace">${t.toFixed(
        2
      )}</text>`;
    });
    rocSvg += `<line x1="${rx(0)}" y1="${ry(0)}" x2="${rx(1)}" y2="${ry(
      1
    )}" stroke="#94a3b8" stroke-dasharray="4,4"/>`;
    const rocCols = ["#0d9488", "#0284c7", "#64748b", "#7c3aed"];
    models.forEach((m, idx) => {
      const pts = m.roc.fpr.map((fp, i) => `${rx(fp).toFixed(1)},${ry(m.roc.tpr[i]).toFixed(1)}`);
      rocSvg += `<polyline points="${pts.join(" ")}" fill="none" stroke="${
        rocCols[idx]
      }" stroke-width="${idx === 0 ? 2.6 : 1.8}" stroke-dasharray="${idx >= 2 ? "4,3" : "none"}"/>`;
    });
    rocSvg += `<text x="${pad.l + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="#475569">False Positive Rate (1 − Specificity)</text>`;
    rocSvg += `<text x="14" y="${pad.t + ph / 2}" text-anchor="middle" font-size="10.5" fill="#475569" transform="rotate(-90 14 ${
      pad.t + ph / 2
    })">True Positive Rate (Sensitivity)</text>`;
    rocSvg += `</svg>`;
    document.getElementById("roc-chart").innerHTML = rocSvg;

    document.getElementById("roc-legend").innerHTML = models
      .map(
        (m, idx) =>
          `<div style="display:flex;align-items:center;gap:6px;font-size:0.78rem;margin-bottom:3px;">
            <span style="width:14px;height:3px;background:${rocCols[idx]};display:inline-block;"></span>
            <strong>${esc(m.name)}:</strong>
            <span class="mono">Test AUC=${m.test_auc.toFixed(3)} · CV=${m.cv_auc_mean.toFixed(3)} · Brier=${m.test_brier.toFixed(3)}</span>
          </div>`
      )
      .join("");

    const cal = state.bundle.calibration;
    let calSvg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Calibration plot">`;
    [0.2, 0.4, 0.6, 0.8, 1.0].forEach((t) => {
      calSvg += `<line x1="${rx(t)}" y1="${pad.t}" x2="${rx(t)}" y2="${H - pad.b}" stroke="#f1f5f9"/>`;
      calSvg += `<line x1="${pad.l}" y1="${ry(t)}" x2="${W - pad.r}" y2="${ry(t)}" stroke="#f1f5f9"/>`;
      calSvg += `<text x="${rx(t)}" y="${H - pad.b + 15}" text-anchor="middle" font-size="10" fill="#64748b" font-family="ui-monospace, monospace">${Math.round(
        t * 100
      )}%</text>`;
      calSvg += `<text x="${pad.l - 7}" y="${ry(t) + 3}" text-anchor="end" font-size="10" fill="#64748b" font-family="ui-monospace, monospace">${Math.round(
        t * 100
      )}%</text>`;
    });
    calSvg += `<line x1="${rx(0)}" y1="${ry(0)}" x2="${rx(1)}" y2="${ry(
      1
    )}" stroke="#94a3b8" stroke-dasharray="4,4"/>`;
    const calPts = cal.pred.map((p, i) => `${rx(p).toFixed(1)},${ry(cal.obs[i]).toFixed(1)}`);
    calSvg += `<polyline points="${calPts.join(" ")}" fill="none" stroke="#0d9488" stroke-width="2.4"/>`;
    cal.pred.forEach((p, i) => {
      calSvg += `<circle cx="${rx(p)}" cy="${ry(cal.obs[i])}" r="4.5" fill="#0b1f3a" stroke="#fff" stroke-width="1.5"/>`;
    });
    calSvg += `<text x="${pad.l + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="#475569">Predicted 5-Year Survival Probability</text>`;
    calSvg += `<text x="14" y="${pad.t + ph / 2}" text-anchor="middle" font-size="10.5" fill="#475569" transform="rotate(-90 14 ${
      pad.t + ph / 2
    })">Observed 5-Year Survival Fraction</text>`;
    calSvg += `</svg>`;
    document.getElementById("cal-chart").innerHTML = calSvg;

    const shortModelName = (n) =>
      n
        .replace(" (Diagnosis-Time, Primary)", " (Dx, Primary)")
        .replace(" (Diagnosis-Time, Balanced)", " (Dx, Bal)")
        .replace(" (Diagnosis-Time)", " (Dx)")
        .replace(" (Full 11-Var)", " (11-Var)");

    document.getElementById("cindex-badge").textContent = `${state.bundle.meta.c_index_test.toFixed(
      3
    )} (Full: ${state.bundle.meta.c_index_full.toFixed(3)})`;

    document.getElementById("model-table").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th class="num">CV AUC</th>
            <th class="num">Test AUC</th>
            <th class="num">AP</th>
            <th class="num">Brier</th>
            <th class="num">Bal Acc</th>
            <th class="num">F1</th>
          </tr>
        </thead>
        <tbody>
          ${models
            .map(
              (m) => `<tr>
                <td><strong>${esc(shortModelName(m.name))}</strong></td>
                <td class="num">${m.cv_auc_mean.toFixed(3)} ± ${m.cv_auc_std.toFixed(2)}</td>
                <td class="num"><strong>${m.test_auc.toFixed(3)}</strong></td>
                <td class="num">${m.test_ap.toFixed(3)}</td>
                <td class="num">${m.test_brier.toFixed(3)}</td>
                <td class="num">${m.test_bal_acc.toFixed(3)}</td>
                <td class="num">${m.test_f1.toFixed(3)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    document.getElementById("cox-table").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Covariate (Test Set, n=627)</th>
            <th class="num">HR (95% CI)</th>
            <th class="num">p-value</th>
          </tr>
        </thead>
        <tbody>
          ${state.bundle.cox_multivariable
            .map(
              (c) => `<tr>
                <td><strong>${esc(c.covariate)}</strong></td>
                <td class="num">${c.hr.toFixed(3)} (${c.ci_low.toFixed(3)}–${c.ci_high.toFixed(3)})</td>
                <td class="num">${fmtP(c.p)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    const dca = state.bundle.dca;
    const minNb = -0.15;
    const maxNb = 0.25;
    const dx = (t) => pad.l + ((t - 0.05) / 0.50) * pw;
    const dy = (nb) => pad.t + ((maxNb - Math.max(minNb, Math.min(maxNb, nb))) / (maxNb - minNb)) * ph;

    let dcaSvg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Decision curve analysis">`;
    [-0.1, 0, 0.1, 0.2].forEach((nb) => {
      dcaSvg += `<line x1="${pad.l}" y1="${dy(nb)}" x2="${W - pad.r}" y2="${dy(nb)}" stroke="${
        nb === 0 ? "#94a3b8" : "#f1f5f9"
      }" stroke-dasharray="${nb === 0 ? "3,3" : "none"}"/>`;
      dcaSvg += `<text x="${pad.l - 7}" y="${dy(nb) + 3}" text-anchor="end" font-size="10" fill="#64748b" font-family="ui-monospace, monospace">${nb.toFixed(
        2
      )}</text>`;
    });
    [0.05, 0.15, 0.25, 0.35, 0.45, 0.55].forEach((t) => {
      dcaSvg += `<line x1="${dx(t)}" y1="${pad.t}" x2="${dx(t)}" y2="${H - pad.b}" stroke="#f1f5f9"/>`;
      dcaSvg += `<text x="${dx(t)}" y="${H - pad.b + 15}" text-anchor="middle" font-size="10" fill="#64748b" font-family="ui-monospace, monospace">${Math.round(
        t * 100
      )}%</text>`;
    });
    const dcaLine = (arr, col, dash) => {
      const pts = dca.thresholds.map((t, i) => `${dx(t).toFixed(1)},${dy(arr[i]).toFixed(1)}`);
      return `<polyline points="${pts.join(" ")}" fill="none" stroke="${col}" stroke-width="2.3" stroke-dasharray="${dash}"/>`;
    };
    dcaSvg += dcaLine(dca.treat_all, "#94a3b8", "4,3");
    dcaSvg += dcaLine(dca.stage_only, "#0284c7", "none");
    dcaSvg += dcaLine(dca.lgbm, "#0d9488", "none");
    dcaSvg += `<text x="${pad.l + pw / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="#475569">Mortality Risk Threshold Probability</text>`;
    dcaSvg += `<text x="14" y="${pad.t + ph / 2}" text-anchor="middle" font-size="10.5" fill="#475569" transform="rotate(-90 14 ${
      pad.t + ph / 2
    })">Net Benefit</text>`;
    dcaSvg += `</svg>`;
    document.getElementById("dca-chart").innerHTML = dcaSvg;
    document.getElementById("dca-legend").innerHTML = `
      <span style="margin-right:12px;"><span style="display:inline-block;width:12px;height:3px;background:#0d9488;margin-right:4px;"></span><strong>LightGBM</strong></span>
      <span style="margin-right:12px;"><span style="display:inline-block;width:12px;height:3px;background:#0284c7;margin-right:4px;"></span><strong>Stage-Only</strong></span>
      <span><span style="display:inline-block;width:12px;height:3px;background:#94a3b8;margin-right:4px;"></span>Treat All (dashed) · Treat None = 0.00</span>`;

    const ab = state.bundle.ablation_and_sensitivity;
    const vif = state.bundle.meta.vif_range;
    const rowsSens = [
      { k: "Full 5-Feature LightGBM (60m Test AUC)", v: state.bundle.models[0].test_auc.toFixed(3), note: "Diagnosis-time baseline" },
      { k: "Single-Feature Ablation: Stage Only", v: ab.single_feature_aucs.stage.toFixed(3), note: "Δ = −0.086 AUC vs full model" },
      { k: "Single-Feature Ablation: Age Only", v: ab.single_feature_aucs.age_grp.toFixed(3), note: "Δ = −0.104 AUC vs full model" },
      { k: "Single-Feature Ablation: Primary Site Only", v: ab.single_feature_aucs.site_grp.toFixed(3), note: "Δ = −0.160 AUC vs full model" },
      { k: "Time-Horizon Test AUC (12m / 36m / 60m)", v: `${ab.horizon_aucs["12m"].toFixed(3)} / ${ab.horizon_aucs["36m"].toFixed(3)} / ${ab.horizon_aucs["60m"].toFixed(3)}`, note: "Consistent 3–5 yr discrimination" },
      ...ab.sensitivity_runs.map((sr) => ({
        k: `Sensitivity: ${sr.cohort}`,
        v: sr.test_auc.toFixed(3),
        note: `N=${sr.n_total.toLocaleString()} total (${sr.n_ml.toLocaleString()} ML)`,
      })),
      { k: "Multicollinearity (Predictor VIF Range)", v: `${vif[0]} – ${vif[1]}`, note: "Well below VIF = 5 threshold" },
    ];
    document.getElementById("sensitivity-table").innerHTML = `
      <table>
        <thead>
          <tr><th>Evaluation / Sensitivity Check</th><th class="num">Metric</th><th>Notes</th></tr>
        </thead>
        <tbody>
          ${rowsSens
            .map(
              (r) => `<tr><td><strong>${esc(r.k)}</strong></td><td class="num"><strong>${esc(
                r.v
              )}</strong></td><td>${esc(r.note)}</td></tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderGlobalShapAndInteractions() {
    const sg = state.bundle.shap_global;
    const maxMean = Math.max(...sg.map((f) => f.mean_abs_shap));
    const barsEl = document.getElementById("shap-global-bars");
    barsEl.innerHTML = sg
      .map((f) => {
        const w = (f.mean_abs_shap / maxMean) * 100;
        const active = state.shapFeature === f.feature;
        return `<div style="margin-bottom:0.6rem;cursor:pointer;padding:0.45rem 0.6rem;border-radius:8px;border:1px solid ${
          active ? "#0d9488" : "transparent"
        };background:${active ? "#f0fdfa" : "transparent"}" data-shapf="${esc(f.feature)}">
          <div style="display:flex;justify-content:space-between;font-size:0.83rem;margin-bottom:4px;">
            <strong>${esc(f.label)}</strong>
            <span class="mono">mean |SHAP| = ${f.mean_abs_shap.toFixed(3)}</span>
          </div>
          <div style="height:10px;background:#e2e8f0;border-radius:999px;overflow:hidden;">
            <div style="width:${w.toFixed(1)}%;height:100%;background:${
          active ? "#0d9488" : "#16325b"
        };border-radius:999px;"></div>
          </div>
        </div>`;
      })
      .join("");

    barsEl.querySelectorAll("[data-shapf]").forEach((el) => {
      el.addEventListener("click", () => {
        state.shapFeature = el.dataset.shapf;
        renderGlobalShapAndInteractions();
      });
    });

    const sel = sg.find((f) => f.feature === state.shapFeature) || sg[0];
    const maxAbsCat = Math.max(...sel.categories.map((c) => Math.abs(c.mean_shap)), 0.5);
    document.getElementById("shap-cat-detail").innerHTML = `
      <div style="font-size:0.82rem;font-weight:700;color:#0b1f3a;margin-bottom:0.55rem;">
        Category-Level Mean SHAP Impact: ${esc(sel.label)} (Test Set)
      </div>
      <table>
        <thead>
          <tr>
            <th>Category</th>
            <th class="num">Test n</th>
            <th>Mean SHAP (Log-Odds)</th>
            <th class="num">Value</th>
          </tr>
        </thead>
        <tbody>
          ${sel.categories
            .map((c) => {
              const pos = c.mean_shap >= 0;
              const pct = Math.min(100, (Math.abs(c.mean_shap) / maxAbsCat) * 100);
              return `<tr>
                <td><strong>${esc(c.category)}</strong></td>
                <td class="num">${c.n_test === null ? "&lt;11" : c.n_test}</td>
                <td style="min-width:140px;">
                  <div style="height:8px;background:#f1f5f9;border-radius:999px;overflow:hidden;">
                    <div style="width:${pct.toFixed(1)}%;height:100%;background:${
                pos ? "#059669" : "#dc2626"
              };"></div>
                  </div>
                </td>
                <td class="num" style="color:${pos ? "#059669" : "#dc2626"};font-weight:700;">${
                pos ? "+" : ""
              }${c.mean_shap.toFixed(3)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

    const ages = state.bundle.meta.feature_orders.age_grp;
    const stages = ["Localized", "Regional", "Distant"];
    const cellMap = {};
    state.bundle.interaction_age_stage.forEach((r) => {
      cellMap[`${r.age_grp}|${r.stage}`] = r;
    });

    function colorForKm(km) {
      if (km >= 90) return "background:#d1fae5;color:#065f46;";
      if (km >= 75) return "background:#e0f2fe;color:#075985;";
      if (km >= 55) return "background:#fef3c7;color:#92400e;";
      return "background:#fee2e2;color:#991b1b;";
    }

    document.getElementById("age-stage-heatmap").innerHTML = `
      <table class="heatmap-grid">
        <thead>
          <tr>
            <th style="text-align:left;">Age Group</th>
            ${stages.map((s) => `<th>${esc(s)} Stage</th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${ages
            .map(
              (a) => `<tr>
                <td style="text-align:left;font-weight:700;color:#0f172a;background:#f8fafc;">${esc(
                  a
                )}</td>
                ${stages
                  .map((st) => {
                    const c = cellMap[`${a}|${st}`];
                    if (c.suppressed) {
                      return `<td style="background:#f1f5f9;color:#475569;">
                        <div class="hm-cell-val">Pred ${c.mean_pred_prob}%</div>
                        <div class="hm-cell-sub">n&lt;11 (SEER DUA)</div>
                        <div class="hm-cell-sub mono">SHAP<sub>stage</sub>=${
                          c.mean_stage_shap >= 0 ? "+" : ""
                        }${c.mean_stage_shap.toFixed(2)}</div>
                      </td>`;
                    }
                    return `<td style="${colorForKm(c.km_5y)}">
                      <div class="hm-cell-val">${c.km_5y}% OS</div>
                      <div class="hm-cell-sub">n=${c.n} · Pred ${c.mean_pred_prob}%</div>
                      <div class="hm-cell-sub mono">SHAP<sub>stage</sub>=${
                        c.mean_stage_shap >= 0 ? "+" : ""
                      }${c.mean_stage_shap.toFixed(2)}</div>
                    </td>`;
                  })
                  .join("")}
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderLiteratureContext() {
    document.getElementById("literature-table").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Prognostic Dimension</th>
            <th>Reference Cohort / Study</th>
            <th>Published Literature Finding</th>
            <th>SEER (2000–2022) Cohort Result</th>
          </tr>
        </thead>
        <tbody>
          ${state.bundle.literature_context
            .map(
              (b) => `<tr>
                <td><strong>${esc(b.dimension)}</strong></td>
                <td>${esc(b.study)}</td>
                <td>${esc(b.published_finding)}</td>
                <td><strong>${esc(b.cohort_result)}</strong></td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderCohortTable1() {
    const t1 = state.bundle.table1;
    const sections = [
      { title: "Age at Diagnosis (SEER Recode)", rows: t1.age },
      { title: "Sex", rows: t1.sex },
      { title: "Race / Ethnicity", rows: t1.race },
      { title: "Primary Tumor Site (ICD-O-3 Harmonized)", rows: t1.site },
      { title: "Harmonized SEER Stage", rows: t1.stage },
      { title: "Diagnosis Era (Epidemiology Only — Excluded from ML)", rows: t1.era },
    ];

    document.getElementById("table1-host").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Characteristic (N=${state.bundle.meta.unique_patients.toLocaleString()})</th>
            <th class="num">N (%)</th>
            <th class="num">95% CI</th>
            <th class="num">5-Yr OS (95% CI)</th>
            <th class="num">5-Yr CSS</th>
          </tr>
        </thead>
        <tbody>
          ${sections
            .map(
              (sec) => `
              <tr><td colspan="5" style="background:#f1f5f9;font-weight:800;color:#0b1f3a;">${esc(
                sec.title
              )}</td></tr>
              ${sec.rows
                .map(
                  (r) => `<tr>
                    <td style="padding-left:1.25rem;">${esc(r.label)}</td>
                    <td class="num">${r.n.toLocaleString()} (${r.pct.toFixed(1)}%)</td>
                    <td class="num">${r.ci_95[0].toFixed(1)}–${r.ci_95[1].toFixed(1)}%</td>
                    <td class="num"><strong>${r.km_5y.toFixed(1)}%</strong> (${r.km_5y_ci[0].toFixed(
                    1
                  )}–${r.km_5y_ci[1].toFixed(1)}%)</td>
                    <td class="num">${r.km_5y_css.toFixed(1)}%</td>
                  </tr>`
                )
                .join("")}`
            )
            .join("")}
        </tbody>
      </table>`;

    document.getElementById("bivariate-table").innerHTML = `
      <table>
        <thead>
          <tr><th>Association Pair</th><th class="num">&chi;&sup2; (dof)</th><th class="num">p-value</th></tr>
        </thead>
        <tbody>
          ${state.bundle.bivariate_tests
            .map(
              (bt) => `<tr>
                <td><strong>${esc(bt.pair)}</strong></td>
                <td class="num">${bt.chi2.toFixed(1)} (${bt.dof})</td>
                <td class="num">${fmtP(bt.p)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;

    const src = t1.stage_sources;
    const tot = Object.values(src).reduce((a, b) => a + b, 0);
    document.getElementById("stage-provenance").innerHTML = Object.entries(src)
      .map(
        ([k, v]) => `
        <div class="mini-stat">
          <div class="mini-stat-lbl">${esc(k)}</div>
          <div class="mini-stat-val">${v.toLocaleString()} (${((v / tot) * 100).toFixed(1)}%)</div>
        </div>`
      )
      .join("");
  }

  async function init() {
    try {
      state.bundle = await loadBundle();
      renderHeroKpis(state.bundle.meta);
      renderCalculatorControls();
      renderCalculatorOutput();

      document.getElementById("btn-print").addEventListener("click", () => window.print());
      document.getElementById("btn-export").addEventListener("click", exportCurrentProfileJson);

      document.getElementById("km-ci-toggle").addEventListener("change", (e) => {
        state.kmShowCI = e.target.checked;
        renderKmSection();
      });
      renderKmSection();
      renderModelValidation();
      renderGlobalShapAndInteractions();
      renderLiteratureContext();
      renderCohortTable1();
    } catch (err) {
      console.error(err);
      document.getElementById("app-error").textContent =
        "Failed to load data/model_bundle.json. Serve via a local web server or GitHub Pages.";
      document.getElementById("app-error").style.display = "block";
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
