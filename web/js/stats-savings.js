// Cloud cost equivalent: what the tokens you ran locally would have cost on
// cloud APIs. A rough list-price estimate from /api/prices (prices come from
// Fineprint's published table, or the bundled seed). Every dynamic value goes
// through esc(); setHTML() is the only sink.
import { $, esc, setHTML, api, toast } from "./core.js";

const WINDOWS = [["today", "TODAY"], ["7d", "7D"], ["30d", "30D"], ["all", "ALL"]];
let windowSel = "all", payload = null, settingsOpen = false, request = 0;
const KEY = "lf_sv_collapsed";
let collapsed = false;
try { collapsed = localStorage.getItem(KEY) === "1"; } catch {}

export function fmtUsd(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return "$0.00";
  if (v < 0.01) return "<$0.01";
  if (v >= 1000) return "$" + Math.round(v).toLocaleString("en-US");
  return "$" + v.toFixed(2);
}

function svHead(p, ui = {}) {
  const wins = WINDOWS.map(([k, l]) =>
    `<button class="chip${p.window === k ? " on" : ""}" data-sv-window="${esc(k)}">${l}</button>`).join("");
  const h = p.headline;
  const shut = !!ui.collapsed;
  return `<div class="sv-head">
    <button class="sv-tog" data-sv-collapse aria-expanded="${shut ? "false" : "true"}" aria-label="${shut ? "Expand" : "Collapse"} cloud cost panel" title="${shut ? "Expand" : "Collapse"}">${shut ? "&#9656;" : "&#9662;"}</button>
    <span class="sv-label">CLOUD COST EQUIVALENT //</span>
    <span class="sv-total">≈ <b>${esc(fmtUsd(h.usd))}</b> NOT SPENT</span>
    <span class="sv-vs" title="Headline price: ${esc(h.label)}">vs ${esc(h.label)}</span>
    ${shut ? "" : `<span class="sv-wins">${wins}</span>`}
  </div>`;
}

function svChips(p) {
  return p.chips.map(c => {
    const note = c.approx ? " · includes tokens priced at the earliest known price" : "";
    return `<span class="sv-chip ${c.tier === "flagship" ? "hi" : "lo"}" title="${esc(c.label)} · ${esc(c.tier)}${note}"><span class="sv-name">${esc(c.label)}</span><b>${esc(fmtUsd(c.usd))}</b></span>`;
  }).join("");
}

// "that's 14.2 months of <plan>": headline savings over a plan's monthly list
// price. Rotates through the plans that fit; null when none are worth a month.
export function planFact(usd, plans, tick = 0) {
  const v = Number(usd);
  const fits = (Array.isArray(plans) ? plans : [])
    .filter(p => Number(p.monthly_usd) > 0 && Number.isFinite(v) && v / p.monthly_usd >= 1);
  if (!fits.length) return null;
  const p = fits[tick % fits.length];
  const months = v / p.monthly_usd;
  return months >= 24 ? `${(months / 12).toFixed(1)} years of ${p.label}`
                      : `${months.toFixed(1)} months of ${p.label}`;
}

function svPlan(p) {
  const t = planFact(p.headline.usd, p.plans, Math.floor(Date.now() / 900000));
  return t ? `<span class="sv-fact" title="Headline savings divided by the plan's monthly list price">THAT'S ${esc(t)}</span>` : "";
}

function svFoot(p) {
  const src = p.source === "cached" ? "FINEPRINT" : "BUNDLED";
  return `<div class="sv-foot">
    <span class="sv-est" title="List prices, no cache or batch discounts. Prompt-cache hits are not counted locally, so this errs low.">ESTIMATE · LIST PRICES</span>
    <span>PRICES ${esc(src)} ${esc(p.updated)}</span>
    <button class="chip" data-sv-refresh title="Fetch the latest prices from Fineprint (one request; nothing about you is sent)">UPDATE</button>
    <label class="sv-auto"><input type="checkbox" data-sv-auto${p.refresh_enabled ? " checked" : ""}> AUTO-UPDATE WEEKLY</label>
    ${svPlan(p)}
  </div>`;
}

const opt = (value, label, selected) =>
  `<option value="${esc(value)}"${selected ? " selected" : ""}>${esc(label)}</option>`;

function svSettings(p, ui) {
  const s = p.settings;
  const vendors = [...new Set(p.models.map(m => m.vendor))];
  const headSel = `<select data-sv-headline aria-label="Headline price">${
    opt("", "AUTO (CHEAPEST FLAGSHIP)", !s.headline)}${
    p.models.map(m => opt(m.id, `${m.label} (${m.vendor})`, s.headline === m.id)).join("")}</select>`;
  const rows = vendors.map(v => {
    const pin = s.baselines[v] || "auto";
    return `<div class="sv-vrow"><label><input type="checkbox" data-sv-vendor="${esc(v)}"${s.hidden.includes(v) ? "" : " checked"}> ${esc(v)}</label>
      <select data-sv-baseline="${esc(v)}" aria-label="${esc(v)}: which price to show">${
      opt("auto", "BOTH TIERS", pin === "auto")}${
      p.models.filter(m => m.vendor === v).map(m => opt(m.id, m.label, pin === m.id)).join("")}</select></div>`;
  }).join("");
  return `<details class="sv-settings"${ui.open ? " open" : ""}>
    <summary aria-label="Price settings">&#9881; SETTINGS</summary>
    <div class="sv-set-body">
      <label class="sv-set-row">HEADLINE ${headSel}</label>
      ${rows}
    </div>
    ${svPaybackSettings(p)}
    </details>`;
}

function svPayback(p) {
  const m = p.payback;
  if (!m) return "";
  const done = m.pct >= 100;
  const pct = Math.max(0, done ? Math.round(m.pct) : Math.floor(m.pct));   // 99.6% must not read as paid off
  const bar = Math.min(100, pct);
  const status = done
    ? `PAID OFF${m.paid_off_on ? " " + esc(m.paid_off_on) : ""} · ${esc(fmtUsd(m.ahead))} AHEAD`
    : `${pct}% PAID OFF${m.eta_days ? ` · BREAK-EVEN IN ~${esc(m.eta_days)} DAYS` : ""}`;
  const basis = m.has_energy ? "AFTER ELECTRICITY" : "BEFORE ELECTRICITY";
  return `<div class="sv-pay">
    <div class="sv-pay-head"><span>${esc(m.gpus.join(" + "))} · ${esc(fmtUsd(m.paid))} PAID</span><span>${esc(fmtUsd(m.net))} EARNED BACK</span></div>
    <div class="sv-pay-bar" role="progressbar" aria-label="GPU payback" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${esc(pct)}" aria-valuetext="${esc(pct)}% paid off"><i style="width:${esc(bar)}%"></i></div>
    <div class="sv-pay-foot">${status} · ${basis} · AT ${esc(p.headline.label)} PRICES${m.since ? ` · SINCE ${esc(m.since)}` : ""}</div>
  </div>`;
}

function svPaybackSettings(p) {
  const s = p.payback_settings || {};
  const paid = s.paid || {};
  const names = [...new Set([...(p.gpu_names || []), ...Object.keys(paid)])];
  const rows = names.map(n => `<label class="sv-set-row">${esc(n)} $<input type="number" min="0" step="1" style="width:90px" data-sv-paid="${esc(n)}" aria-label="${esc(n)}: price you paid in dollars" placeholder="paid"${paid[n] ? ` value="${esc(paid[n])}"` : ""}></label>`).join("");
  return `<div class="sv-set-body" style="margin-top:8px">
    <div>GPU PAYBACK (OPTIONAL · STAYS ON THIS MACHINE)</div>
    ${rows || `<div>No GPU detected.</div>`}
    <label class="sv-set-row">BOUGHT ON <input type="date" data-sv-since aria-label="Purchase date"${s.since ? ` value="${esc(s.since)}"` : ""}></label>
    <label class="sv-set-row">ELECTRICITY $/kWh <input type="number" min="0" step="0.01" style="width:80px" data-sv-kwh aria-label="Electricity price per kilowatt-hour"${s.kwh_usd ? ` value="${esc(s.kwh_usd)}"` : ""}></label>
  </div>`;
}

export function renderSavings(p, ui = {}) {
  if (!p || p.error || !Array.isArray(p.chips) || !p.headline) return "";
  if (ui.collapsed) return `<div class="sv sv-shut">${svHead(p, ui)}</div>`;
  return `<div class="sv">
    ${svHead(p, ui)}
    <div class="sv-chips">${svChips(p)}</div>
    ${svFoot(p)}
    ${svPayback(p)}
    ${svSettings(p, ui)}
  </div>`;
}

export const savingsHtml = () => renderSavings(payload, {open: settingsOpen, collapsed});

// True while the user is working inside the panel's settings: the Stats tab
// skips its silent refresh then, because it would replace the inputs mid-edit.
const TYPING = new Set(["text", "number", "date", "search", "email", "url", "tel", "password"]);
export function savingsEditing() {
  const a = document.activeElement;
  if (!a || !a.closest || !a.closest("#stats-savings")) return false;
  if (a.tagName === "TEXTAREA") return true;
  if (a.tagName !== "INPUT") return false;       // select/button/checkbox: refocused after render
  return TYPING.has(a.type || "text") || a.value !== a.defaultValue;
}

function focusKey(el) {
  for (const a of el.attributes) if (a.name.startsWith("data-sv-")) return `[${a.name}="${CSS.escape(a.value)}"]`;
  return "";
}

export async function loadSavings() {
  const mine = ++request;
  if (!$("#stats-savings")) return;
  const p = await api("/api/prices?window=" + encodeURIComponent(windowSel)).catch(() => null);
  if (mine !== request || !$("#stats-savings")) return;
  payload = p && !p.error ? p : null;
  const slot = $("#stats-savings");
  const active = document.activeElement;
  const key = active && active.closest("#stats-savings") ? focusKey(active) : "";
  // a field being typed into keeps its drawer: re-render around it, not over it
  const drawer = savingsEditing() ? slot.querySelector(".sv-settings") : null;
  setHTML(slot, savingsHtml());
  if (drawer) { slot.querySelector(".sv-settings")?.replaceWith(drawer); active.focus?.({preventScroll: true}); }
  else if (key) $("#stats-savings " + key)?.focus({preventScroll: true});
}

async function save(body) {
  const r = await api("/api/prices/settings", body);
  if (r && r.error) toast(r.error, "err");
  await loadSavings();
}

// Wired once by delegation: the Stats view is fully re-rendered on every load.
export function initSavings(view) {
  view.addEventListener("click", async e => {
    if (e.target.closest("[data-sv-collapse]")) {
      collapsed = !collapsed;
      try { localStorage.setItem(KEY, collapsed ? "1" : "0"); } catch {}
      setHTML($("#stats-savings"), savingsHtml());
      $("#stats-savings [data-sv-collapse]")?.focus({preventScroll: true});
      return;
    }
    const w = e.target.closest("[data-sv-window]");
    if (w) { windowSel = w.dataset.svWindow; await loadSavings(); return; }
    if (e.target.closest("[data-sv-refresh]")) {
      const r = await api("/api/prices/refresh", {});
      toast((r && r.message) || "Price update finished", r && r.ok ? "ok" : "err");
      await loadSavings();
    }
  });
  view.addEventListener("toggle", e => {
    if (e.target.matches && e.target.matches("#stats-savings .sv-settings")) settingsOpen = e.target.open;
  }, true);
  view.addEventListener("change", e => {
    const t = e.target;
    if (!t.closest || !t.closest("#stats-savings")) return;
    const slot = $("#stats-savings");
    if (t.matches("[data-sv-auto]")) save({price_refresh: t.checked});
    else if (t.matches("[data-sv-headline]")) save({price_headline: t.value});
    else if (t.matches("[data-sv-vendor]")) {
      const hidden = [...slot.querySelectorAll("[data-sv-vendor]")]
        .filter(i => !i.checked).map(i => i.dataset.svVendor);
      save({price_hidden: hidden});
    } else if (t.matches("[data-sv-baseline]")) {
      const baselines = {};
      for (const s of slot.querySelectorAll("[data-sv-baseline]"))
        if (s.value !== "auto") baselines[s.dataset.svBaseline] = s.value;
      save({price_baselines: baselines});
    }
    else if (t.matches("[data-sv-paid], [data-sv-since], [data-sv-kwh]")) {
      const paid = {};
      for (const i of slot.querySelectorAll("[data-sv-paid]"))
        if (i.value !== "") paid[i.dataset.svPaid] = Number(i.value);
      save({payback: {paid, since: slot.querySelector("[data-sv-since]")?.value || "",
                      kwh_usd: Number(slot.querySelector("[data-sv-kwh]")?.value || 0)}});
    }
  });
}
