// Cloud cost equivalent: what the tokens you ran locally would have cost on
// cloud APIs. A rough list-price estimate from /api/prices (prices come from
// Fineprint's published table, or the bundled seed). Every dynamic value goes
// through esc(); setHTML() is the only sink.
import { $, esc, setHTML, api, toast } from "./core.js";

const WINDOWS = [["today", "TODAY"], ["7d", "7D"], ["30d", "30D"], ["all", "ALL"]];
let windowSel = "all", payload = null, settingsOpen = false, request = 0;

export function fmtUsd(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return "$0.00";
  if (v < 0.01) return "<$0.01";
  if (v >= 1000) return "$" + Math.round(v).toLocaleString("en-US");
  return "$" + v.toFixed(2);
}

function svHead(p) {
  const wins = WINDOWS.map(([k, l]) =>
    `<button class="chip${p.window === k ? " on" : ""}" data-sv-window="${esc(k)}">${l}</button>`).join("");
  const h = p.headline;
  return `<div class="sv-head">
    <span class="sv-label">CLOUD COST EQUIVALENT //</span>
    <span class="sv-total">≈ <b>${esc(fmtUsd(h.usd))}</b> NOT SPENT</span>
    <span class="sv-vs" title="Headline price: ${esc(h.label)}">vs ${esc(h.label)}</span>
    <span class="sv-wins">${wins}</span>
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
    </div></details>`;
}

export function renderSavings(p, ui = {}) {
  if (!p || p.error || !Array.isArray(p.chips) || !p.headline) return "";
  return `<div class="sv">
    ${svHead(p)}
    <div class="sv-chips">${svChips(p)}</div>
    ${svFoot(p)}
    ${svSettings(p, ui)}
  </div>`;
}

export const savingsHtml = () => renderSavings(payload, {open: settingsOpen});

// True while the user is working inside the panel's settings: the Stats tab
// skips its silent refresh then, because it would replace the inputs mid-edit.
export const savingsEditing = () =>
  !!document.activeElement?.closest?.("#stats-savings .sv-settings");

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
  const active = document.activeElement;
  const key = active && active.closest("#stats-savings") ? focusKey(active) : "";
  setHTML($("#stats-savings"), savingsHtml());
  if (key) $("#stats-savings " + key)?.focus({preventScroll: true});
}

async function save(body) {
  const r = await api("/api/prices/settings", body);
  if (r && r.error) toast(r.error, "err");
  await loadSavings();
}

// Wired once by delegation: the Stats view is fully re-rendered on every load.
export function initSavings(view) {
  view.addEventListener("click", async e => {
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
  });
}
