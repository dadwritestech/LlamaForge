import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

let serial = 0;
async function loadSavings() {
  const core = await readFile(new URL("../web/js/core.js", import.meta.url), "utf8");
  const coreUrl = `data:text/javascript;base64,${Buffer.from(core).toString("base64")}`;
  const src = (await readFile(new URL("../web/js/stats-savings.js", import.meta.url), "utf8"))
    .replace('"./core.js"', `"${coreUrl}"`);
  return import(`data:text/javascript;base64,${Buffer.from(src).toString("base64")}#${++serial}`);
}

const chip = (id, label, tier, usd, extra = {}) => ({id, vendor: "acme", label, tier, usd, approx: false, ...extra});
const payload = (over = {}) => ({
  window: "all", updated: "2026-11-12", source: "cached", checked_at: 1, refresh_enabled: false,
  stale: false, totals: {prompt: 2_000_000, generated: 1_000_000},
  headline: chip("acme-big", "Acme Big", "flagship", 412.6),
  chips: [chip("acme-big", "Acme Big", "flagship", 412.6), chip("acme-mini", "Acme Mini", "budget", 12.5)],
  models: [{id: "acme-big", vendor: "acme", label: "Acme Big", tier: "flagship"},
           {id: "acme-mini", vendor: "acme", label: "Acme Mini", tier: "budget"}],
  plans: [], settings: {headline: "", baselines: {}, hidden: []},
  payback_settings: {}, gpu_names: [], payback: null, ...over,
});

test("fmtUsd reads like money", async () => {
  const { fmtUsd } = await loadSavings();
  assert.equal(fmtUsd(0), "$0.00");
  assert.equal(fmtUsd(0.004), "<$0.01");
  assert.equal(fmtUsd(12.5), "$12.50");
  assert.equal(fmtUsd(412.6), "$412.60");
  assert.equal(fmtUsd(1234.56), "$1,235");
  assert.equal(fmtUsd(-3), "$0.00");
  assert.equal(fmtUsd(NaN), "$0.00");
});

test("renders the headline, chips, window switch and footer", async () => {
  const { renderSavings } = await loadSavings();
  const html = renderSavings(payload());
  assert.match(html, /CLOUD COST EQUIVALENT/);
  assert.match(html, /≈ <b>\$412\.60<\/b> NOT SPENT/);
  assert.match(html, /vs Acme Big/);
  assert.match(html, /sv-chip hi[^>]*>[\s\S]*Acme Big[\s\S]*\$412\.60/);
  assert.match(html, /sv-chip lo[^>]*>[\s\S]*Acme Mini[\s\S]*\$12\.50/);
  assert.match(html, /data-sv-window="today"/);
  assert.match(html, /class="chip on" data-sv-window="all"/);
  assert.match(html, /PRICES FINEPRINT 2026-11-12/);
  assert.match(html, /data-sv-refresh/);
  assert.match(html, /data-sv-auto>/);                 // unchecked
  assert.match(html, /ESTIMATE/);
});

test("bundled source and the opt-in box state are shown", async () => {
  const { renderSavings } = await loadSavings();
  const html = renderSavings(payload({source: "bundled", refresh_enabled: true}));
  assert.match(html, /PRICES BUNDLED/);
  assert.match(html, /data-sv-auto checked>/);
});

test("model labels from the feed are escaped", async () => {
  const { renderSavings } = await loadSavings();
  const evil = `<img src=x onerror=alert(1)>`;
  const html = renderSavings(payload({
    headline: chip("a", evil, "flagship", 1),
    chips: [chip("a", evil, "flagship", 1)], updated: evil}));
  assert.ok(!html.includes("<img"), "raw tag leaked");
  assert.match(html, /&lt;img/);
});

test("an unusable payload renders nothing", async () => {
  const { renderSavings } = await loadSavings();
  assert.equal(renderSavings(null), "");
  assert.equal(renderSavings({error: "boom"}), "");
  assert.equal(renderSavings(payload({headline: null})), "");
});

test("settings drawer lists vendors, tiers and the current choices", async () => {
  const { renderSavings } = await loadSavings();
  const html = renderSavings(payload({
    settings: {headline: "acme-mini", baselines: {acme: "acme-big"}, hidden: ["other"]},
    models: [{id: "acme-big", vendor: "acme", label: "Acme Big", tier: "flagship"},
             {id: "acme-mini", vendor: "acme", label: "Acme Mini", tier: "budget"},
             {id: "o1", vendor: "other", label: "Other One", tier: "flagship"}],
  }), {open: true});
  assert.match(html, /<details class="sv-settings" open>/);
  assert.match(html, /aria-label="Price settings"/);
  assert.match(html, /<option value="acme-mini" selected>/);          // headline
  assert.match(html, /data-sv-vendor="acme" checked/);
  assert.ok(!/data-sv-vendor="other" checked/.test(html));            // hidden vendor
  assert.match(html, /data-sv-baseline="acme"[\s\S]*?<option value="acme-big" selected>/);
});

test("settings drawer is closed by default and escapes vendor names", async () => {
  const { renderSavings } = await loadSavings();
  const evil = `"><script>1</script>`;
  const html = renderSavings(payload({
    models: [{id: "x", vendor: evil, label: "X", tier: "flagship"}]}));
  assert.match(html, /<details class="sv-settings">/);
  assert.ok(!html.includes("<script>"));
});

test("planFact turns savings into plan-months", async () => {
  const { planFact } = await loadSavings();
  const plans = [{label: "Acme Plus", monthly_usd: 20}, {label: "Acme Max", monthly_usd: 100}];
  assert.equal(planFact(284, plans, 0), "14.2 months of Acme Plus");
  assert.equal(planFact(284, plans, 1), "2.8 months of Acme Max");
  assert.equal(planFact(284, plans, 2), "14.2 months of Acme Plus");      // wraps
  assert.equal(planFact(1000, [plans[0]], 0), "4.2 years of Acme Plus");  // >= 24 months
});

test("planFact is hidden below one month, with no plans, or on bad numbers", async () => {
  const { planFact } = await loadSavings();
  assert.equal(planFact(19.99, [{label: "A", monthly_usd: 20}], 0), null);
  assert.equal(planFact(500, [], 0), null);
  assert.equal(planFact(500, undefined, 0), null);
  assert.equal(planFact(NaN, [{label: "A", monthly_usd: 20}], 0), null);
  assert.equal(planFact(500, [{label: "A", monthly_usd: 0}], 0), null);
});

test("the footer shows the plan fact and escapes plan labels", async () => {
  const { renderSavings } = await loadSavings();
  const html = renderSavings(payload({plans: [{label: "<b>Plus</b>", monthly_usd: 20}]}));
  assert.match(html, /class="sv-fact"[^>]*>THAT'S 20\.6 months of &lt;b&gt;Plus&lt;\/b&gt;/);
  const none = renderSavings(payload({plans: []}));
  assert.ok(!none.includes("sv-fact"));
});

const meter = (over = {}) => ({paid: 1430, saved: 872, energy: 0, net: 872, pct: 61, ahead: 0,
  paid_off_on: null, eta_days: 41, gpus: ["RTX 5080"], since: "", has_energy: false, ...over});

test("payback bar shows percent, progress and break-even", async () => {
  const { renderSavings } = await loadSavings();
  const html = renderSavings(payload({payback: meter()}));
  assert.match(html, /role="progressbar"[^>]*aria-valuenow="61"/);
  assert.match(html, /RTX 5080 · \$1,430 PAID/);
  assert.match(html, /61% PAID OFF/);
  assert.match(html, /width:61%/);
  assert.match(html, /BREAK-EVEN IN ~41 DAYS/);
  assert.match(html, /BEFORE ELECTRICITY/);
});

test("payback bar once paid off shows the date and what is ahead", async () => {
  const { renderSavings } = await loadSavings();
  const html = renderSavings(payload({payback: meter({pct: 140, ahead: 572, net: 2002,
    paid_off_on: "2026-09-14", eta_days: null, has_energy: true})}));
  assert.match(html, /PAID OFF 2026-09-14 · \$572\.00 AHEAD/);
  assert.match(html, /width:100%/);                       // the bar caps at full
  assert.match(html, /AFTER ELECTRICITY/);
  assert.ok(!/BREAK-EVEN/.test(html));
});

test("no payback means no bar, but the settings still offer the inputs", async () => {
  const { renderSavings } = await loadSavings();
  const html = renderSavings(payload({gpu_names: ["RTX 5080", "RTX 5060 Ti"],
    payback_settings: {paid: {"Old GPU": 200}, since: "2026-09-01", kwh_usd: 0.15}}));
  assert.ok(!html.includes("sv-pay-bar"));
  assert.match(html, /data-sv-paid="RTX 5080"/);
  assert.match(html, /data-sv-paid="RTX 5060 Ti"/);
  assert.match(html, /data-sv-paid="Old GPU"[^>]*value="200"/);       // a saved GPU stays editable
  assert.match(html, /data-sv-since[^>]*value="2026-09-01"/);
  assert.match(html, /data-sv-kwh[^>]*value="0\.15"/);
});

test("GPU names are escaped in the bar and the inputs", async () => {
  const { renderSavings } = await loadSavings();
  const evil = `"><img src=x onerror=1>`;
  const html = renderSavings(payload({gpu_names: [evil], payback: meter({gpus: [evil]})}));
  assert.ok(!html.includes("<img"));
});

const withActive = async (el, fn) => {
  const old = globalThis.document;
  globalThis.document = {activeElement: el};
  try { return await fn(); } finally { globalThis.document = old; }
};
const field = (tag, type, extra = {}) => ({tagName: tag, type, value: "", defaultValue: "",
  closest: s => s === "#stats-savings" ? {} : null, ...extra});

test("only typing fields in the savings panel block a refresh", async () => {
  const { savingsEditing } = await loadSavings();
  assert.equal(await withActive(field("INPUT", "number"), savingsEditing), true);
  assert.equal(await withActive(field("INPUT", "date"), savingsEditing), true);
  assert.equal(await withActive(field("INPUT", "checkbox"), savingsEditing), false);
  assert.equal(await withActive(field("SELECT", "select-one"), savingsEditing), false);
  assert.equal(await withActive(field("BUTTON", "submit"), savingsEditing), false);
  assert.equal(await withActive(field("INPUT", "checkbox", {value: "on", defaultValue: ""}), savingsEditing), true);
  assert.equal(await withActive(field("INPUT", "number", {closest: () => null}), savingsEditing), false);
  assert.equal(await withActive(null, savingsEditing), false);
});

test("99.6% never displays as 100%", async () => {
  const { renderSavings } = await loadSavings();
  const html = renderSavings(payload({payback: meter({pct: 99.6})}));
  assert.match(html, /99% PAID OFF/);
  assert.match(html, /aria-valuenow="99"/);
});

test("paid off without a known date shows no dangling separator", async () => {
  const { renderSavings } = await loadSavings();
  const html = renderSavings(payload({payback: meter({pct: 120, ahead: 5, paid_off_on: null, eta_days: null})}));
  assert.match(html, /PAID OFF · \$5\.00 AHEAD/);
  assert.ok(!/PAID OFF  /.test(html));
});

test("collapsed keeps the headline and drops the body", async () => {
  const { renderSavings } = await loadSavings();
  const shut = renderSavings(payload(), {collapsed: true});
  assert.match(shut, /NOT SPENT/);
  assert.match(shut, /aria-expanded="false"/);
  assert.doesNotMatch(shut, /sv-chips|sv-foot|sv-settings|data-sv-window/);
  const open = renderSavings(payload(), {collapsed: false});
  assert.match(open, /aria-expanded="true"/);
  assert.match(open, /sv-chips/);
});
