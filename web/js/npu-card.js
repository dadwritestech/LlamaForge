// Setup > AMD NPU card (FastFlowLM). Pure HTML builder so it is node-testable.
import { esc } from "./core.js";

export function npuCardHTML(p) {
  if (!p || !p.supported_os) return "";
  const head = `<h3>AMD NPU engine <span class="tag">preview</span></h3>`;
  if (p.simulated) {
    return `<section class="card" id="npu-card">${head}
      <p class="muted">Dev stand-in: <code>${esc(p.flm_path)}</code> fakes FastFlowLM and runs models on the CPU. Not an NPU.</p></section>`;
  }
  if (!p.present) {
    return `<section class="card" id="npu-card">${head}
      <p class="muted">No AMD NPU detected. This engine needs a Ryzen AI (XDNA2) NPU.</p></section>`;
  }
  const rows = [`<li>Device: ${esc(p.device)}</li>`,
    `<li>Driver: ${esc(p.driver || "unknown")} ${p.driver_ok ? "✓" :
      `✗ — need ${esc(p.driver_min)} or newer`}</li>`];
  rows.push(p.flm_path
    ? `<li>FastFlowLM ${esc(p.flm_version || "")} at <code>${esc(p.flm_path)}</code> ✓</li>`
    : `<li>FastFlowLM (<code>flm</code>) not found. Install it from the FastFlowLM releases page, or set the path in config (<code>flm_bin</code>).</li>`);
  const state = p.ready ? `<p class="ok">Ready — add an NPU model from the Models tab.</p>`
                        : `<p class="muted">Not ready yet.</p>`;
  return `<section class="card" id="npu-card">${head}<ul>${rows.join("")}</ul>${state}</section>`;
}
