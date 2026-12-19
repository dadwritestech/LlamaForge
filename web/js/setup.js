// Setup tab: prerequisites, detected hardware, drive scanning, startup options,
// LAN access, the agent-connect panel, and vLLM/WSL installation.
import { $, $$, esc, setHTML, api, toast, askYes } from "./core.js";
import { S, models, config as cfgOf } from "./state.js";
import { emit } from "./bus.js";
import { applyPool } from "./slots.js";
import * as elastic from "./elastic.js";
import { idleMarkup } from "./idle.js";
import { reclaimMarkup, gb } from "./reclaim.js";
import { npuCardHTML } from "./npu-card.js";

let vllmSetupPoll = null;
let setupGeneration = 0;
const setupCleanups = new Set();
let clearAgentSecret = () => {};

function setupViewActive(generation) {
  const view = $("#view-setup");
  return generation === setupGeneration &&
    Boolean(view && view.classList.contains("active"));
}

function registerSetupCleanup(generation, cleanup) {
  if (!setupViewActive(generation)) {
    cleanup();
    return () => {};
  }
  setupCleanups.add(cleanup);
  return () => setupCleanups.delete(cleanup);
}

function invalidateSetup() {
  setupGeneration += 1;
  const cleanups = [...setupCleanups];
  setupCleanups.clear();
  for (const cleanup of cleanups) cleanup();
  clearAgentSecret();
  clearAgentSecret = () => {};
  const out = $("#ac-out");
  if (out) setHTML(out, "");
  return setupGeneration;
}

export function leaveSetup() {
  invalidateSetup();
}

function pollVllmSetup() {
  clearInterval(vllmSetupPoll);
  const log = $("#vllm-setup-log"); if (log) log.style.display = "";
  const tick = async () => {
    const s = await api("/api/vllm/setup");
    const l = $("#vllm-setup-log");
    if (l) { l.textContent = s.setup_log||"idle"; l.scrollTop = l.scrollHeight; }
    const msg = $("#vllm-inst-msg");
    const job = s.setup_job || {};
    if (job.running) { if (msg) { msg.className = "msg work"; msg.textContent = "installing..."; } }
    else if (job.phase === "done") {
      if (msg) { msg.className = "msg ok"; msg.textContent = "installed"; }
      clearInterval(vllmSetupPoll); toast("vLLM installed", "ok"); setTimeout(loadSetup, 1200);
    } else if (job.phase === "failed") {
      if (msg) { msg.className = "msg err"; msg.textContent = "install failed - see log"; }
      clearInterval(vllmSetupPoll);
    }
  };
  tick();
  vllmSetupPoll = setInterval(tick, 2000);
}

function networkMarkup(net) {
  const local = net.access_scope === "local";
  const hasKey = Boolean(net.has_api_key);
  const initialAction = hasKey ? "keep" : (local ? "clear" : "generate");
  const checked = value => initialAction === value ? " checked" : "";
  const status = net.configured_security_status.replaceAll("_", " ");
  const remediation = net.remediation_required
    ? `${net.message || "The stored network configuration must be repaired."}${
        net.router_running
          ? " A listener occupies the configured port; its process identity and protection cannot be verified."
          : ""}`
    : "";
  const advisory = !net.remediation_required &&
    net.configured_security_status === "protected_legacy"
    ? (net.message || "Rotate this legacy API key when convenient.") : "";
  return `<section class="card" id="network-access" aria-labelledby="network-title">
    <h3 id="network-title">Network Access</h3>
    ${net.remediation_required ? `<div id="net-alert" class="net-alert" role="alert">
      ${esc(remediation)}
      <div class="actions">
        <button type="button" id="net-remediate-generate">Secure with a generated key</button>
        <button type="button" id="net-remediate-local">Return to local-only</button>
      </div>
    </div>` : ""}
    ${advisory ? `<div id="net-advisory" class="note">${esc(advisory)}</div>` : ""}
    <div class="net-observation">
      <p><b>Configured policy:</b> <span id="net-configured">${esc(status)}</span></p>
      <p><b>Configured endpoint:</b> <span id="net-configured-endpoint">http://${
        esc(net.host)}:${esc(net.port)}/</span></p>
      <p><b>Observed listener:</b> <span id="net-runtime">${
        net.router_running ? "listening on the configured port" : "not listening"}</span></p>
      <p class="note">A listening port does not prove process identity or authentication.
        Convenience LAN URL: <b id="net-convenience-url">http://${
          esc(net.lan_ip || "<lan-ip>")}:${esc(net.port)}/</b></p>
    </div>
    <fieldset id="net-scope-group" aria-describedby="net-scope-help net-apply-error">
      <legend>Access scope</legend>
      <label><input type="radio" name="net-scope" value="local"${
        local ? " checked" : ""}> This computer only — recommended</label>
      <label><input type="radio" name="net-scope" value="lan"${
        local ? "" : " checked"}> Devices on my local network</label>
      <p class="note" id="net-scope-help">LAN access always requires a usable API key. Local access without one still runs keyed, with a key LlamaForge generates; <b>Client config</b> hands it to your apps.</p>
    </fieldset>
    <fieldset id="net-auth-group" aria-describedby="net-auth-help net-apply-error">
      <legend>Authentication</legend>
      <label><input type="radio" name="net-key-action" value="keep"${
        checked("keep")} ${hasKey ? "" : "disabled"}> Keep the configured key</label>
      <label><input type="radio" name="net-key-action" value="generate"${
        checked("generate")}> Generate a new strong key</label>
      <label><input type="radio" name="net-key-action" value="replace"${
        checked("replace")}> Replace with a key I provide</label>
      <label><input type="radio" name="net-key-action" value="clear"${
        checked("clear")}> Remove the key (local-only)</label>
      <p class="note" id="net-auth-help">Blank input never means keep or remove.
        Rotating a key requires updating every router client after restart.</p>
      <div class="fld" id="net-replace-wrap" hidden>
        <label for="net-replace-key">Replacement API key</label>
        <input id="net-replace-key" type="password" autocomplete="new-password"
               minlength="32" maxlength="256"
               aria-describedby="net-replace-help net-apply-error">
        <div class="hint" id="net-replace-help">32–256 URL-safe characters:
          letters, digits, dot, underscore, tilde, or hyphen.</div>
      </div>
    </fieldset>
    <div class="actions">
      <button type="button" class="primary" id="net-apply"
              aria-describedby="net-apply-error">Apply &amp; Restart Router</button>
      <span id="net-status" class="msg" role="status" aria-live="polite"></span>
    </div>
    <div id="net-apply-error" class="note" role="alert" hidden></div>
    <div id="net-generated" class="net-generated" hidden>
      <div>Generated API key — copy it now</div>
      <code id="net-generated-display" aria-label="Generated API key masked">••••••••••••••••</code>
      <button type="button" id="net-reveal-generated" aria-pressed="false">Reveal for 30 seconds</button>
      <button type="button" id="net-copy-generated">Copy</button>
      <button type="button" id="net-dismiss-generated">Done</button>
      <div class="note">Copy does not render plaintext. Reveal expires after 30 seconds.
        Retry, Done, navigation, or Setup rerender clears this one-time value.</div>
    </div>
  </section>`;
}

function confirmNetworkChange(title, message, confirmLabel, generation) {
  return new Promise(resolve => {
    const root = $("#modal-root");
    const returnTo = document.activeElement;
    setHTML(root, `<dialog id="net-confirm" aria-labelledby="net-confirm-title"
      aria-describedby="net-confirm-message">
      <div class="modal">
        <h3 id="net-confirm-title">${esc(title)}</h3>
        <p id="net-confirm-message">${esc(message)}</p>
        <div class="actions">
          <button type="button" id="net-confirm-cancel">Cancel</button>
          <button type="button" class="primary" id="net-confirm-accept">${
            esc(confirmLabel)}</button>
        </div>
      </div>
    </dialog>`);
    const dialog = $("#net-confirm");
    const cancel = $("#net-confirm-cancel");
    const accept = $("#net-confirm-accept");
    let finished = false;
    let unregister = () => {};
    const finish = answer => {
      if (finished) return;
      finished = true;
      unregister();
      if (dialog.open) dialog.close();
      setHTML(root, "");
      if (returnTo && returnTo.isConnected && setupViewActive(generation)) {
        returnTo.focus();
      }
      resolve(answer);
    };
    cancel.onclick = () => finish(false);
    accept.onclick = () => finish(true);
    dialog.addEventListener("cancel", event => {
      event.preventDefault();
      finish(false);
    });
    dialog.addEventListener("keydown", event => {
      if (event.key !== "Tab") return;
      if (event.shiftKey && document.activeElement === cancel) {
        event.preventDefault();
        accept.focus();
      } else if (!event.shiftKey && document.activeElement === accept) {
        event.preventDefault();
        cancel.focus();
      }
    });
    dialog.showModal();
    cancel.focus();
    unregister = registerSetupCleanup(generation, () => finish(false));
  });
}

const STRONG_NETWORK_KEY = /^[A-Za-z0-9._~-]{32,256}$/;

function networkFailureMessage(scope, listenerObserved = false) {
  if (listenerObserved) {
    return scope === "lan"
      ? "A protected configuration was saved, but restart failed; a listener is present and its process identity and protection are not verified."
      : "The local-only configuration was saved, but restart failed; a listener is present and its process identity is not verified.";
  }
  return scope === "lan"
    ? "A protected configuration was saved, but the router is stopped; LAN protection is not currently active or verified."
    : "The local-only configuration was saved, but the router is stopped; its listener is not currently active or verified.";
}

async function pollNetworkRuntime(root, savedScope, generation) {
  const status = $("#net-status", root);
  const runtime = $("#net-runtime", root);
  const error = $("#net-apply-error", root);
  let latest = null;
  for (let attempt = 0; attempt < 10; attempt++) {
    if (!root.isConnected || !setupViewActive(generation)) return;
    let net;
    try {
      net = await api("/api/network");
    } catch (requestError) {
      break;
    }
    if (!root.isConnected || !setupViewActive(generation)) return;
    latest = net;
    runtime.textContent = net.router_running
      ? "listening on the configured port"
      : "not listening";
    if (net.router_running) {
      const protection = String(
        net.configured_security_status || "configured").replaceAll("_", " ");
      const endpointHost = net.access_scope === "lan"
        ? (net.lan_ip || "<LAN-IP>") : "127.0.0.1";
      status.className = "msg ok";
      status.textContent = `Saved ${protection} settings; listener observed at http://${
        endpointHost}:${net.port}/.`;
      return;
    }
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  if (root.isConnected && setupViewActive(generation)) {
    status.className = "msg";
    status.textContent = "";
    error.hidden = false;
    error.textContent = `${networkFailureMessage(latest?.access_scope || savedScope)} ` +
      "Check Router Log for the launch error, then retry Apply.";
  }
}

function wireNetwork(net, generation) {
  const root = $("#network-access");
  if (!root) return;
  const status = $("#net-status", root);
  const error = $("#net-apply-error", root);
  const apply = $("#net-apply", root);
  const replaceWrap = $("#net-replace-wrap", root);
  const replaceInput = $("#net-replace-key", root);
  const generatedPanel = $("#net-generated", root);
  const generatedDisplay = $("#net-generated-display", root);
  const generatedReveal = $("#net-reveal-generated", root);
  const generatedCopy = $("#net-copy-generated", root);
  const generatedDismiss = $("#net-dismiss-generated", root);

  const hideGeneratedPanel = () => {
    generatedDisplay.textContent = "";
    generatedDisplay.setAttribute("aria-label", "Generated API key cleared");
    generatedPanel.hidden = true;
    generatedDismiss.onclick = null;
  };
  let clearGenerated = hideGeneratedPanel;

  const installGeneratedSecret = rawSecret => {
    if (!root.isConnected || !setupViewActive(generation)) return;
    clearGenerated();
    const privateKey = {value: String(rawSecret)};
    let revealTimer = null;
    let observer = null;

    const destroy = () => {
      if (revealTimer !== null) clearTimeout(revealTimer);
      revealTimer = null;
      privateKey.value = "";
      generatedDisplay.textContent = "";
      generatedDisplay.setAttribute("aria-label", "Generated API key cleared");
      generatedReveal.onclick = null;
      generatedCopy.onclick = null;
      generatedDismiss.onclick = null;
      generatedReveal.disabled = true;
      generatedCopy.disabled = true;
      if (observer) observer.disconnect();
      generatedPanel.hidden = true;
      clearGenerated = hideGeneratedPanel;
    };

    const expire = () => {
      revealTimer = null;
      privateKey.value = "";
      generatedDisplay.textContent = "••••••••••••••••";
      generatedDisplay.setAttribute("aria-label", "Generated API key expired");
      generatedReveal.textContent = "Expired";
      generatedReveal.setAttribute("aria-pressed", "false");
      generatedReveal.disabled = true;
      generatedCopy.disabled = true;
      generatedReveal.onclick = null;
      generatedCopy.onclick = null;
      if (observer) observer.disconnect();
      generatedDismiss.onclick = hideGeneratedPanel;
      clearGenerated = hideGeneratedPanel;
    };

    generatedDisplay.textContent = "••••••••••••••••";
    generatedDisplay.setAttribute("aria-label", "Generated API key masked");
    generatedReveal.textContent = "Reveal for 30 seconds";
    generatedReveal.setAttribute("aria-pressed", "false");
    generatedReveal.disabled = false;
    generatedCopy.disabled = false;
    generatedPanel.hidden = false;

    generatedCopy.onclick = () => {
      if (!privateKey.value) return;
      navigator.clipboard.writeText(privateKey.value).then(() => {
        status.className = "msg ok";
        status.textContent = "Generated key copied.";
      });
    };
    generatedReveal.onclick = () => {
      if (!privateKey.value || revealTimer !== null) return;
      generatedDisplay.textContent = privateKey.value;
      generatedDisplay.setAttribute(
        "aria-label", "Generated API key revealed temporarily");
      generatedReveal.textContent = "Revealed — expires in 30 seconds";
      generatedReveal.setAttribute("aria-pressed", "true");
      generatedReveal.disabled = true;
      revealTimer = setTimeout(expire, 30_000);
    };
    generatedDismiss.onclick = destroy;
    observer = new MutationObserver(() => {
      const view = root.closest(".view");
      if (!root.isConnected || !view || !view.classList.contains("active") ||
          !setupViewActive(generation)) destroy();
    });
    observer.observe(document.body, {
      childList: true, subtree: true, attributes: true, attributeFilter: ["class"],
    });
    clearGenerated = destroy;
  };
  registerSetupCleanup(generation, () => {
    clearGenerated();
    replaceInput.value = "";
  });

  const scope = () => $('[name="net-scope"]:checked', root).value;
  const action = () => $('[name="net-key-action"]:checked', root).value;
  const chooseAction = value => {
    const radio = $(`[name="net-key-action"][value="${value}"]`, root);
    if (radio && !radio.disabled) radio.checked = true;
  };
  let invalidControl = null;
  const clearInvalid = () => {
    if (!invalidControl) return;
    invalidControl.removeAttribute("aria-invalid");
    invalidControl.removeAttribute("aria-errormessage");
    invalidControl = null;
  };
  const showError = (message, focus) => {
    clearInvalid();
    error.hidden = false;
    error.textContent = message;
    status.className = "msg";
    status.textContent = "";
    if (focus) {
      invalidControl = focus;
      focus.setAttribute("aria-invalid", "true");
      focus.setAttribute("aria-errormessage", "net-apply-error");
      focus.focus();
    }
  };
  const clearError = () => {
    clearInvalid();
    error.hidden = true;
    error.textContent = "";
  };
  const sync = () => {
    const lan = scope() === "lan";
    const clear = $('[name="net-key-action"][value="clear"]', root);
    clear.disabled = lan;
    if (lan && clear.checked) chooseAction(net.has_api_key ? "keep" : "generate");
    replaceWrap.hidden = action() !== "replace";
    clearError();
  };

  $$('[name="net-scope"], [name="net-key-action"]', root).forEach(
    control => control.onchange = sync);
  const localRemediation = $("#net-remediate-local", root);
  if (localRemediation) localRemediation.onclick = () => {
    $('[name="net-scope"][value="local"]', root).checked = true;
    sync();
    chooseAction(net.has_api_key ? "keep" : "clear");
    sync();
    apply.focus();
  };
  const generateRemediation = $("#net-remediate-generate", root);
  if (generateRemediation) generateRemediation.onclick = () => {
    $('[name="net-scope"][value="lan"]', root).checked = true;
    chooseAction("generate");
    sync();
    apply.focus();
  };

  apply.onclick = async () => {
    clearError();
    clearGenerated();
    const desiredScope = scope();
    const keyAction = action();
    if (desiredScope === "lan" && keyAction === "keep" && !net.has_api_key) {
      const generate = $('[name="net-key-action"][value="generate"]', root);
      showError("LAN access requires Generate or a valid replacement key.", generate);
      return;
    }
    if (desiredScope === "lan" && keyAction === "clear") {
      const generate = $('[name="net-key-action"][value="generate"]', root);
      showError("A key cannot be removed while LAN access is selected.", generate);
      return;
    }
    const body = {access_scope: desiredScope, key_action: keyAction};
    if (keyAction === "replace") {
      const replacement = replaceInput.value.trim();
      if (!STRONG_NETWORK_KEY.test(replacement)) {
        showError("Enter a 32–256 character URL-safe replacement key.",
                  replaceInput);
        return;
      }
      body.api_key = replacement;
      if (net.has_api_key && !await confirmNetworkChange(
          "Rotate router API key",
          "Existing clients will stop authenticating after restart until you update them.",
          "Rotate key", generation)) return;
    }
    if (keyAction === "generate" && net.has_api_key &&
        !await confirmNetworkChange(
          "Rotate router API key",
          "Generating a new key immediately invalidates the current key after restart.",
          "Generate and rotate", generation)) return;
    if (keyAction === "clear" && net.has_api_key && !await confirmNetworkChange(
        "Remove router API key",
        "Local clients will no longer need a key. LAN mode cannot run without one.",
        "Remove key", generation)) return;

    if (!setupViewActive(generation)) return;

    apply.disabled = true;
    status.className = "msg work";
    status.textContent = "Saving safe policy and restarting router...";
    try {
      const r = await api("/api/network", body);
      let issued = r.generated_api_key ? String(r.generated_api_key) : "";
      delete r.generated_api_key;
      if (!root.isConnected || !setupViewActive(generation)) {
        issued = "";
        return;
      }
      $("#net-configured", root).textContent =
        String(r.configured_security_status || "saved").replaceAll("_", " ");
      $("#net-configured-endpoint", root).textContent =
        `http://${r.host || ""}:${r.port == null ? "" : r.port}/`;
      net.has_api_key = Boolean(r.has_api_key);
      $('[name="net-key-action"][value="keep"]', root).disabled =
        !net.has_api_key;
      if (issued) {
        installGeneratedSecret(issued);
        issued = "";
      }
      if (!r.ok) {
        status.className = "msg";
        status.textContent = "";
        error.hidden = false;
        error.textContent = `${networkFailureMessage(
          r.access_scope, Boolean(r.router_running))} ${
          r.error || "Open Router Log for details, then retry Apply."}`;
        $("#net-runtime", root).textContent = r.router_running
          ? "listener present / not verified" : "not running / not verified";
        return;
      }
      await pollNetworkRuntime(root, r.access_scope, generation);
    } catch (requestError) {
      if (root.isConnected && setupViewActive(generation)) {
        showError("The network change could not be completed.", apply);
      }
    } finally {
      if (root.isConnected && setupViewActive(generation)) apply.disabled = false;
    }
  };
  sync();
}

/* ---------- multi-model ---------- */
// Read from the slots block of /api/state (the slot keys aren't in the public
// config). Changing one of POOL_KEYS restarts the router, which unloads every
// model, so the card sends only what changed and asks first when that bites.
const POOL_KEYS = ["multi_model", "slot_cap", "slot_autoload"];
const UP = new Set(["loaded", "sleeping", "loading"]);
const slotState = () => (S.STATE && S.STATE.slots) || null;

function slotsMarkup() {
  const sl = slotState();
  if (!sl) return "";
  const st = sl.settings || {}, [lo, hi] = sl.cap_range || [2, 4];
  const box = (id, on) => `<input type="checkbox" id="${id}" ${on ? "checked" : ""}>`;
  const num = (id, min, max, step, val, w) =>
    `<input id="${id}" type="number" min="${esc(min)}" max="${esc(max)}" step="${esc(step)}" value="${esc(val)}" style="width:${w}px">`;
  return `<div class="card" id="slots-card"><h3>Multi-model <span style="color:var(--dim);font-weight:normal;font-size:11px">(llama.cpp)</span></h3>
      ${sl.engine_ok ? "" : `<div class="slotnote warn"><b>Not with this engine:</b> ik_llama has no router mode, so several models at once needs llama.cpp. The settings are kept for when you switch back.</div>`}
      ${sl.restart_needed ? `<div class="slotnote warn"><b>On, but not running:</b> the router up now holds one model at a time. <button class="qbtn" id="mm-apply" title="restart the router with the multi-model pool; loaded models are unloaded">Restart router</button></div>` : ""}
      <div class="kv"><label class="k" for="mm-on">load several models at once</label><span class="v">${box("mm-on", st.multi_model)}</span></div>
      <div class="kv"><label class="k" for="mm-cap">at most this many</label><span class="v">${num("mm-cap", lo, hi, 1, st.slot_cap, 70)}</span></div>
      <div class="kv"><label class="k" for="mm-head">VRAM kept free per GPU (MiB)</label><span class="v">${num("mm-head", 0, 32768, 256, st.slot_headroom_mib, 90)}</span></div>
      <div class="kv"><label class="k" for="mm-auto">let client requests load models</label><span class="v">${box("mm-auto", st.slot_autoload)}</span></div>
      <div class="actions"><button id="mm-save">Save</button><span class="msg" id="mm-msg"></span></div>
      <div class="note">A model loads only when the VRAM math says it fits beside the ones already up, with the headroom above left free on every GPU it touches. The <b>main</b> model (the one you work with) gets the fastest GPU that fits; <b>workers</b> go on the GPUs the main doesn't use. Sizes are predicted from the GGUF until a load measures them.</div>
      <div class="note">Turning it on or off, the count, and client loading restart the router, which unloads every model; the headroom applies from the next load. With client loading on, a request for an unloaded model loads it without the VRAM check (llama.cpp drops the least recently used model when the count is full). On llama.cpp v0.8.0 and newer the router also keeps the headroom free itself: it drops the least recently used model when a new one would not fit, so a changed headroom restarts the router in that mode.</div>
    </div>`;
}

function gameStatusText(g) {
  if (!g || !g.enabled) return "off";
  if (!g.active) return "on · no game running";
  const n = (g.parked || []).length;
  return `${g.game} is running · ${n} model${n === 1 ? "" : "s"} unloaded until it closes`;
}

function gameMarkup() {
  const c = cfgOf(), g = (S.STATE && S.STATE.game_mode) || {};
  const keep = new Set(c.game_mode_keep || []);
  const box = (id, on) => `<input type="checkbox" id="${id}" ${on ? "checked" : ""}>`;
  const list = models();
  return `<div class="card" id="game-card"><h3>Game mode</h3>
      <div class="kv"><label class="k" for="gm-on">unload models while a game is running</label><span class="v">${box("gm-on", c.game_mode)}</span></div>
      <div class="kv"><label class="k" for="gm-restore">load them again when the game closes</label><span class="v">${box("gm-restore", c.game_mode_restore !== false)}</span></div>
      <div class="kv"><span class="k">now</span><span class="v ${g.active ? "warn" : ""}" id="gm-status">${esc(gameStatusText(g))}</span></div>
      <div class="kv"><span class="k">keep these loaded during games</span><span class="v">${keep.size || "none"}</span></div>
      ${list.length ? `<div class="gm-keep" style="max-height:180px;overflow:auto;margin:4px 0 10px;padding:4px 0">${list.map(m => `<label style="display:flex;gap:8px;align-items:center;padding:3px 0;cursor:pointer"><input type="checkbox" style="width:auto;margin:0" data-gm-keep="${esc(m.id)}" ${keep.has(m.id) ? "checked" : ""}><span>${esc(m.id)}</span></label>`).join("")}</div>`
        : `<div class="note">No models registered yet.</div>`}
      <div class="fld"><label for="gm-games">Also count these programs as games (one per line, e.g. eldenring.exe)</label>
        <textarea id="gm-games" rows="2" style="width:100%;resize:vertical" placeholder="eldenring.exe">${esc((c.game_mode_games || []).join("\n"))}</textarea></div>
      <div class="actions"><button id="gm-save">Save</button><span class="msg" id="gm-msg"></span></div>
      <div class="note">A game is anything running from a Steam, Epic, GOG, Xbox, Riot, EA or Ubisoft game folder, a program listed above, or (on Windows) an app in exclusive full screen. It checks every 5 seconds and waits for two sightings, so a launcher splash doesn't count; models come back about 15 seconds after the game closes. A model a client loads mid-game is unloaded too, unless it's on the list.</div>
    </div>`;
}

function wireGame(generation) {
  const save = $("#gm-save");
  if (!save) return;
  const msg = (t, c) => { const m = $("#gm-msg"); if (m) { m.className = "msg " + c; m.textContent = t; } };
  save.onclick = async () => {
    const body = {
      game_mode: $("#gm-on").checked,
      game_mode_restore: $("#gm-restore").checked,
      game_mode_keep: $$("[data-gm-keep]").filter(b => b.checked).map(b => b.dataset.gmKeep),
      game_mode_games: $("#gm-games").value.split("\n").map(x => x.trim()).filter(Boolean),
    };
    msg("saving...", "work");
    const r = await api("/api/config", body).catch(() => null);
    if (!setupViewActive(generation)) return;
    if (!r || !r.ok) return msg((r && r.error) || "save failed", "err");
    if (S.STATE) S.STATE.config = r.config;
    msg(body.game_mode ? `on · ${body.game_mode_keep.length} kept` : "off", "ok");
  };
}

function elasticMarkup() {
  const c = cfgOf(), e = (S.STATE && S.STATE.elastic) || {};
  const box = (id, on) => `<input type="checkbox" id="${id}" ${on ? "checked" : ""}>`;
  const headGb = ((c.elastic_headroom_mib ?? 1536) / 1024).toFixed(1);
  const gpu = elastic.gpuNote(S.STATE);
  return `<div class="card" id="elastic-card"><h3>Elastic VRAM</h3>
      <div class="note" style="margin-top:0">When another app needs your GPU, loaded models move layers to the CPU instead of being unloaded, and move back once the memory is free again. A moved model is slower. The conversation is kept when the router supports saving it.</div>
      ${gpu ? `<div class="slotnote warn">${esc(gpu)}</div>` : ""}
      <div class="kv"><label class="k" for="el-on">resize models when other apps need VRAM</label><span class="v">${box("el-on", c.elastic_vram)}</span></div>
      <div class="kv"><label class="k" for="el-grow">grow back automatically</label><span class="v">${box("el-grow", c.elastic_grow !== false)}</span></div>
      <div class="kv"><label class="k" for="el-keep">keep conversations across resizes</label><span class="v">${box("el-keep", c.elastic_keep_conversation !== false)}</span></div>
      <div class="kv"><label class="k" for="el-head">VRAM to keep free per GPU (GB)</label><span class="v"><input type="number" id="el-head" min="0.5" max="16" step="0.5" value="${esc(headGb)}" style="width:90px"></span></div>
      <div class="kv"><span class="k">now</span><span class="v ${elastic.statusWarn(e) ? "warn" : ""}" id="el-status">${esc(elastic.statusText(e, {grow: c.elastic_grow !== false}))}</span></div>
      <div id="el-log">${elastic.eventsMarkup(e)}</div>
      <div class="actions"><button id="el-save">Save</button><span class="msg" id="el-msg"></span></div>
      <div class="note">It checks every 5 seconds. A model shrinks after two checks with less than half the free VRAM above, and grows back after 30 seconds with room to spare (at least 2 minutes after the last change, longer if an app keeps taking the memory back). A resized model runs much slower: a 27B went from 23 to 4 tokens/s at 40 of 64 layers. A resize reloads the model, from a few seconds for a small one to about 20 for a 27B; requests in that window wait or fail.</div>
      <div class="note">Turning it off doesn't restore models at once: each one goes back to full size when it fits again, after the same cooldown. Not resized: models on a build of their own, ik_llama and vLLM. Context size, quant and cache type never change. Resizing starts at once; keeping conversations needs one router restart after turning it on (Network Access: <b>Apply &amp; Restart Router</b>), since LlamaForge gives the router a save folder (<b>--slot-save-path</b>) only while Elastic is on. The snapshot files are deleted right after each resize.</div>
    </div>`;
}

// The card is drawn from S.STATE, which only the Models tab's poll refreshes;
// while the card is up it polls /api/elastic itself so the status line and
// the log follow a resize. One interval per render: the generation's cleanup
// clears it on re-render and on leaving the tab.
function elasticLive(generation) {
  let logSig = JSON.stringify((S.STATE && S.STATE.elastic && S.STATE.elastic.events) || []), busy = false;
  const poll = setInterval(async () => {
    if (busy) return;
    if (!setupViewActive(generation) || !$("#elastic-card")) return clearInterval(poll);
    busy = true;
    const e = await api("/api/elastic").catch(() => null);
    busy = false;
    if (!setupViewActive(generation) || !e || e.error) return;
    if (S.STATE) S.STATE.elastic = e;
    const st = $("#el-status");
    if (st) {
      st.textContent = elastic.statusText(e, {grow: cfgOf().elastic_grow !== false});
      st.classList.toggle("warn", elastic.statusWarn(e));
    }
    const sig = JSON.stringify(e.events || []);
    if (sig !== logSig) { logSig = sig; setHTML($("#el-log"), elastic.eventsMarkup(e)); }
  }, 3000);
  registerSetupCleanup(generation, () => clearInterval(poll));
}

function wireElastic(generation) {
  const save = $("#el-save");
  if (!save) return;
  elasticLive(generation);
  const msg = (t, c) => { const m = $("#el-msg"); if (m) { m.className = "msg " + c; m.textContent = t; } };
  save.onclick = async () => {
    const gbVal = Number($("#el-head").value);
    if (!(gbVal >= 0.5 && gbVal <= 16)) return msg("keep 0.5-16 GB free", "err");
    const body = {
      elastic_vram: $("#el-on").checked,
      elastic_grow: $("#el-grow").checked,
      elastic_keep_conversation: $("#el-keep").checked,
      elastic_headroom_mib: Math.round(gbVal * 1024),
    };
    msg("saving...", "work");
    const r = await api("/api/config", body).catch(() => null);
    if (!setupViewActive(generation)) return;
    if (!r || !r.ok) return msg((r && r.error) || "save failed", "err");
    if (S.STATE) S.STATE.config = r.config;
    if (r.rejected) return msg(`refused: ${r.rejected.join(", ")}`, "err");
    const shrunk = ((S.STATE && S.STATE.elastic && S.STATE.elastic.models) || []).some(m => m.at > 0);
    msg(body.elastic_vram ? "on" : shrunk ? "off · resized models go back once they fit" : "off", "ok");
  };
}

// Start at login (service.py): a Startup-folder script on Windows, a systemd
// user unit on Linux, a launch agent on macOS. Takes effect at the next login.
async function wireLogin(generation) {
  const d = await api("/api/service").catch(() => null);
  const slot = $("#login-slot");
  if (!setupViewActive(generation) || !slot || !d) return;
  if (!d.supported) return setHTML(slot, `<div class="note">Start at login: ${esc(d.error || "not on this system")}.</div>`);
  setHTML(slot, `<div class="kv"><label class="k" for="login-on">start LlamaForge when you log in</label><span class="v"><input type="checkbox" id="login-on" ${d.on ? "checked" : ""}> <span class="msg" id="login-msg"></span></span></div>
      <div class="note">Starts the router and this dashboard in the background at login, without opening a browser; the dashboard still listens on this computer only. Turning it off doesn't stop a running copy.</div>`);
  const box = $("#login-on");
  box.onchange = async () => {
    const m = $("#login-msg");
    m.className = "msg work"; m.textContent = "saving...";
    const r = await api("/api/service", {on: box.checked}).catch(() => null);
    if (!setupViewActive(generation)) return;
    if (!r || !r.ok) { box.checked = !box.checked; m.className = "msg err"; m.textContent = (r && r.error) || "save failed"; return; }
    box.checked = r.on;
    m.className = "msg ok"; m.textContent = r.on ? "on · from your next login" : "off";
  };
}

async function wireIdle(generation) {
  const d = await api("/api/idle").catch(() => null);
  const slot = $("#idle-slot");
  if (!setupViewActive(generation) || !slot) return;
  setHTML(slot, idleMarkup(d));
  const save = $("#idle-save");
  if (!save) return;
  const msg = (t, c) => { const m = $("#idle-msg"); if (m) { m.className = "msg " + c; m.textContent = t; } };
  save.onclick = async () => {
    const n = Number($("#idle-min").value);
    if (!Number.isInteger(n) || n < 1 || n > 1440) return msg("1-1440 minutes", "err");
    const minutes = $("#idle-on").checked ? n : 0;
    msg("saving...", "work");
    const r = await api("/api/idle", {minutes}).catch(() => null);
    if (!setupViewActive(generation)) return;
    if (!r || !r.ok) return msg((r && r.error) || "save failed", "err");
    msg(r.warning ? r.warning : r.minutes ? `on · after ${r.minutes} min, from each model's next load` : "off", r.warning ? "warn" : "ok");
  };
}

function wireSlots(generation) {
  const sl = slotState(), save = $("#mm-save");
  if (!sl || !save) return;
  const saved = {...(sl.settings || {})};
  const msg = (t, c) => { const m = $("#mm-msg"); if (m) { m.className = "msg " + c; m.textContent = t; } };
  const apply = $("#mm-apply");
  if (apply) apply.onclick = async () => {
    if (await applyPool() && setupViewActive(generation)) { emit("refresh", true); loadSetup(); }
  };
  save.onclick = async () => {
    const [lo, hi] = sl.cap_range || [2, 4];
    const want = {multi_model: $("#mm-on").checked, slot_cap: Number($("#mm-cap").value),
                  slot_headroom_mib: Number($("#mm-head").value), slot_autoload: $("#mm-auto").checked};
    if (!Number.isInteger(want.slot_cap) || want.slot_cap < lo || want.slot_cap > hi)
      return msg(`the count must be ${lo}-${hi}`, "err");
    if (!Number.isInteger(want.slot_headroom_mib) || want.slot_headroom_mib < 0 || want.slot_headroom_mib > 32768)
      return msg("headroom must be 0-32768 MiB", "err");
    const changed = Object.fromEntries(Object.entries(want).filter(([k, v]) => v !== saved[k]));
    if (!Object.keys(changed).length) return msg("nothing changed", "ok");
    const up = models().filter(m => UP.has(m.status)).length;
    if (POOL_KEYS.some(k => k in changed) && up &&
        !(await askYes(`Saving restarts the router, which unloads the ${up} loaded model${up > 1 ? "s" : ""}.`,
          {title: "Restart the router", ok: "Save and restart", danger: true}))) return;
    msg("saving...", "work");
    const r = await api("/api/config", changed).catch(() => null);
    if (!setupViewActive(generation)) return;
    if (!r || r.error) return msg((r && r.error) || "backend unreachable", "err");
    (r.applied || []).forEach(k => { saved[k] = changed[k]; });
    if (r.rejected) msg(`refused: ${r.rejected.join(", ")}`, "err");
    else if (r.router && r.router.error) msg(`saved, but the router didn't restart: ${r.router.error}`, "err");
    else msg(r.router && r.router.restarted ? "saved; router restarted" : "saved", "ok");
    emit("refresh", true);
  };
}

export async function loadSetup() {
  const generation = invalidateSetup();
  const v = $("#view-setup");
  setHTML(v, `<div class="skel">PROBING SYSTEM...</div>`);
  const [s, net, vs, , npu] = await Promise.all([api("/api/setup"), api("/api/network"), api("/api/vllm/setup"),
    S.STATE ? null : api("/api/state").then(st => { if (st && !st.error) S.STATE = st; }, () => {}),
    api("/api/npu/probe").catch(() => null)]);
  if (!setupViewActive(generation)) return;
  const p = s.prereqs, hw = s.hardware;
  const toolRow = (name, t) => `<div class="kv"><span class="k">${esc(name)}</span>
    <span class="v ${t.present?'ok':'bad'}">${t.present?esc(t.version||"present"):"MISSING"}
    ${!t.present&&t.installable?` <button data-install="${esc(name)}" style="padding:3px 8px;margin-left:8px">Install</button>`:""}
    ${!t.present&&!t.installable&&t.hint?`<div class="note" style="margin-top:4px">${esc(t.hint)}</div>`:""}</span></div>`;
  const gpuLines = (hw.gpus||[]).map(g => `<div class="kv"><span class="k">GPU ${esc(g.index)}</span><span class="v">${esc(g.name)} &middot; cc ${esc(g.compute_cap||"?")}</span></div>`).join("");
  const bw = cfgOf().vram_bandwidths || {};
  const scanDirs = cfgOf().model_dirs || [];
  setHTML(v, `
    <div class="card"><h3>Prerequisites</h3>
      ${Object.entries(p.tools).map(([n,t])=>toolRow(n,t)).join("")}
      <div class="kv"><span class="k">${esc(p.msvc.label||"C++ compiler")}</span><span class="v ${p.msvc.present?'ok':'bad'}">${p.msvc.present?"present":"MISSING"+(p.msvc.url?" &mdash; "+esc(p.msvc.url):"")}</span></div>
      ${p.cuda.applicable===false?"":`<div class="kv"><span class="k">CUDA toolkit</span><span class="v ${p.cuda.present?'ok':'bad'}">${p.cuda.present?esc(p.cuda.version||"present"):"not found (CPU build only)"}</span></div>`}
      <div class="kv"><span class="k">installers</span><span class="v">${esc(Object.keys(p.installers||{}).filter(k=>p.installers[k]).join(" ")||"none")}</span></div>
      <div class="note">Missing prerequisites can be installed with your permission where a package manager allows it (winget/choco/brew). On Linux the exact install command is shown instead &mdash; the dashboard never runs sudo.</div>
    </div>
    <div class="card"><h3>Detected Hardware</h3>
      <div class="kv"><span class="k">CPU</span><span class="v">${esc(hw.cpu.name||"?")} (${esc(hw.cpu.cores||"?")}c/${esc(hw.cpu.threads||"?")}t)</span></div>
      ${gpuLines}
      <div class="flags">${Object.entries(hw.cmake_flags).map(([k,val])=>`<span class="flagpill">${esc(k)}=${esc(val)}</span>`).join("")}</div>
      ${hw.notes.map(n=>`<div class="note">&bull; ${esc(n)}</div>`).join("")}
    </div>
    <div class="card"><h3>Speed Estimates <span style="color:var(--dim);font-weight:normal;font-size:11px">(advanced &mdash; optional)</span></h3>
      <div class="note">The "Will it run?" panel and Discover speed badges estimate tok/s from memory bandwidth. Detected GPU presets are used by default; override here only if you've measured your machine. Blank = use the preset/default.</div>
      <div class="formrow" style="gap:8px;margin:10px 0 0">
        <div class="fld"><label>VRAM GB/s</label><input id="bw-vram" type="number" min="0" step="any" placeholder="preset" value="${esc(String(bw.vram_bw ?? ""))}" style="width:110px"></div>
        <div class="fld"><label>RAM GB/s</label><input id="bw-ram" type="number" min="0" step="any" placeholder="50" value="${esc(String(bw.ram_bw ?? ""))}" style="width:110px"></div>
        <div class="fld"><label>Disk GB/s</label><input id="bw-disk" type="number" min="0" step="any" placeholder="5.7" value="${esc(String(bw.disk_bw ?? ""))}" style="width:110px"></div>
        <button id="bw-save">Save</button>
        <span class="msg" id="bw-msg"></span>
      </div>
    </div>
    <div class="card"><h3>Scan Drives for Models</h3>
      <div class="fld"><label>Folders to scan (one per line; blank = all fixed drives)</label>
        <textarea id="scan-roots" rows="3" style="width:100%;resize:vertical" placeholder="D:/Models&#10;/mnt/models">${esc(scanDirs.join("\n"))}</textarea></div>
      <div class="actions"><button class="ghost" id="btn-scan-save">Save folders</button><span class="msg" id="scan-save-msg"></span></div>
      <div class="actions"><button id="btn-scan" title="Also lists the models Ollama has downloaded, so llama.cpp can run the same files">Scan for GGUF models (and Ollama's)</button><button class="ghost" id="btn-missing">Check for deleted models</button><span class="msg" id="scan-msg"></span></div>
      <div id="scan-out"></div>
      <div id="missing-out"></div>
    </div>
    <div class="card" id="reclaim-card"><h3>Free Disk Space</h3>
      <div class="note" style="margin-top:0">Lists the models nobody has used in 90 days (from Stats) and files that are byte-identical copies of each other, like the same quant downloaded twice. Delete removes the GGUF file from disk and the model from your config, after you confirm.</div>
      <div class="actions"><button id="btn-reclaim">Find unused models and duplicates</button><span class="msg" id="reclaim-msg"></span></div>
      <div id="reclaim-out"></div>
    </div>
    <div class="card"><h3>Startup</h3>
      <div class="kv"><label class="k" for="auto-load">auto-load a model on launch</label>
        <span class="v"><select id="auto-load" style="background:var(--inset);border:1px solid var(--hair);color:var(--ink);font-family:var(--mono);font-size:12px;padding:6px">
          <option value="">none</option>
          ${models().map(m=>`<option value="${esc(m.id)}" ${cfgOf().auto_load_model===m.id?"selected":""}>${esc(m.id)}</option>`).join("")}
        </select></span></div>
      <div class="note">The selected model loads automatically once the router is ready after launch &mdash; handy for always-on setups. An optional tray icon (loaded-model count, quick open) is available if you <b>pip install pystray pillow</b>; without them LlamaForge stays pure-stdlib.</div>
      <div id="login-slot"></div>
    </div>
    ${slotsMarkup()}
    ${gameMarkup()}
    ${elasticMarkup()}
    <div id="idle-slot"></div>
    ${networkMarkup(net)}
    <div id="agent-connect" class="card"></div>`
    + (vs.supported === false ? "" : `<div class="card"><h3>vLLM Backend (WSL2)</h3>
      <div class="kv"><span class="k">WSL2</span><span class="v ${vs.wsl.present?'ok':'bad'}">${vs.wsl.present?"installed":"NOT INSTALLED"}</span></div>
      ${vs.wsl.present?`<div class="kv"><span class="k">distro</span><span class="v">
        <select id="vllm-distro" style="background:var(--inset);border:1px solid var(--hair);color:var(--ink);font-family:var(--mono);font-size:12px;padding:6px">
        ${(vs.distros||[]).map(d=>`<option value="${esc(d.name)}" ${d.name===vs.chosen?"selected":""}>${esc(d.name)} (${esc(d.state)})</option>`).join("")}
        </select></span></div>
      <div class="kv"><span class="k">GPU passthrough</span><span class="v ${vs.gpu.present?'ok':'bad'}">${vs.gpu.present?esc((vs.gpu.info||"").split("\n")[0]||"detected"):"NOT DETECTED (check NVIDIA driver)"}</span></div>
      <div class="kv"><span class="k">vLLM</span><span class="v ${vs.vllm.present?'ok':'bad'}">${vs.vllm.present?"v"+esc(vs.vllm.version):"not installed"}</span></div>`
      :`<div class="note">WSL2 is required to run vLLM. Install it (admin PowerShell): <b>wsl --install -d Ubuntu</b>, reboot, then reload this tab.</div>`}
      ${vs.wsl.present&&!vs.vllm.present?`<div class="actions"><button class="primary" id="btn-vllm-install">Install vLLM (uv, no sudo)</button><span class="msg" id="vllm-inst-msg"></span></div>
      <div class="note">Downloads uv + a standalone Python and installs vLLM into ~/.llamaforge/vllm-venv. Several GB; watch the log.</div>`:""}
      <div class="log" id="vllm-setup-log" style="display:${(vs.setup_job&&vs.setup_job.running)?"":"none"}">${esc(vs.setup_log||"idle")}</div>
    </div>`) + npuCardHTML(npu));
  wireNetwork(net, generation);
  $$("[data-install]", v).forEach(b => b.onclick = async () => {
    b.disabled = true; b.textContent = "installing...";
    const r = await api("/api/setup/install", {tool: b.dataset.install});
    toast(r.ok?"Installed":"Install failed", r.ok?"ok":"err"); loadSetup();
  });
  $("#btn-scan").onclick = scanDrives;
  $("#btn-scan-save").onclick = async () => {
    const model_dirs = scanRoots();
    await api("/api/config", {model_dirs});
    const msg = $("#scan-save-msg"); msg.className = "msg ok";
    msg.textContent = model_dirs.length ? `saved ${model_dirs.length}` : "cleared — all drives";
  };
  $("#btn-missing").onclick = checkMissing;
  $("#btn-reclaim").onclick = checkReclaim;
  wireSlots(generation);
  wireGame(generation);
  wireElastic(generation);
  wireIdle(generation);
  wireLogin(generation);
  const autoSel = $("#auto-load");
  if (autoSel) autoSel.onchange = async () => {
    await api("/api/config", {auto_load_model: autoSel.value});
    toast(autoSel.value?`Auto-load: ${autoSel.value}`:"Auto-load disabled", "ok");
  };
  const bwSave = $("#bw-save");
  if (bwSave) bwSave.onclick = async () => {
    const num = sel => { const val = $(sel).value.trim(); return val === "" ? undefined : Number(val); };
    const ov = {};
    const vram = num("#bw-vram"), ram = num("#bw-ram"), disk = num("#bw-disk");
    if (vram !== undefined && !Number.isNaN(vram)) ov.vram_bw = vram;
    if (ram !== undefined && !Number.isNaN(ram)) ov.ram_bw = ram;
    if (disk !== undefined && !Number.isNaN(disk)) ov.disk_bw = disk;
    await api("/api/config", {vram_bandwidths: ov});
    const m = $("#bw-msg"); m.className = "msg ok"; m.textContent = Object.keys(ov).length ? "saved" : "cleared (using defaults)";
  };
  const distroSel = $("#vllm-distro");
  if (distroSel) distroSel.onchange = () => api("/api/config", {wsl_distro: distroSel.value}).then(() => loadSetup());
  const instBtn = $("#btn-vllm-install");
  if (instBtn) instBtn.onclick = async () => {
    const msg = $("#vllm-inst-msg"); msg.className = "msg work"; msg.textContent = "starting install...";
    const r = await api("/api/vllm/setup/install", {distro: distroSel?distroSel.value:undefined});
    if (r.started) { toast("vLLM install started", "ok"); pollVllmSetup(); }
    else msg.textContent = "already running";
  };
  if (vs.setup_job && vs.setup_job.running) pollVllmSetup();
  renderAgentConnect(generation);
}

/* ---------- connect an agent ---------- */
function agentModels() {
  const active = cfgOf().active_engine || "llamacpp";
  return models().filter(m =>
    (m.backend === "llamacpp" || m.backend === "ikllama") &&
    m.backend === active);
}

function agentModelOptions(selected = "") {
  return agentModels().map(m =>
    `<option value="${esc(m.id)}"${m.id === selected ? " selected" : ""}>${
      esc(m.id)}</option>`).join("");
}

function clearAgentPreview(message = "Choose settings, then show the configuration.") {
  clearAgentSecret();
  clearAgentSecret = () => {};
  const out = $("#ac-out");
  if (out) setHTML(out, `<div class="note">${esc(message)}</div>`);
}

function agentRequest() {
  const agent = $("#ac-agent").value;
  const model = $("#ac-model").value;
  const row = agentModels().find(m => m.id === model);
  if (!row) return null;
  return {
    agent,
    model,
    backend: row.backend,
    small: agent === "claude-code" ? $("#ac-small").value : "",
    inject: agent !== "claude-code" && $("#ac-inject").checked,
  };
}

function renderAgentConnect(generation) {
  const host = $("#agent-connect");
  if (!host) return;
  setHTML(host, `<h3>Connect an agent</h3>
    <div class="note">Generate or apply configuration only when requested.
      Context injection uses this machine's loopback-only panel.</div>
    <div class="agent-controls">
      <label>Agent
        <select id="ac-agent">
          <option value="claude-code">Claude Code</option>
          <option value="codex">Codex</option>
          <option value="pi">pi.dev</option>
        </select>
      </label>
      <label>Model <select id="ac-model">${agentModelOptions()}</select></label>
      <label id="ac-small-wrap">Small model
        <select id="ac-small">${agentModelOptions()}</select>
      </label>
      <label id="ac-inject-wrap" hidden>
        <input id="ac-inject" type="checkbox">
        Inject local context through the panel (this machine only)
      </label>
      <button id="ac-show" type="button">Show configuration</button>
      <button id="ac-apply" type="button" class="primary">Apply</button>
    </div>
    <div id="ac-out" class="agent-out"></div>
    <div id="pi-install"></div>
    <div id="mcp-connect"></div>`);
  renderPiInstall(generation);
  renderMcpConnect(generation);

  const sync = () => {
    const claude = $("#ac-agent").value === "claude-code";
    $("#ac-small-wrap").hidden = !claude;
    $("#ac-inject-wrap").hidden = claude;
    if (claude) $("#ac-inject").checked = false;
    clearAgentPreview();
  };
  $("#ac-agent").onchange = sync;
  $("#ac-model").onchange = () => clearAgentPreview();
  $("#ac-small").onchange = () => clearAgentPreview();
  $("#ac-inject").onchange = () => clearAgentPreview();
  $("#ac-show").onclick = () => showAgentConfig(generation);
  $("#ac-apply").onclick = () => applyAgentConfig(generation);
  sync();
}

async function showAgentConfig(generation) {
  if (!setupViewActive(generation)) return;
  const body = agentRequest();
  if (!body) {
    clearAgentPreview("No llama-family model is available.");
    $("#ac-model").focus();
    return;
  }
  const out = $("#ac-out");
  const stillCurrent = () => {
    if (!setupViewActive(generation) || !out.isConnected || out !== $("#ac-out")) {
      return false;
    }
    const current = agentRequest();
    return current !== null && JSON.stringify(current) === JSON.stringify(body);
  };
  clearAgentSecret();
  clearAgentSecret = () => {};
  setHTML(out,
    `<div class="note" role="status">Generating configuration...</div>`);
  let r;
  try {
    r = await api("/api/agent/config", body);
  } catch (requestError) {
    if (stillCurrent()) {
      setHTML(out,
        `<div class="note" role="alert">Agent configuration is unavailable.</div>`);
    }
    return;
  }
  if (!stillCurrent()) {
    if (r && typeof r.content === "string") r.content = "";
    return;
  }
  if (r.error) {
    setHTML(out,
      `<div class="note" role="alert">${esc(r.error)}</div>`);
    return;
  }
  let privateValue = String(r.content || "");
  r.content = "";
  setHTML(out,
    `<div class="note">Target: <b>${esc(r.target_path)}</b> · endpoint
      <b>${esc(r.endpoint)}</b><br>${esc(r.instructions)}</div>
      <div class="slabel">${esc(r.target_path)}</div>
      <div class="snip"><button type="button" class="qbtn scopy"
        data-agent-copy-index="0" aria-label="Copy agent configuration">Copy</button>${
        esc(privateValue)}</div>`);
  const buttons = $$("[data-agent-copy-index]", out);
  for (const button of buttons) {
    button.removeAttribute("data-agent-copy-index");
    button.onclick = () => {
      if (!privateValue) return;
      navigator.clipboard.writeText(privateValue).then(
        () => toast("Copied to clipboard", "ok"));
    };
  }
  let unregister = () => {};
  const destroy = () => {
    privateValue = "";
    for (const button of buttons) button.onclick = null;
    if (out.isConnected && out === $("#ac-out")) setHTML(out, "");
    unregister();
    if (clearAgentSecret === destroy) clearAgentSecret = () => {};
  };
  clearAgentSecret = destroy;
  unregister = registerSetupCleanup(generation, destroy);
}

async function applyAgentConfig(generation) {
  if (!setupViewActive(generation)) return;
  const body = agentRequest();
  if (!body) {
    clearAgentPreview("No llama-family model is available.");
    $("#ac-model").focus();
    return;
  }
  const out = $("#ac-out");
  const stillCurrent = () => {
    if (!setupViewActive(generation) || !out.isConnected || out !== $("#ac-out")) {
      return false;
    }
    const current = agentRequest();
    return current !== null && JSON.stringify(current) === JSON.stringify(body);
  };
  let r;
  try {
    r = await api("/api/agent/apply", body);
  } catch (requestError) {
    if (stillCurrent()) setHTML(out,
      `<div class="note" role="alert">Agent configuration could not be applied.</div>`);
    return;
  }
  if (!stillCurrent()) return;
  if (r.error) {
    setHTML(out,
      `<div class="note" role="alert">${esc(r.error)}</div>`);
    return;
  }
  clearAgentPreview(`${r.action}: ${r.path}${r.backup ? " (backup created)" : ""}`);
}

/* ---------- pi (installed on request into <root>/agents/pi) ---------- */
const PI_SOURCES = {
  managed: "LlamaForge's copy",
  path: "the pi on your PATH",
  pi_bin: "the pi_bin set in config.json",
};

async function renderPiInstall(generation, said = "") {
  let s;
  try { s = await api("/api/pi/status"); } catch (e) { return; }
  const host = $("#pi-install");
  if (!host || !setupViewActive(generation) || !s || s.error) return;
  const node = s.node || {};
  const need = `Node.js ${esc(s.min_node)} or newer`;
  let state, buttons = "";
  if (s.busy) {
    state = "Working... npm can take a few minutes.";
  } else if (s.managed) {
    state = `Installed: pi <b>${esc(s.managed)}</b> in LlamaForge's agents folder` +
      (s.active === "managed" ? "." : `, but ${esc(PI_SOURCES[s.active] || "another pi")} takes precedence.`);
    buttons = `<button type="button" data-pi="install">Update</button>
      <button type="button" data-pi="remove">Remove</button>`;
  } else if (!node.ok) {
    state = node.path
      ? `pi needs ${need}; this machine has ${esc(node.version || "an unknown version")}.`
      : `pi needs ${need}, which isn't installed.`;
    buttons = s.node_installable
      ? `<button type="button" class="primary" data-pi-node>Install Node.js</button>`
      : s.hint ? `Run in a terminal: <code>${esc(s.hint)}</code> (distro packages can be too old; see
          <a href="${esc(s.node_url)}" target="_blank" rel="noopener">nodejs.org</a>)`
        : `<a href="${esc(s.node_url)}" target="_blank" rel="noopener">Get Node.js</a>`;
  } else {
    state = s.active
      ? `Using ${esc(PI_SOURCES[s.active] || "an existing pi")}. You can also let LlamaForge keep its own copy.`
      : "Not installed.";
    buttons = `<button type="button" class="primary" data-pi="install">Install pi</button>`;
  }
  const last = s.last || {};
  const failed = !s.busy && last.ok === false && last.log;
  setHTML(host, `<h3>pi coding agent</h3>
    <div class="note"><a href="https://github.com/earendil-works/pi" target="_blank" rel="noopener">pi</a>
      is an open-source coding agent by Mario Zechner (MIT). LlamaForge doesn't bundle it: Install
      runs your Node.js to fetch the published npm package into LlamaForge's own folder (nothing
      global, no install scripts). Remove deletes that folder.</div>
    <div class="note">${state}</div>
    <div class="actions">${buttons}<span class="msg" id="pi-msg">${esc(said)}</span></div>
    ${failed ? `<div class="log">${esc(last.log)}</div>` : ""}<div style="height:14px"></div>`);
  for (const b of $$("[data-pi]", host)) {
    b.onclick = async () => {
      const action = b.dataset.pi;
      if (action === "remove" && !(await askYes("This deletes the copy in LlamaForge's own folder; a pi you installed yourself is left alone.",
        {title: "Remove pi", ok: "Remove", danger: true}))) return;
      const r = await api(`/api/pi/${action}`, {});
      if (r.error) { toast(r.error, "err"); return; }
      watchPi(generation, action);
    };
  }
  const nb = $("[data-pi-node]", host);
  if (nb) nb.onclick = async () => {
    nb.disabled = true; nb.textContent = "installing Node.js...";
    const r = await api("/api/setup/install", {tool: "node"});
    toast(r.ok ? "Node.js installed" : "Node.js install failed", r.ok ? "ok" : "err");
    renderPiInstall(generation, r.ok ? "" : "Node.js install failed; see the Setup log or install it from nodejs.org.");
  };
  if (s.busy) setTimeout(() => watchPi(generation), 2000);
}

async function watchPi(generation, action = "") {
  // poll until the background job finishes; stop when the Setup view goes away
  for (;;) {
    if (!setupViewActive(generation) || !$("#pi-install")) return;
    let s;
    try { s = await api("/api/pi/status"); } catch (e) { return; }
    if (!s.busy) {
      const last = s.last || {};
      if (action) toast(last.ok ? (action === "remove" ? "pi removed" : `pi ${s.managed} installed`)
                                : `pi ${action} failed`, last.ok ? "ok" : "err");
      renderPiInstall(generation);
      renderMcpConnect(generation);
      return;
    }
    const msg = $("#pi-msg");
    if (msg) msg.textContent = "working...";
    for (const b of $$("[data-pi]")) b.disabled = true;
    await new Promise(res => setTimeout(res, 2000));
  }
}

/* ---------- MCP server ---------- */
async function renderMcpConnect(generation) {
  let r;
  try { r = await api("/api/mcp/setup"); } catch (e) { return; }
  const host = $("#mcp-connect");
  if (!host || !setupViewActive(generation) || !r || r.error) return;
  const values = [r.claude, r.codex_toml, r.json];
  const snip = (label, text, i) =>
    // .snip keeps whitespace: nothing between the tag, the button and the text
    `<div class="slabel">${esc(label)}</div><div class="snip"><button type="button"
      class="qbtn scopy" data-mcp-copy="${i}"
      aria-label="Copy ${esc(label)}">Copy</button>${esc(text)}</div>`;
  setHTML(host, `<h3>MCP server</h3>
    <div class="note">Let Claude Code, Codex or any MCP client drive LlamaForge:
      status, load and unload, fit checks, Hugging Face downloads, one-shot prompts,
      and <b>pi_run</b>, which hands a whole task to
      <a href="https://github.com/earendil-works/pi" target="_blank" rel="noopener">pi</a>
      (Mario Zechner's open-source coding agent) running on a loaded local model.
      The client starts the server itself; it talks only to this panel on 127.0.0.1.
      ${r.pi ? "pi is installed." : "pi is not installed yet: install it above."}</div>` +
    snip("Claude Code (run once)", r.claude, 0) +
    snip("Codex (~/.codex/config.toml)", r.codex_toml, 1) +
    snip("Other clients (mcpServers JSON)", r.json, 2) +
    `<div class="note">Tools: ${esc((r.tools || []).join(", "))}</div>`);
  for (const b of $$("[data-mcp-copy]", host)) {
    const text = values[Number(b.dataset.mcpCopy)] || "";
    b.onclick = () => navigator.clipboard.writeText(text).then(
      () => toast("Copied to clipboard", "ok"));
  }
}

/* ---------- drive scanning ---------- */
function scanRoots() {
  const el = $("#scan-roots");
  return el ? el.value.split(/\r?\n/).map(x => x.trim()).filter(Boolean) : [];
}

async function scanDrives() {
  const msg = $("#scan-msg");
  const roots = scanRoots();
  msg.className = "msg work";
  msg.textContent = roots.length ? `scanning ${roots.length} folder(s)...` : "scanning all fixed drives (may take a moment)...";
  const r = await api("/api/scan", {roots});
  const known = new Set(models().map(m => m.id));
  const fresh = r.entries.filter(e => !known.has(e.id));
  msg.className = "msg ok"; msg.textContent = `${r.entries.length} found, ${fresh.length} new`;
  setHTML($("#scan-out"), `<div class="note">${esc(fresh.length)} new models not yet in your config:</div>
    <div class="list" style="margin-top:10px">${fresh.map(e=>`<div class="row"><div class="rhead" style="cursor:default;grid-template-columns:1fr auto">
      <span class="mid">${esc(e.id)}${e.ollama?`<span class="tag" title="Ollama's own copy (${esc(e.ollama)}), used in place: nothing is copied">from Ollama</span>`:''}${e.mmproj?'<span class="tag vis">vision</span>':''}${e.embeddings?'<span class="tag">embed</span>':''}</span>
      <span class="ctxpill">${esc(e.gib)} GiB</span></div></div>`).join("")||'<div class="note">nothing new</div>'}</div>
    ${fresh.length?`<div class="actions"><button class="primary" id="btn-apply">Add ${fresh.length} models to config</button><span class="msg" id="apply-msg"></span></div>`:""}`);
  if (fresh.length) $("#btn-apply").onclick = async () => {
    const am = $("#apply-msg"); am.className = "msg work"; am.textContent = "writing config...";
    const rr = await api("/api/scan/apply", {entries: fresh});
    am.className = "msg ok"; am.textContent = `added ${rr.added}`;
    toast("Models added", "ok"); emit("refresh", true);
  };
}

async function checkReclaim() {
  const out = $("#reclaim-out");
  setHTML(out, `<div class="note">reading model sizes...</div>`);
  const r = await api("/api/reclaim").catch(() => null);
  if (!r || !Array.isArray(r.stale)) {
    setHTML(out, `<div class="note" style="color:var(--red)">${esc((r && r.error) || "backend unreachable")}</div>`); return;
  }
  setHTML(out, reclaimMarkup(r));
  for (const b of $$("[data-del]", out)) b.onclick = async () => {
    const id = b.dataset.del;
    if (!await askYes(`Delete ${id} from disk? This removes ${b.dataset.path} (and its other parts, if it's split) and can't be undone.`,
                      {title: "Delete model file", ok: "Delete", danger: true})) return;
    const m = $("#reclaim-msg"); m.className = "msg work"; m.textContent = `deleting ${id}...`;
    const rr = await api("/api/reclaim/delete", {id}).catch(() => null);
    if (!rr || !rr.ok) { m.className = "msg err"; m.textContent = (rr && rr.error) || "delete failed"; return; }
    m.className = "msg ok"; m.textContent = `deleted ${id}, freed ${gb(rr.freed)}`;
    toast(`Freed ${gb(rr.freed)}`, "ok"); emit("refresh", true); checkReclaim();
  };
}

async function checkMissing() {
  const out = $("#missing-out");
  setHTML(out, `<div class="note">checking configured models against disk...</div>`);
  let r;
  try { r = await api("/api/scan/missing"); }
  catch (e) { setHTML(out, `<div class="note" style="color:var(--red)">backend unreachable</div>`); return; }
  const miss = (r && r.missing) || [];
  if (!miss.length) { setHTML(out, `<div class="note">All configured models still exist on disk.</div>`); return; }
  setHTML(out, `<div class="note">${esc(miss.length)} configured model(s) whose file is gone:</div>
    <div class="list" style="margin-top:10px">${miss.map(m=>`<div class="row"><div class="rhead" style="cursor:default;grid-template-columns:1fr auto">
      <span class="mid">${esc(m.id)}${m.loaded?'<span class="tag">loaded</span>':''}</span>
      <span class="ctxpill" title="${esc(m.model)}" style="color:var(--red);border-color:var(--red)">missing file</span></div></div>`).join("")}</div>
    <div class="actions"><button class="primary" id="btn-prune">Remove ${miss.length} missing</button><span class="msg" id="prune-msg"></span></div>`);
  $("#btn-prune").onclick = async () => {
    const pm = $("#prune-msg"); pm.className = "msg work"; pm.textContent = "removing...";
    const rr = await api("/api/scan/prune", {ids: miss.map(m => m.id)});
    toast(`Removed ${rr.removed.length} missing model(s)`, "ok");
    emit("refresh", true); checkMissing();
  };
}
