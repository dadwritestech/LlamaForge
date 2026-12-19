import test from "node:test";
import assert from "node:assert/strict";
import { npuCardHTML } from "../web/js/npu-card.js";

test("not supported OS renders nothing", () => {
  assert.equal(npuCardHTML({ supported_os: false }), "");
});

test("no device shows a no-NPU note", () => {
  const h = npuCardHTML({ supported_os: true, present: false });
  assert.match(h, /No AMD NPU detected/);
});

test("old driver names the minimum", () => {
  const h = npuCardHTML({ supported_os: true, present: true, device: "NPU", driver: "32.0.1.1",
    driver_ok: false, driver_min: "32.0.203.311", flm_path: "", ready: false });
  assert.match(h, /32\.0\.203\.311/);
});

test("missing flm shows the install hint", () => {
  const h = npuCardHTML({ supported_os: true, present: true, device: "NPU", driver: "32.0.203.329",
    driver_ok: true, driver_min: "32.0.203.311", flm_path: "", ready: false });
  assert.match(h, /FastFlowLM/);
  assert.match(h, /not found/);
});

test("simulated stand-in says so and escapes the path", () => {
  const h = npuCardHTML({ supported_os: true, present: false, simulated: true,
    flm_path: "D:/<x>/fake_flm.py", ready: true });
  assert.match(h, /Not an NPU/);
  assert.doesNotMatch(h, /<x>/);
});

test("ready shows version and escapes values", () => {
  const h = npuCardHTML({ supported_os: true, present: true, device: "<b>NPU</b>", driver: "1",
    driver_ok: true, driver_min: "1", flm_path: "C:/flm.exe", flm_version: "1.0.13", ready: true });
  assert.match(h, /1\.0\.13/);
  assert.doesNotMatch(h, /<b>NPU<\/b>/);
});
