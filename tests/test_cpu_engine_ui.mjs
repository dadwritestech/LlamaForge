import { test } from "node:test";
import assert from "node:assert/strict";
import { PROCESS_ENGINES, isProcessEngine, engineCall, canRunOnCpu } from "../web/js/engines.js";

test("cpu is a process engine on the generic routes", () => {
  assert.equal(isProcessEngine("cpu"), true);
  assert.equal(PROCESS_ENGINES.cpu.label, "CPU");
  assert.equal(PROCESS_ENGINES.cpu.schemaKey, "CPU_SCHEMA");
  assert.equal(PROCESS_ENGINES.cpu.schemaUrl, "/api/cpu/schema");
  assert.deepEqual(engineCall("cpu", "load", "cpu:small"),
    ["/api/models/load", { model: "cpu:small", backend: "cpu" }]);
});

test("Run on CPU shows only for llama.cpp rows when the engine is on and not added yet", () => {
  const rows = [{ id: "small", backend: "llamacpp" }];
  assert.equal(canRunOnCpu({ id: "small", backend: "llamacpp" }, ["llamacpp", "cpu"], rows), true);
  assert.equal(canRunOnCpu({ id: "small" }, ["llamacpp", "cpu"], rows), true);   // no backend = llama.cpp
  assert.equal(canRunOnCpu({ id: "small", backend: "llamacpp" }, ["llamacpp"], rows), false);
  assert.equal(canRunOnCpu({ id: "small", backend: "ikllama" }, ["ikllama", "cpu"], rows), false);
  assert.equal(canRunOnCpu({ id: "cpu:small", backend: "cpu" }, ["cpu"], rows), false);
  assert.equal(canRunOnCpu({ id: "small", backend: "llamacpp" }, ["llamacpp", "cpu"],
    [...rows, { id: "cpu:small", backend: "cpu" }]), false);
  assert.equal(canRunOnCpu({ id: "small", backend: "llamacpp" }, undefined, undefined), false);
});
