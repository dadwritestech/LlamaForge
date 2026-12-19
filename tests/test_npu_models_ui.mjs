import test from "node:test";
import assert from "node:assert/strict";
import { PROCESS_ENGINES, isProcessEngine, engineCall } from "../web/js/engines.js";

test("npu and vllm are process engines, llamacpp is not", () => {
  assert.equal(isProcessEngine("npu"), true);
  assert.equal(isProcessEngine("vllm"), true);
  assert.equal(isProcessEngine("llamacpp"), false);
  assert.equal(isProcessEngine("toString"), false);
  assert.equal(isProcessEngine(undefined), false);
  assert.equal(PROCESS_ENGINES.npu.label, "NPU");
});

test("vllm keeps its routes, npu goes through the generic routes", () => {
  assert.deepEqual(engineCall("vllm", "load", "m"), ["/api/vllm/load", { model: "m" }]);
  assert.deepEqual(engineCall("npu", "save", "npu:m:1b", { settings: { "ctx-len": "4096" } }),
    ["/api/models/save", { model: "npu:m:1b", backend: "npu", settings: { "ctx-len": "4096" } }]);
  assert.deepEqual(engineCall("npu", "unload", "npu:m:1b"),
    ["/api/models/unload", { model: "npu:m:1b", backend: "npu" }]);
});

test("every process engine has the fields models.js reads", () => {
  const need = ["label", "schemaKey", "schemaUrl", "placeholder", "note", "starting",
                "schemaHelp", "deleteTitle", "deleteBody", "deleting"];
  for (const [name, e] of Object.entries(PROCESS_ENGINES))
    for (const k of need) assert.equal(typeof e[k], "string", `${name}.${k}`);
});
