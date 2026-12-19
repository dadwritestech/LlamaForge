// Engines that own one server process and have no hot reload: a knob change on
// a live model restarts it. Pure data + helpers (no DOM) so node tests import it.
// Every string here is static, but models.js still passes them through esc().
export const PROCESS_ENGINES = {
  vllm: {
    label: "vLLM", schemaKey: "VLLM_SCHEMA", schemaUrl: "/api/vllm/schema",
    placeholder: "filter knobs (e.g. tensor, memory, quant)...",
    note: "vLLM runs one model at a time inside WSL. Saving knobs on a loaded model restarts it (vLLM has no hot reload). Startup can take 1–5 minutes; watch the vLLM Log panel below.",
    starting: "starting vLLM (1-5 min)...",
    schemaHelp: "install vLLM from the Setup tab.",
    deleteTitle: "remove model + delete its files from WSL",
    deleteBody: "Its files are deleted from WSL. This cannot be undone.",
    deleting: "deleting from WSL...",
  },
  npu: {
    label: "NPU", schemaKey: "NPU_SCHEMA", schemaUrl: "/api/npu/schema",
    placeholder: "filter knobs (e.g. ctx, pmode, cache)...",
    note: "The NPU engine runs one model at a time through FastFlowLM. Saving knobs on a loaded model restarts it.",
    starting: "starting FastFlowLM...",
    schemaHelp: "check the AMD NPU card on the Setup tab.",
    deleteTitle: "remove model from LlamaForge; FastFlowLM keeps its files",
    deleteBody: "It is removed from LlamaForge. FastFlowLM keeps the model files.",
    deleting: "removing...",
  },
};

export const isProcessEngine = b => Object.prototype.hasOwnProperty.call(PROCESS_ENGINES, b);

// [url, body] for a process-engine action ("load" | "unload" | "save" | "delete").
// vLLM keeps its own routes; other engines use /api/models/* with a backend hint.
export function engineCall(backend, act, model, extra = {}) {
  if (backend === "vllm") return [`/api/vllm/${act}`, { model, ...extra }];
  return [`/api/models/${act}`, { model, backend, ...extra }];
}
