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
  cpu: {
    label: "CPU", schemaKey: "CPU_SCHEMA", schemaUrl: "/api/cpu/schema",
    placeholder: "filter knobs (e.g. threads, range, ctx)...",
    note: "The CPU engine runs one model at a time in its own llama-server on the CPU only: no VRAM, pinned to the upper cores, low priority, so it can sit beside your GPU models. It shares RAM bandwidth with CPU-offloaded MoE layers. Saving knobs on a loaded model restarts it.",
    starting: "starting on the CPU...",
    schemaHelp: "set the llama-server path on the Setup tab.",
    deleteTitle: "remove the CPU copy; the GGUF and its models.ini row stay",
    deleteBody: "Only the CPU copy is removed. The GGUF file and its models.ini row stay.",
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

// Whether a model row gets the "Run on CPU" button: a llama.cpp row, the CPU
// engine is usable here (`backends` is /api/state's list), and the row has no
// CPU copy yet. ik_llama rows are left out: the CPU engine runs the llama.cpp
// binary, which can't load ik-only quant types.
export function canRunOnCpu(m, backends, rows) {
  if (!m || !Array.isArray(backends) || !backends.includes("cpu")) return false;
  if ((m.backend || "llamacpp") !== "llamacpp" || String(m.id).startsWith("cpu:")) return false;
  return !(rows || []).some(r => r.id === "cpu:" + m.id);
}
