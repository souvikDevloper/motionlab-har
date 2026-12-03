/* ONNX inference worker: runs both 6-class HAR models and the 12-biomarker NeuroGait Risk Engine locally via WebAssembly. */
importScripts("vendor/ort.wasm.min.js");
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("vendor/", self.location.href).href;
ort.env.logLevel = "error";

const HAR_MODELS = ["cnn", "lstm", "cnn_lstm", "cnn_lstm_aug", "se_resbigru"];
const sessions = new Map();
let queue = Promise.resolve();

async function getHarSession(model) {
  if (!HAR_MODELS.includes(model)) throw new Error("Unknown recognition model: " + model);
  if (!sessions.has(model)) {
    const loading = ort.InferenceSession.create(
      new URL(`models/${model}.onnx`, self.location.href).href,
      { executionProviders: ["wasm"], graphOptimizationLevel: "all" }
    ).then(async session => {
      const output = await session.run({
        sensors: new ort.Tensor("float32", new Float32Array(128 * 6), [1, 128, 6])
      });
      Object.values(output).forEach(tensor => tensor.dispose());
      return session;
    });
    sessions.set(model, loading);
    loading.catch(() => sessions.delete(model));
  }
  return sessions.get(model);
}

async function getBiomarkerSession(dim = 6) {
  const key = "neuro_gait_biomarker";
  if (!sessions.has(key)) {
    const loading = ort.InferenceSession.create(
      new URL("models/neuro_gait_biomarker.onnx", self.location.href).href,
      { executionProviders: ["wasm"], graphOptimizationLevel: "all" }
    ).then(async session => {
      const output = await session.run({
        biomarkers: new ort.Tensor("float32", new Float32Array(dim), [1, dim])
      });
      Object.values(output).forEach(tensor => tensor.dispose());
      return session;
    });
    sessions.set(key, loading);
    loading.catch(() => sessions.delete(key));
  }
  return sessions.get(key);
}

self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      if (data.type === "biomarker") {
        const dim = data.dim || 6;
        const session = await getBiomarkerSession(dim);
        const count = data.count || 1;
        const input = new ort.Tensor("float32", data.values, [count, dim]);
        const started = performance.now();
        const output = await session.run({ biomarkers: input });
        const milliseconds = performance.now() - started;
        const scores = Float32Array.from(output.risk_scores.data);
        input.dispose();
        Object.values(output).forEach(tensor => tensor.dispose());
        self.postMessage({ id: data.id, scores, milliseconds }, [scores.buffer]);
        return;
      }

      const session = await getHarSession(data.model);
      if (data.type === "load") {
        self.postMessage({ id: data.id, ready: true });
        return;
      }
      const input = new ort.Tensor("float32", data.values, [data.count, 128, 6]);
      const started = performance.now();
      const output = await session.run({ sensors: input });
      const milliseconds = performance.now() - started;
      const scores = Float32Array.from(output.probabilities.data);
      input.dispose();
      Object.values(output).forEach(tensor => tensor.dispose());
      self.postMessage({ id: data.id, scores, milliseconds }, [scores.buffer]);
    } catch (error) {
      self.postMessage({ id: data.id, error: error.message || String(error) });
    }
  });
};
