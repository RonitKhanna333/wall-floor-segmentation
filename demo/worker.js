// Runs the models away from the page, so the interface never freezes.
import * as ort from './ort/ort.wasm.min.mjs';
import { MODES, prepare, probabilities, classify, removeSpecks } from './core.js';

ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, Math.max(1, Math.ceil((navigator.hardwareConcurrency || 2) / 2))) : 1;

const FILES = { small: ['./models/small-v1.onnx', 5188809], main: ['./models/main-v1.onnx', 51491692] };
const sessions = {};

async function download(name) {
  const [url, size] = FILES[name];
  const answer = await fetch(new URL(url, import.meta.url));
  if (!answer.ok) throw new Error(`Download failed (${answer.status})`);
  const bytes = new Uint8Array(size), reader = answer.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > size) throw new Error('The model file has an unexpected size');
    bytes.set(value, at); at += value.length;
    postMessage({ type: 'progress', model: name, share: at / size });
  }
  if (at !== size) throw new Error('The model download was cut short');
  return ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
}

function load(name) {
  sessions[name] ??= download(name).catch((e) => { delete sessions[name]; throw e; });
  return sessions[name];
}

let last = Promise.resolve();
onmessage = ({ data }) => {
  if (data.type === 'load') {
    load(data.model).then(() => postMessage({ type: 'ready', model: data.model }), (e) => postMessage({ type: 'failed', model: data.model, message: e.message }));
    return;
  }
  // One photo at a time, in order.
  last = last.then(async () => {
    try {
      const { id, pixels, W, H, mode } = data, m = MODES[mode], net = await load(m.model), t0 = performance.now();
      const x = prepare(new Uint8ClampedArray(pixels), W, H, m.side, m.mirror);
      const y = await net.run({ photo: new ort.Tensor('float32', x.data, x.dims) });
      const { P, confidence } = probabilities(y.scores.data, x.dims, x.h, x.w);
      const label = removeSpecks(classify(P, x.h, x.w, W, H), W, H);
      postMessage({ type: 'result', id, mode, label, W, H, confidence, ms: performance.now() - t0 }, [label.buffer]);
    } catch (e) { postMessage({ type: 'error', id: data.id, message: e.message }); }
  });
};
