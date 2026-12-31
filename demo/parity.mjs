// Does the browser code give the same masks as the Python engine? Run by parity.py.
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { MODES, prepare, probabilities, classify, removeSpecks } from './core.js';
const [dir, ortPath, models] = process.argv.slice(2);
const ort = await import(pathToFileURL(ortPath));
ort.env.wasm.numThreads = 4;
const load = {};
for (const m of ['small', 'main']) load[m] = await ort.InferenceSession.create(fs.readFileSync(`${models}/${m}.onnx`), { executionProviders: ['wasm'] });
for (const f of JSON.parse(fs.readFileSync(`${dir}/list.json`))) for (const [name, mode] of Object.entries(MODES)) {
  const rgba = fs.readFileSync(`${dir}/${f.name}.rgba`), t0 = performance.now();
  const x = prepare(rgba, f.W, f.H, mode.side, mode.mirror), t1 = performance.now();
  const y = await load[mode.model].run({ photo: new ort.Tensor('float32', x.data, x.dims) }), t2 = performance.now();
  const { P, confidence } = probabilities(y.scores.data, x.dims, x.h, x.w);
  const label = removeSpecks(classify(P, x.h, x.w, f.W, f.H), f.W, f.H), t3 = performance.now();
  const ref = fs.readFileSync(`${dir}/${f.name}.${name}`);
  let same = 0; for (let i = 0; i < ref.length; i++) same += ref[i] === label[i];
  console.log(f.name.padEnd(12), name, (100 * same / ref.length).toFixed(3) + '%', 'confidence', confidence.toFixed(3), f[name].toFixed(3), `ms: ${(t1 - t0).toFixed(0)} + ${(t2 - t1).toFixed(0)} + ${(t3 - t2).toFixed(0)}`);
}
process.exit(0);
