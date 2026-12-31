const $ = (id) => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const WALL = [66, 135, 245], FLOOR = [245, 150, 40], LONGEST = 1600;
const SAMPLES = [['livingb_3', 'Living room with a sea view'], ['living_3', 'Sitting room with a round rug'], ['hotelb_1', 'Hotel room'], ['classroom_4', 'Old classroom'], ['living_2', 'Living room with a green fireplace'], ['corridor_1', 'Corridor with a tiled floor']];
const photo = $('photo'), mask = $('mask'), frame = $('frame'), handle = $('handle'), video = $('video');
const P = photo.getContext('2d', { willReadFrequently: true }), M = mask.getContext('2d');

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const state = { job: 0, view: 'both', mode: 'best', ready: {}, share: { small: 0, main: 0 }, result: null, name: 'photo', live: null, source: null };

/* ---------- motion: one critically damped spring that can be interrupted at any time ---------- */
const cut = { x: 100, v: 0, to: 100, raf: 0 };
function paintCut() {
  frame.style.setProperty('--cut', `${cut.x}%`);
  handle.setAttribute('aria-valuenow', Math.round(cut.x));
  handle.setAttribute('aria-valuetext', `Masks shown on the left ${Math.round(cut.x)} percent`);
}
function spring(to, velocity = cut.v, response = 0.42) {
  cut.to = to; cut.v = velocity; cancelAnimationFrame(cut.raf);
  if (calm.matches) { cut.x = to; cut.v = 0; paintCut(); return; }
  const w = 2 * Math.PI / response;
  let t0 = performance.now();
  const step = (t) => {
    let dt = Math.min(0.05, (t - t0) / 1000); t0 = t;
    for (; dt > 0; dt -= 0.004) { const h = Math.min(dt, 0.004); cut.v += (-w * w * (cut.x - cut.to) - 2 * w * cut.v) * h; cut.x += cut.v * h; }
    if (Math.abs(cut.x - cut.to) < 0.05 && Math.abs(cut.v) < 0.5) { cut.x = cut.to; cut.v = 0; paintCut(); return; }
    paintCut(); cut.raf = requestAnimationFrame(step);
  };
  cut.raf = requestAnimationFrame(step);
}
let drag = null;
handle.addEventListener('pointerdown', (e) => {
  handle.setPointerCapture(e.pointerId); cancelAnimationFrame(cut.raf); cut.v = 0;
  const box = frame.getBoundingClientRect();
  drag = { box, offset: e.clientX - box.left - cut.x / 100 * box.width, trail: [[e.timeStamp, e.clientX]] };
});
handle.addEventListener('pointermove', (e) => {
  if (!drag) return;
  const raw = (e.clientX - drag.box.left - drag.offset) / drag.box.width * 100;
  const over = raw < 4 ? raw - 4 : raw > 96 ? raw - 96 : 0;   // soft resistance at the edges
  cut.x = raw - over + over * 4 * 0.55 / (4 + 0.55 * Math.abs(over));
  drag.trail.push([e.timeStamp, e.clientX]); if (drag.trail.length > 6) drag.trail.shift();
  paintCut();
});
const release = (e) => {
  if (!drag) return;
  const trail = drag.trail.filter(([t]) => e.timeStamp - t < 90);   // a pause before letting go means no throw
  if (trail.length < 2) { spring(Math.min(96, Math.max(4, cut.x)), 0); drag = null; return; }
  const a = trail[0], b = trail.at(-1), dt = b[0] - a[0];
  const v = dt > 0 ? (b[1] - a[1]) / dt * 1000 / drag.box.width * 100 : 0;   // % per second
  spring(Math.min(96, Math.max(4, cut.x + v / 1000 * 0.985 / 0.015 * 0.6)), v); drag = null;
};
handle.addEventListener('pointerup', release);
handle.addEventListener('pointercancel', release);
handle.addEventListener('keydown', (e) => {
  const d = { ArrowLeft: -5, ArrowDown: -5, ArrowRight: 5, ArrowUp: 5, Home: -100, End: 100 }[e.key];
  if (d) { e.preventDefault(); spring(Math.min(96, Math.max(4, cut.to + d))); }
});

/* ---------- segmented controls: the pill slides from where it is ---------- */
for (const group of document.querySelectorAll('.segments')) {
  const pill = document.createElement('i'); pill.className = 'pill'; group.prepend(pill);
  const place = (animate) => {
    const l = group.querySelector('input:checked').parentElement, now = pill.getBoundingClientRect(), box = group.getBoundingClientRect();
    pill.getAnimations().forEach((a) => a.cancel());
    pill.style.width = `${l.offsetWidth}px`; pill.style.transform = `translateX(${l.offsetLeft}px)`;
    if (animate && !calm.matches) pill.animate([{ width: `${now.width}px`, transform: `translateX(${now.left - box.left}px)` }, {}], { duration: 420, easing: 'cubic-bezier(.2, .9, .25, 1)' });
  };
  place(false); new ResizeObserver(() => place(false)).observe(group);
  group.addEventListener('change', () => place(true));
}
$('views').addEventListener('change', (e) => { state.view = e.target.value; show(false); });
$('modes').addEventListener('change', (e) => { state.mode = e.target.value; if (state.mode === 'best') want('main'); if (state.source && !state.live) analyse(); else say(); });

/* ---------- drawing ---------- */
function fit(W, H) {
  photo.width = mask.width = W; photo.height = mask.height = H;
  frame.style.aspectRatio = `${W} / ${H}`;
  frame.style.width = `min(100%, 60rem, ${(70 * W / H).toFixed(2)}vh)`;
}
function maskPicture(view, r) {
  const im = new ImageData(r.W, r.H), d = new Uint32Array(im.data.buffer);
  const colour = ([a, b, c], o) => (o << 24 | c << 16 | b << 8 | a) >>> 0;
  const one = view === 'wall' ? 1 : view === 'floor' ? 2 : 0;
  const table = one ? [0, 1, 2].map((k) => colour(k === one ? [255, 255, 255] : [0, 0, 0], 255)) : [0, colour(WALL, 140), colour(FLOOR, 140)];
  for (let i = 0; i < d.length; i++) d[i] = table[r.label[i]];
  return im;
}
function show(reveal) {
  const r = state.result, compare = state.view === 'compare';
  handle.hidden = !r || !compare;
  if (!r) { M.clearRect(0, 0, mask.width, mask.height); return; }
  M.putImageData(maskPicture(state.view, r), 0, 0);
  if (reveal && !compare) { cut.x = 0; cut.v = 0; paintCut(); spring(100, 0, 0.8); }
  else if (compare && (cut.to > 96 || cut.to < 4)) spring(50);
  else if (!compare) spring(100);
}
function numbers(r) {
  let wall = 0, floor = 0;
  for (const k of r.label) { wall += k === 1; floor += k === 2; }
  const pc = (n) => `${Math.round(100 * n / r.label.length)}%`;
  $('wallshare').textContent = pc(wall); $('floorshare').textContent = pc(floor); $('confidence').textContent = `${Math.round(100 * r.confidence)}%`;
  $('time').textContent = r.ms < 1000 ? `${Math.round(r.ms)} ms` : `${(r.ms / 1000).toFixed(1)} s`;
  const note = (wall + floor) / r.label.length < 0.03 ? 'Almost no wall or floor found. Is this a photo of a room?' : r.confidence < 0.75 ? 'The model is unsure about this photo, so check the masks closely.' : '';
  $('note').textContent = note; $('note').hidden = !note;
}
function busy(text) { $('busy').hidden = !text; if (text) $('busytext').textContent = text; }
function say(text) {
  const loading = state.mode === 'best' && !state.ready.main && !state.failed;
  $('status').textContent = text ?? (state.live ? 'Live view uses the fast model.' : loading && state.result ? 'This is the fast model. The best one is still loading.' : state.result ? (state.mode === 'best' && state.result.mode === 'fast' ? 'First answer from the fast model.' : state.result.mode === 'best' ? 'Best model: 25.7 million parameters, photo and mirror image averaged.' : 'Fast model: 2.6 million parameters.') : '');
}

/* ---------- models ---------- */
const wanted = new Set();
function want(model) { if (state.ready[model] || wanted.has(model)) return; wanted.add(model); worker.postMessage({ type: 'load', model }); }
function progress() {
  const m = !state.ready.small ? 'small' : state.mode === 'best' && wanted.has('main') && !state.ready.main ? 'main' : null;
  if (!m) return;
  const p = Math.round(100 * state.share[m]);
  busy(p >= 100 ? 'Preparing the model' : `Loading the ${m === 'small' ? 'fast' : 'best'} model, ${p}%`);
}
function send(pixels, W, H, mode) { worker.postMessage({ type: 'run', id: state.job, pixels, W, H, mode }, [pixels]); }
function analyse() {
  state.job++; const { width: W, height: H } = photo, get = () => P.getImageData(0, 0, W, H).data.buffer;
  // The fast answer appears at once; the best one replaces it when it is done.
  if (state.ready.small) busy('Finding walls and floor');
  if (!(state.result && state.mode === 'best' && state.ready.main)) send(get(), W, H, 'fast');
  if (state.mode === 'best') { if (state.ready.main) send(get(), W, H, 'best'); else want('main'); }
}
worker.onmessage = ({ data: d }) => {
  if (d.type === 'progress') { state.share[d.model] = d.share; progress(); }
  else if (d.type === 'ready') {
    state.ready[d.model] = true; busy('');
    if (d.model === 'main') { state.failed = false; if (state.mode === 'best' && state.source && !state.live) analyse(); else say(); }
  } else if (d.type === 'failed') {
    wanted.delete(d.model); busy('');
    if (d.model === 'main') { state.failed = true; say('The best model could not be downloaded, so this is the fast one. Choose Best to try again.'); $('modes').querySelector('[value=fast]').click(); }
    else say('The model could not be downloaded. Check the connection and reload the page.');
  } else if (d.type === 'error') { busy(''); say(`Something went wrong: ${d.message}`); }
  else if (d.type === 'result') {
    if (d.id !== state.job) return;
    if (state.live) { liveResult(d); return; }
    const first = !state.result; state.result = d; busy(state.mode === 'best' && d.mode === 'fast' && state.ready.main ? 'Refining with the best model' : ''); show(first); numbers(d); say(); progress();
    $('savewall').disabled = $('savefloor').disabled = false;
  }
};
worker.onerror = () => { busy(''); say('This browser cannot run the model. Please try a current version of Chrome, Edge, Firefox or Safari.'); };

/* ---------- photos ---------- */
async function open(blob, name) {
  stopLive();
  let picture;
  try { picture = await createImageBitmap(blob, { imageOrientation: 'from-image' }); }
  catch {
    const heic = /hei[cf]/i.test(blob.type + name);
    say(heic ? 'This browser cannot open HEIC photos. Safari can, or save the photo as JPEG first.' : 'That file is not a photo this browser can open. Try a JPEG or PNG.');
    return;
  }
  const { width: w, height: h } = picture;
  if (Math.min(w, h) < 32) { say('That picture is too small.'); return; }
  const k = Math.min(1, LONGEST / Math.max(w, h)), W = Math.max(1, Math.round(w * k)), H = Math.max(1, Math.round(h * k));
  fit(W, H); P.fillStyle = '#fff'; P.fillRect(0, 0, W, H); P.imageSmoothingQuality = 'high'; P.drawImage(picture, 0, 0, W, H); picture.close();
  state.source = true; state.result = null; state.name = name.replace(/\.[^.]+$/, '') || 'photo'; show(false);
  $('savewall').disabled = $('savefloor').disabled = true;
  for (const id of ['wallshare', 'floorshare', 'confidence', 'time']) $(id).textContent = '\u2013';
  $('note').hidden = true; photo.setAttribute('aria-label', `Photo: ${state.name}`); say(''); analyse();
}
const own = (file) => { if (!file) return; press(null); open(file, file.name || 'photo'); $('stage').scrollIntoView({ block: 'center', behavior: calm.matches ? 'auto' : 'smooth' }); };
$('choose').onclick = () => $('file').click();
$('file').onchange = (e) => { own(e.target.files[0]); e.target.value = ''; };
addEventListener('paste', (e) => { const f = [...e.clipboardData.files].find((x) => x.type.startsWith('image/')); if (f) own(f); });
let depth = 0;
const files = (e) => e.dataTransfer?.types.includes('Files');
addEventListener('dragenter', (e) => { if (files(e)) { e.preventDefault(); depth++; document.body.classList.add('dragging'); } });
addEventListener('dragover', (e) => { if (files(e)) e.preventDefault(); });
addEventListener('dragleave', (e) => { if (files(e) && --depth <= 0) { depth = 0; document.body.classList.remove('dragging'); } });
addEventListener('drop', (e) => { if (!files(e)) return; e.preventDefault(); depth = 0; document.body.classList.remove('dragging'); own(e.dataTransfer.files[0]); });

function press(button) { for (const b of $('strip').children) b.setAttribute('aria-pressed', b === button); }
let sampleTurn = 0;
async function sample(button, [file]) {
  const turn = ++sampleTurn; press(button);
  try {
    const a = await fetch(`samples/${file}.jpg`); if (!a.ok) throw new Error();
    const b = await a.blob(); if (turn === sampleTurn) await open(b, file);
  } catch { say('That sample photo could not be loaded.'); }
}
for (const s of SAMPLES) {
  const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-pressed', 'false');
  b.innerHTML = `<img src="samples/${s[0]}-s.webp" width="332" height="250" alt="${s[1]}">`;
  b.onclick = () => { sample(b, s); $('stage').scrollIntoView({ block: 'center', behavior: calm.matches ? 'auto' : 'smooth' }); };
  $('strip').append(b);
}

/* ---------- live camera: each frame goes to the fast model, picture and mask are drawn together ---------- */
async function startLive() {
  if (!navigator.mediaDevices?.getUserMedia) { say('This browser does not offer camera access.'); return; }
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1280 } }, audio: false }); }
  catch (e) { say(e.name === 'NotAllowedError' ? 'Camera access was not allowed. You can choose a photo instead.' : 'No camera was found. You can choose a photo instead.'); return; }
  press(null); sampleTurn++; state.job++; state.live = { stream, last: 0 }; state.source = null; state.result = null;
  video.srcObject = stream; await video.play().catch(() => {});
  if (!state.live) return;
  const k = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
  fit(Math.round(video.videoWidth * k), Math.round(video.videoHeight * k));
  $('camera').textContent = 'Take the photo'; say(); $('stage').scrollIntoView({ block: 'center' }); nextFrame();
}
function nextFrame() {
  if (!state.live) return;
  const { width: W, height: H } = photo, c = state.live.canvas ??= Object.assign(document.createElement('canvas'), { width: W, height: H });
  const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(video, 0, 0, W, H);
  const im = x.getImageData(0, 0, W, H); state.live.frame = new ImageData(new Uint8ClampedArray(im.data), W, H);
  state.job++; send(im.data.buffer, W, H, 'fast');
}
function liveResult(d) {
  P.putImageData(state.live.frame, 0, 0); state.result = d; show(false); numbers(d);
  const now = performance.now(), fps = 1000 / (now - state.live.last); state.live.last = now;
  if (fps > 0.1 && fps < 100) say(`Live view uses the fast model, ${fps.toFixed(fps < 10 ? 1 : 0)} pictures a second.`);
  requestAnimationFrame(nextFrame);
}
function stopLive() {
  if (!state.live) return;
  state.live.stream.getTracks().forEach((t) => t.stop()); video.srcObject = null; state.live = null; state.job++; $('camera').textContent = 'Use the camera';
}
$('camera').onclick = async () => {
  if (!state.live) { startLive(); return; }
  const c = document.createElement('canvas'); c.width = video.videoWidth; c.height = video.videoHeight; c.getContext('2d').drawImage(video, 0, 0);
  c.toBlob((b) => own(new File([b], 'camera.jpg', { type: 'image/jpeg' })), 'image/jpeg', 0.95);
};
document.addEventListener('visibilitychange', () => { if (document.hidden && state.live) { stopLive(); say('The camera was stopped.'); } });

/* ---------- saving ---------- */
function save(view) {
  const r = state.result; if (!r) return;
  const c = document.createElement('canvas'); c.width = r.W; c.height = r.H; c.getContext('2d').putImageData(maskPicture(view, r), 0, 0);
  c.toBlob((b) => { const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(b), download: `${state.name}_${view}.png` }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); });
}
$('savewall').onclick = () => save('wall'); $('savefloor').onclick = () => save('floor');

/* ---------- start ---------- */
fetch('samples/credits.json').then((a) => a.json()).then((L) => { for (const c of L) { const a = Object.assign(document.createElement('a'), { href: c.page, textContent: c.title }); $('credits').append(a, ` by ${c.author}, ${c.licence}. `); } }).catch(() => {});
want('small'); progress();
if (navigator.connection?.saveData) $('modes').querySelector('[value=fast]').click();
sample($('strip').firstElementChild, SAMPLES[0]);
