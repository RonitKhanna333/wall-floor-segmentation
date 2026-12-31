// The Python engine's steps, rewritten for the browser. Checked against Python by parity.mjs.
const MEAN = [0.485, 0.456, 0.406].map((v) => v * 255);
const STD = [0.229, 0.224, 0.225].map((v) => v * 255);

export const MODES = {
  fast: { model: 'small', side: 384, mirror: false },
  best: { model: 'main', side: 512, mirror: true },
};

/** For each output position: which inputs it covers and with what weight. */
function weights(from, to) {
  const scale = from / to;
  const out = [];
  for (let i = 0; i < to; i++) {
    if (scale > 1) {
      // Shrinking: average over the covered area.
      const a = i * scale, b = Math.min(from, (i + 1) * scale);
      const first = Math.floor(a), last = Math.min(from, Math.ceil(b - 1e-6));
      const w = [];
      for (let k = first; k < last; k++) w.push((Math.min(b, k + 1) - Math.max(a, k)) / (b - a));
      out.push([first, w]);
    } else {
      // Enlarging: straight line between the two nearest pixels.
      const c = Math.min(from - 1, Math.max(0, (i + 0.5) * scale - 0.5));
      const first = Math.min(from - 1, Math.floor(c)), f = c - first;
      out.push([first, first + 1 < from ? [1 - f, f] : [1]]);
    }
  }
  return out;
}

/** RGBA pixels -> RGB floats (whole numbers) of size w x h. */
export function resize(rgba, W, H, w, h) {
  const X = weights(W, w), Y = weights(H, h);
  const out = new Float32Array(w * h * 3), row = new Float32Array(w * 3);
  for (let y = 0; y < h; y++) {
    const [y0, wy] = Y[y], base = y * w * 3;
    for (let j = 0; j < wy.length; j++) {
      const line = (y0 + j) * W * 4;
      for (let x = 0; x < w; x++) {
        const [x0, wx] = X[x];
        let r = 0, g = 0, b = 0;
        for (let k = 0; k < wx.length; k++) {
          const p = line + (x0 + k) * 4, f = wx[k];
          r += rgba[p] * f; g += rgba[p + 1] * f; b += rgba[p + 2] * f;
        }
        row[x * 3] = r; row[x * 3 + 1] = g; row[x * 3 + 2] = b;
      }
      for (let i = 0; i < row.length; i++) out[base + i] += row[i] * wy[j];
    }
  }
  for (let i = 0; i < out.length; i++) out[i] = Math.round(out[i]);
  return out;
}

const mirrorIndex = (i, n) => {
  while (i >= n || i < 0) i = i >= n ? 2 * n - 2 - i : -i;
  return i;
};

// Python rounds an exact half to the even number; do the same, or some sizes differ by one row.
const round = (v) => (v % 1 === 0.5 ? 2 * Math.round(v / 2) : Math.round(v));

/** Photo -> network input. The gap up to a multiple of 32 is filled by mirroring the edge. */
export function prepare(rgba, W, H, side, mirror) {
  const k = side / Math.max(W, H);
  const h = Math.max(8, round(H * k)), w = Math.max(8, round(W * k));
  const ph = Math.ceil(h / 32) * 32, pw = Math.ceil(w / 32) * 32, n = mirror ? 2 : 1;
  const im = resize(rgba, W, H, w, h), data = new Float32Array(n * 3 * ph * pw);
  for (let m = 0; m < n; m++) for (let y = 0; y < ph; y++) {
    const sy = mirrorIndex(y, h);
    for (let x = 0; x < pw; x++) {
      let sx = mirrorIndex(x, w);
      if (m) sx = w - 1 - sx;
      const p = (sy * w + sx) * 3;
      for (let c = 0; c < 3; c++) data[(m * 3 + c) * ph * pw + y * pw + x] = (im[p + c] - MEAN[c]) / STD[c];
    }
  }
  return { data, dims: [n, 3, ph, pw], h, w };
}

/** Raw scores -> probabilities (3 x h x w), mirrored copy averaged in, and the mean confidence. */
export function probabilities(scores, [n, , ph, pw], h, w) {
  const P = new Float32Array(3 * h * w), size = ph * pw;
  for (let m = 0; m < n; m++) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = m * 3 * size + y * pw + x, q = y * w + (m ? w - 1 - x : x);
    const a = scores[p], b = scores[p + size], c = scores[p + 2 * size], top = Math.max(a, b, c);
    const ea = Math.exp(a - top), eb = Math.exp(b - top), ec = Math.exp(c - top), s = (ea + eb + ec) * n;
    P[q] += ea / s; P[q + h * w] += eb / s; P[q + 2 * h * w] += ec / s;
  }
  let sum = 0;
  for (let i = 0; i < h * w; i++) sum += Math.max(P[i], P[i + h * w], P[i + 2 * h * w]);
  return { P, confidence: sum / (h * w) };
}

/** Enlarge the probabilities, not the labels, so edges stay smooth. 0 other, 1 wall, 2 floor. */
export function classify(P, h, w, W, H) {
  const X = weights(w, W), Y = weights(h, H), out = new Uint8Array(W * H);
  const wide = new Float32Array(3 * h * W);
  for (let c = 0; c < 3; c++) for (let y = 0; y < h; y++) {
    const from = (c * h + y) * w, to = (c * h + y) * W;
    for (let x = 0; x < W; x++) {
      const [x0, f] = X[x];
      let v = 0;
      for (let k = 0; k < f.length; k++) v += P[from + x0 + k] * f[k];
      wide[to + x] = v;
    }
  }
  const L = h * W, best = new Float32Array(3 * W);
  for (let y = 0; y < H; y++) {
    const [y0, f] = Y[y];
    best.fill(0);
    for (let k = 0; k < f.length; k++) for (let c = 0; c < 3; c++) {
      const from = c * L + (y0 + k) * W, to = c * W;
      for (let x = 0; x < W; x++) best[to + x] += wide[from + x] * f[k];
    }
    for (let x = 0; x < W; x++) {
      const a = best[x], b = best[W + x], c = best[2 * W + x];
      out[y * W + x] = c > a && c > b ? 2 : b > a ? 1 : 0;
    }
  }
  return out;
}

/** Tiny specks take the class around them. */
export function removeSpecks(label, W, H, share = 0.0004) {
  const N = W * H, limit = share * N, queue = new Int32Array(N), ring = new Int32Array(N);
  let stamp = 0;
  for (let k = 0; k < 3; k++) {
    const seen = new Uint8Array(N);
    for (let start = 0; start < N; start++) {
      if (seen[start] || label[start] !== k) continue;
      let head = 0, tail = 0;
      queue[tail++] = start; seen[start] = 1;
      while (head < tail) {
        const p = queue[head++], x = p % W;
        if (x > 0 && !seen[p - 1] && label[p - 1] === k) { seen[p - 1] = 1; queue[tail++] = p - 1; }
        if (x < W - 1 && !seen[p + 1] && label[p + 1] === k) { seen[p + 1] = 1; queue[tail++] = p + 1; }
        if (p >= W && !seen[p - W] && label[p - W] === k) { seen[p - W] = 1; queue[tail++] = p - W; }
        if (p < N - W && !seen[p + W] && label[p + W] === k) { seen[p + W] = 1; queue[tail++] = p + W; }
      }
      if (tail >= limit) continue;
      stamp++;
      for (let i = 0; i < tail; i++) ring[queue[i]] = stamp;
      const votes = [0, 0, 0];
      for (let i = 0; i < tail; i++) {
        const p = queue[i], x = p % W, y = (p - x) / W;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const u = x + dx, v = y + dy, q = v * W + u;
          if (u < 0 || v < 0 || u >= W || v >= H || ring[q] === stamp) continue;
          ring[q] = stamp; votes[label[q]]++;
        }
      }
      if (!(votes[0] + votes[1] + votes[2])) continue;
      const winner = votes.indexOf(Math.max(...votes));
      for (let i = 0; i < tail; i++) label[queue[i]] = winner;
    }
  }
  return label;
}
