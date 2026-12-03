// Gait biomarker extraction from a phone/watch accelerometer stream (runs in browser and Node).
// Output follows the 12-feature order used by models/neuro_gait_biomarker.onnx.
export const FS = 50;
export const FEATURES = [
  ["cadence_hz", "Stride frequency", "Hz"],
  ["stride_cv", "Stride-time variability (CV)", ""],
  ["stride_iqr_ratio", "Stride-time spread (IQR / median)", ""],
  ["swing_cv", "Step-time variability (CV)", ""],
  ["stance_duty_factor", "Stance duty factor", ""],
  ["double_support_frac", "Double-support fraction", ""],
  ["bilateral_asymmetry", "Left/right step asymmetry", ""],
  ["pci_norm", "Phase coordination index", ""],
  ["stride_regularity", "Stride regularity (autocorr.)", ""],
  ["step_symmetry", "Step symmetry", ""],
  ["tremor_loco_logratio", "Tremor / locomotor power (log)", ""],
  ["spectral_entropy", "Spectral entropy", ""],
];
// Features a single body-worn IMU measures in a way comparable with the insole training data.
export const IMU_MEASURED = [0, 1, 2, 3, 6, 7];

const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const std = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length); };
const quantile = (a, q) => { const s = [...a].sort((x, y) => x - y), p = (s.length - 1) * q, lo = Math.floor(p); return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (p - lo); };
const median = a => quantile(a, 0.5);

export function resample(times, columns, fs = FS) {
  const t0 = times[0], t1 = times[times.length - 1], n = Math.floor((t1 - t0) * fs) + 1;
  const out = columns.map(() => new Float64Array(n));
  let j = 0;
  for (let i = 0; i < n; i++) {
    const t = t0 + i / fs;
    while (j < times.length - 2 && times[j + 1] < t) j++;
    const span = times[j + 1] - times[j] || 1e-9, w = Math.min(1, Math.max(0, (t - times[j]) / span));
    columns.forEach((c, k) => { out[k][i] = c[j] * (1 - w) + c[j + 1] * w; });
  }
  return out;
}

function movingAverage(x, win) {
  const out = new Float64Array(x.length), half = Math.floor(win / 2);
  let s = 0, count = 0, lo = 0, hi = -1;
  for (let i = 0; i < x.length; i++) {
    const a = Math.max(0, i - half), b = Math.min(x.length - 1, i + half);
    while (hi < b) { s += x[++hi]; count++; }
    while (lo < a) { s -= x[lo++]; count--; }
    out[i] = s / count;
  }
  return out;
}

function autocorr(x, maxLag) {
  const m = mean(x), z = x.map(v => v - m), d = z.reduce((s, v) => s + v * v, 0) || 1e-12;
  const out = new Float64Array(maxLag + 1);
  for (let l = 0; l <= maxLag; l++) { let s = 0; for (let i = 0; i + l < z.length; i++) s += z[i] * z[i + l]; out[l] = s / d; }
  return out;
}

function argmaxRange(a, lo, hi) { let best = lo; for (let i = lo; i <= hi; i++) if (a[i] > a[best]) best = i; return best; }

function powerSpectrum(x, fs) {
  // Plain DFT on a Hann-windowed signal; fine for <= 60 s at 50 Hz.
  const n = x.length, m = mean(x), half = Math.floor(n / 2), p = new Float64Array(half + 1);
  const w = Array.from(x, (v, i) => (v - m) * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1))));
  for (let k = 0; k <= half; k++) {
    let re = 0, im = 0; const step = -2 * Math.PI * k / n;
    for (let i = 0; i < n; i++) { re += w[i] * Math.cos(step * i); im += w[i] * Math.sin(step * i); }
    p[k] = re * re + im * im + 1e-10;
  }
  return { p, freq: Array.from(p, (_, k) => k * fs / n) };
}

/**
 * @param {number[][]} acc rows of [ax, ay, az] in g, already at FS Hz
 * @param {number[]} fill  12 values used for features a single IMU cannot measure
 */
export function gaitBiomarkers(acc, fill) {
  if (acc.length < FS * 12) throw new Error("Need at least 12 seconds of walking.");
  const mag = Float64Array.from(acc, r => Math.hypot(r[0], r[1], r[2]));
  const trend = movingAverage(mag, FS);
  const smooth = movingAverage(mag.map((v, i) => v - trend[i]), 5);
  const sd = std(smooth);
  if (sd < 0.025) throw new Error("Very little movement detected. Walk at a normal pace with the phone on your body.");
  const acf = autocorr(smooth, 2 * FS);
  const stepLag = argmaxRange(acf, Math.round(0.3 * FS), Math.round(0.8 * FS));
  const lo = Math.min(2 * FS - 1, Math.round(1.6 * stepLag)), hi = Math.min(2 * FS, Math.round(2.4 * stepLag));
  const strideLag = argmaxRange(acf, lo, hi);
  if (acf[strideLag] < 0.2) throw new Error("No steady walking rhythm found. Walk continuously in a straight line.");

  const thr = mean(smooth) + 0.3 * sd, minGap = Math.round(0.6 * stepLag), peaks = [];
  for (let i = 1; i < smooth.length - 1; i++) {
    if (smooth[i] > thr && smooth[i] >= smooth[i - 1] && smooth[i] > smooth[i + 1]) {
      if (peaks.length && i - peaks[peaks.length - 1] < minGap) { if (smooth[i] > smooth[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i; }
      else peaks.push(i);
    }
  }
  const steps = [];
  for (let i = 1; i < peaks.length; i++) { const s = (peaks[i] - peaks[i - 1]) / FS; if (s >= 0.25 && s <= 1.2) steps.push(s); }
  if (steps.length < 12) throw new Error("Too few clear steps detected. Record a longer, continuous walk.");
  const strides = steps.slice(1).map((s, i) => s + steps[i]);
  const odd = steps.filter((_, i) => i % 2), even = steps.filter((_, i) => i % 2 === 0);
  const phi = []; for (let i = 0; i + 1 < steps.length; i += 2) phi.push(360 * steps[i] / (steps[i] + steps[i + 1]));
  const phiM = mean(phi);
  const { p, freq } = powerSpectrum(Array.from(mag), FS);
  const band = (a, b) => p.reduce((s, v, k) => s + (freq[k] >= a && freq[k] < b ? v : 0), 0);
  const tot = p.slice(1).reduce((s, v) => s + v, 0), pn = Array.from(p.slice(1), v => v / tot);
  const entropy = -pn.reduce((s, v) => s + v * Math.log(v + 1e-12), 0) / Math.log(pn.length);

  const measured = [
    1 / median(strides), std(strides) / mean(strides), (quantile(strides, .75) - quantile(strides, .25)) / median(strides),
    std(steps) / mean(steps), fill[4], fill[5], Math.abs(mean(odd) - mean(even)) / mean(steps),
    std(phi) / phiM + mean(phi.map(v => Math.abs(v - 180))) / 180, acf[strideLag],
    Math.max(0, Math.min(1, acf[stepLag] / acf[strideLag])), Math.log((band(5, 12) + 1e-4) / (band(0.5, 2.5) + 1e-4)), entropy,
  ];
  // Model inputs: only sensor-comparable features are measured; the rest use cohort medians.
  const modelInput = measured.map((v, i) => IMU_MEASURED.includes(i) ? v : fill[i]);
  return { measured, modelInput, steps: steps.length, seconds: acc.length / FS, cadenceSpm: 60 / mean(steps) };
}

/** Robust personal-baseline drift. Positive = worse. */
export const DRIFT_KEYS = [[1, 1], [2, 1], [3, 1], [6, 1], [7, 1], [0, -1]];
export function driftScore(baseline, x) {
  const zs = DRIFT_KEYS.map(([i, dir]) => {
    const col = baseline.map(b => b[i]), m = median(col), mad = median(col.map(v => Math.abs(v - m)));
    const scale = 1.4826 * mad + 0.08 * Math.abs(m) + 1e-4;
    return dir * (x[i] - m) / scale;
  });
  // Average of positive (worsening) deviations, so improvements do not mask a worsening signal.
  return zs.reduce((s, z) => s + Math.max(0, z), 0) / zs.length * 2;
}

export function alertLevel(drifts) {
  const last5 = drifts.slice(-5), last4 = drifts.slice(-4);
  if (last5.length >= 3 && last5.filter(d => d >= 2).length >= 3) return 2;
  if (last4.filter(d => d >= 1.5).length >= 2) return 1;
  return 0;
}
