import { checkColumns, checkValues } from "./expression.js";

export type Vector = Float64Array;

export function integer(
  value: number,
  label: string,
  min: number,
  max = Number.MAX_SAFE_INTEGER,
): number {
  if (!Number.isSafeInteger(value) || value < min || value > max)
    throw new RangeError(`${label} must be an integer from ${min} to ${max}`);
  return value;
}

export function dot(a: Vector, b: Vector) {
  let total = 0;
  for (let i = 0; i < a.length; i++) total += a[i] * b[i];
  return total;
}
export function addScaled(a: Vector, b: Vector, scale: number) {
  for (let i = 0; i < a.length; i++) a[i] += scale * b[i];
}
export function mean(a: ArrayLike<number>) {
  // Accumulate offsets to retain the low bits of tightly clustered measurements.
  let sum = 0;
  for (let i = 1; i < a.length; i++) sum += a[i] - a[0];
  const result = a[0] + sum / a.length;
  if (Number.isFinite(result)) return result;
  // Opposite signs can overflow the offsets even when the mean is finite.
  let scale = 0;
  for (let i = 0; i < a.length; i++) scale = Math.max(scale, Math.abs(a[i]));
  sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] / scale;
  return (sum / a.length) * scale;
}
export function norm(a: Vector) {
  return Math.sqrt(dot(a, a));
}
export function rms(a: Vector) {
  return Math.sqrt(dot(a, a) / a.length);
}

/** Reorthogonalized modified Gram-Schmidt. Each column has its own rank tolerance. */
export class QR {
  readonly basis: Vector[] = [];
  private readonly upper: number[][] = [];
  append(column: Vector): boolean {
    const v = column.slice();
    const coeffs = this.basis.map(() => 0);
    for (let pass = 0; pass < 2; pass++) {
      for (let j = 0; j < this.basis.length; j++) {
        const q = this.basis[j];
        const weight = dot(q, v);
        coeffs[j] += weight;
        addScaled(v, q, -weight);
      }
    }
    const length = norm(v);
    if (!Number.isFinite(length) || !(length > 1e-11 * norm(column)))
      return false;
    for (let i = 0; i < v.length; i++) v[i] /= length;
    this.basis.push(v);
    this.upper.push([...coeffs, length]);
    return true;
  }
  solve(target: Vector): number[] {
    const weights = this.basis.map((q) => dot(q, target));
    for (let i = weights.length - 1; i >= 0; i--) {
      weights[i] /= this.upper[i][i];
      for (let j = 0; j < i; j++) weights[j] -= this.upper[i][j] * weights[i];
    }
    return weights;
  }
}

export interface DerivativeOptions {
  /** Number of neighboring samples per fit. Defaults to up to nine in each trial. */
  window?: number;
  /** Polynomial degree, typically 2 to 5. */
  degree?: number;
  /** 0 smooths the signal, 1 estimates velocity and 2 estimates acceleration. */
  order?: number;
  /** Consecutive samples with a common trial number form a trajectory. */
  trial?: ArrayLike<number>;
}

/** Locally weighted polynomial differentiation on irregular or uniform time grids. */
export function differentiate(
  time: ArrayLike<number>,
  values: ArrayLike<number>,
  options: DerivativeOptions = {},
): Float64Array {
  return differentiateColumns(time, { values }, options).values;
}

/** Fit all signals on one time grid, returning a derivative column for each input. */
export function differentiateColumns<K extends string>(
  time: ArrayLike<number>,
  signals: Readonly<Record<K, ArrayLike<number>>>,
  options: DerivativeOptions = {},
): Record<K, Float64Array> {
  checkValues(time, "time");
  const n = time.length;
  checkColumns(signals, n);
  const { trial } = options;
  if (trial !== undefined) checkValues(trial, "trial", n);
  const order = integer(options.order ?? 1, "order", 0, 8);
  const names = Object.keys(signals) as K[];
  const inputs = names.map((name) => signals[name]);
  const outputs = names.map(() => new Float64Array(n));
  for (let start = 0, end = 0; start < n; start = end) {
    end = start + 1;
    while (end < n && (!trial || trial[end] === trial[start])) {
      if (time[end] <= time[end - 1])
        throw new RangeError(
          `Time must increase within a trial at index ${end}`,
        );
      end++;
    }
    const window = integer(
      options.window ?? Math.min(9, end - start),
      "window",
      2,
      end - start,
    );
    const degree = integer(
      options.degree ?? Math.min(3, window - 1),
      "degree",
      Math.max(1, order),
      Math.min(8, window - 1),
    );
    let factorial = 1;
    for (let k = 2; k <= order; k++) factorial *= k;
    const offsets = new Float64Array(window);
    const columns = Array.from(
      { length: degree + 1 },
      () => new Float64Array(window),
    );
    const response = new Float64Array(window);
    let qr: QR | undefined;
    let left = start;
    for (let i = start; i < end; i++) {
      while (
        left + window < end &&
        time[i] - time[left] > time[left + window] - time[i]
      )
        left++;
      const span = Math.max(
        time[i] - time[left],
        time[left + window - 1] - time[i],
      );
      // Equal offsets imply identical weights and basis. Even a single
      // changed timestamp calls for a fresh fit on the actual sample grid.
      for (let j = 0; j < window; j++) {
        const offset = time[left + j] - time[i];
        if (offsets[j] !== offset) qr = undefined;
        offsets[j] = offset;
      }
      if (!qr) {
        for (let j = 0; j < window; j++) {
          const t = offsets[j] / span;
          // Keep both endpoints in the fit even for the smallest admissible window.
          let power = (1 - ((Math.abs(t) * window) / (window + 1)) ** 3) ** 1.5;
          for (const column of columns) {
            column[j] = power;
            power *= t;
          }
        }
        qr = new QR();
        for (const column of columns)
          if (!qr.append(column))
            throw new RangeError(`Ill-conditioned time grid near index ${i}`);
      }
      const scale = span ** order;
      for (let k = 0; k < inputs.length; k++) {
        const values = inputs[k];
        for (let j = 0; j < window; j++)
          response[j] = columns[0][j] * (values[left + j] - values[i]);
        const coefficient = qr.solve(response)[order];
        const numerator = coefficient * factorial;
        // The derivative can be finite even when span ** order overflows
        // or becomes subnormal. Rescale one factor at a time in that case.
        let rate = numerator / scale;
        if (
          !Number.isFinite(scale) ||
          scale < 2 ** -1022 ||
          !Number.isFinite(numerator)
        ) {
          rate = coefficient;
          for (let d = 1; d <= order; d++) rate = (rate / span) * d;
        }
        outputs[k][i] = rate + (order === 0 ? values[i] : 0);
      }
    }
  }
  for (const output of outputs) checkValues(output, "derivative");
  return Object.fromEntries(
    names.map((name, k) => [name, outputs[k]]),
  ) as Record<K, Float64Array>;
}

export interface RegressionMetrics {
  rmse: number;
  mae: number;
  r2: number;
}

export function regressionMetrics(
  actual: ArrayLike<number>,
  predicted: ArrayLike<number>,
): RegressionMetrics {
  checkValues(actual, "actual");
  checkValues(predicted, "predicted", actual.length);
  const center = mean(actual);
  let absolute = 0,
    squared = 0,
    total = 0,
    maxError = 0,
    maxDeviation = 0;
  for (let i = 0; i < actual.length; i++) {
    const delta = Math.abs(actual[i] - predicted[i]);
    const deviation = Math.abs(actual[i] - center);
    maxError = Math.max(maxError, delta);
    maxDeviation = Math.max(maxDeviation, deviation);
    absolute += delta;
    squared += delta * delta;
    total += deviation * deviation;
  }
  const n = actual.length;
  // Scale the two sums separately. An exact large prediction can coexist with
  // tiny residuals that would round to zero in the response's units.
  const tiny = 2 ** -1022 * n;
  if (
    !Number.isFinite(squared) ||
    !Number.isFinite(total) ||
    (maxError > 0 && squared < tiny) ||
    (maxDeviation > 0 && total < tiny)
  ) {
    const errorScale = Math.min(maxError, Number.MAX_VALUE) || 1;
    const deviationScale = Math.min(maxDeviation, Number.MAX_VALUE) || 1;
    absolute = squared = total = 0;
    for (let i = 0; i < n; i++) {
      const delta = scaledDifference(actual[i], predicted[i], errorScale);
      absolute += Math.abs(delta);
      squared += delta * delta;
      total += scaledDifference(actual[i], center, deviationScale) ** 2;
    }
    return {
      rmse: Math.sqrt(squared / n) * errorScale,
      mae: (absolute / n) * errorScale,
      r2:
        total === 0
          ? Number(squared === 0)
          : squared === 0
            ? 1
            : 1 -
              (Math.sqrt(squared / total) * (errorScale / deviationScale)) ** 2,
    };
  }
  return {
    rmse: Math.sqrt(squared / actual.length),
    mae: absolute / actual.length,
    r2: total === 0 ? Number(squared === 0) : 1 - squared / total,
  };
}

function scaledDifference(x: number, y: number, scale: number) {
  const delta = x - y;
  return Number.isFinite(delta) ? delta / scale : x / scale - y / scale;
}
