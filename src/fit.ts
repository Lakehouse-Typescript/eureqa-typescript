import {
  binary,
  checkColumns,
  checkValues,
  constant,
  readExpression,
  run,
  unary,
  variable,
  variables,
  type Columns,
  type Expression,
} from "./expression.js";
import { addScaled, dot, integer, norm, QR, type Vector } from "./numeric.js";

export interface Feature {
  expression: Expression;
  size: number;
  column: Vector;
  norm: number;
  center: number;
  quality: number;
}

export function feature(
  expression: Expression,
  size: number,
  column: Vector,
  center = 0,
): Feature | undefined {
  const length = norm(column);
  if (!Number.isFinite(length) || !length) return;
  return { expression, size, column, center, norm: length, quality: Infinity };
}

/** Forward selection by reduction in squared residual after projection on the active set. */
export function pursue(
  target: Vector,
  pool: Feature[],
  limit: number,
  maxSize: number,
  visit: (terms: Feature[], weights: number[]) => void,
  initial: Feature[] = [],
) {
  const qr = new QR();
  const terms: Feature[] = [];
  const residual = target.slice();
  let size = 0;
  function include(term: Feature) {
    if (!qr.append(term.column)) return false;
    terms.push(term);
    size += term.size + (terms.length > 1 ? 1 : 0);
    const q = qr.basis.at(-1)!;
    addScaled(residual, q, -dot(q, residual));
    visit(terms, qr.solve(target));
    return true;
  }
  for (const term of initial) if (!include(term)) return;
  const floor = norm(target) * 1e-13;
  while (terms.length < limit && norm(residual) > floor) {
    let best: Feature | undefined;
    let gain = 0;
    for (const term of pool) {
      if (
        terms.includes(term) ||
        size + term.size + (terms.length ? 1 : 0) > maxSize
      )
        continue;
      let projected = term.norm * term.norm;
      for (const q of qr.basis) projected -= dot(q, term.column) ** 2;
      // Recompute the small difference explicitly for nearly collinear terms.
      if (projected < 1e-10 * term.norm ** 2) {
        const v = term.column.slice();
        for (const q of qr.basis) addScaled(v, q, -dot(q, v));
        projected = dot(v, v);
        if (projected <= 1e-22 * term.norm ** 2) continue;
      }
      const improvement =
        Math.abs(dot(residual, term.column)) / Math.sqrt(projected);
      if (
        improvement > gain * (1 + 1e-12) ||
        (improvement >= gain * (1 - 1e-12) && best && term.size < best.size)
      ) {
        best = term;
        gain = improvement;
      }
    }
    if (!best || gain <= floor || !include(best)) break;
  }
}

function mapConstants(
  expr: Expression,
  replace: (value: number) => Expression,
): Expression {
  if (expr.op === "const") return replace(expr.value);
  if (expr.op === "var") return expr;
  if ("arg" in expr) return unary(expr.op, mapConstants(expr.arg, replace));
  return binary(
    expr.op,
    mapConstants(expr.left, replace),
    mapConstants(expr.right, replace),
  );
}

export interface FitOptions {
  iterations?: number;
  /** Zero-based literal indices in left-to-right order. Defaults to all constants. */
  parameters?: readonly number[];
}

/** Damped Gauss-Newton with analytic Jacobian columns and an augmented QR solve. */
export function fitConstants(
  expression: Expression,
  inputs: Columns,
  target: ArrayLike<number>,
  options: FitOptions = {},
): Expression {
  const iterations = integer(options.iterations ?? 30, "iterations", 0);
  const tree = readExpression(expression);
  const selected = options.parameters && new Set(options.parameters);
  const n = checkColumns(inputs);
  checkValues(target, "target", n);
  for (const name of variables(tree))
    if (!Object.hasOwn(inputs, name))
      throw new RangeError(`Missing input column ${name}`);
  const values: number[] = [];
  let prefix = "_p";
  while (Object.keys(inputs).some((key) => key.startsWith(prefix)))
    prefix += "_";
  let index = 0;
  const model = mapConstants(tree, (value) => {
    if (selected && !selected.has(index++)) return constant(value);
    values.push(value);
    return variable(prefix + (values.length - 1));
  });
  const p = values.length;
  if (selected && p !== selected.size)
    throw new RangeError("Unknown parameter index");
  if (p > 64)
    throw new RangeError("At most 64 parameters can be tuned together");
  const data: Record<string, ArrayLike<number>> = { ...inputs };
  const ones = new Float64Array(n).fill(1);
  function residual(parameters: number[]) {
    for (let j = 0; j < p; j++)
      data[prefix + j] = new Float64Array(n).fill(parameters[j]);
    const batch = run(model, data, n).values;
    for (let i = 0; i < n; i++) batch[i] = target[i] - batch[i];
    return batch;
  }
  let r = residual(values);
  checkValues(r, "initial residual");
  let error = dot(r, r);
  let damping = 1e-3;
  for (let step = 0; step < iterations && p && error > 0; step++) {
    const qr = new QR();
    for (let j = 0; j < p; j++) {
      const derivative = run(model, data, n, {
        [prefix + j]: ones,
      }).derivative!;
      const column = new Float64Array(n + p);
      column.set(derivative);
      column[n + j] = Math.sqrt(damping) * Math.max(norm(derivative), 1e-12);
      if (!qr.append(column)) break;
    }
    if (qr.basis.length !== p) break;
    const padded = new Float64Array(n + p);
    padded.set(r);
    const delta = qr.solve(padded);
    const next = values.map((v, i) => v + delta[i]);
    const nextResidual = residual(next);
    const nextError = dot(nextResidual, nextResidual);
    if (nextError < error && next.every(Number.isFinite)) {
      values.splice(0, p, ...next);
      r = nextResidual;
      const improvement = error - nextError;
      error = nextError;
      damping = Math.max(1e-12, damping / 3);
      if (improvement <= error * 1e-13) break;
    } else {
      residual(values);
      damping *= 10;
      if (damping > 1e12) break;
    }
  }
  let position = 0;
  index = 0;
  return mapConstants(tree, (value) =>
    selected && !selected.has(index++)
      ? constant(value)
      : constant(values[position++]),
  );
}

/** Fit against all independent low-order features before pruning correlated alternatives. */
export function projectSimple(pool: Feature[], limit: number) {
  const basis = new QR();
  const active: Feature[] = [];
  for (const term of pool) {
    if (term.size <= 2 && active.length < 48 && basis.append(term.column))
      active.push(term);
  }
  return (target: Vector) => {
    const weights = basis.solve(target);
    const floor = 1e-11 * norm(target);
    return active
      .map((term, i) => ({ term, effect: Math.abs(weights[i]) * term.norm }))
      .filter((t) => t.effect > floor)
      .sort((a, b) => b.effect - a.effect)
      .slice(0, limit)
      .map((t) => t.term);
  };
}
