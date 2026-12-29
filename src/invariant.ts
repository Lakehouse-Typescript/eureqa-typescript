import {
  checkColumns,
  complexity,
  readExpression,
  run,
  variables,
  type Columns,
  type Expression,
} from "./expression.js";
import { feature, pursue, projectSimple, type Feature } from "./fit.js";
import { weightedSum, type SearchOptions } from "./grammar.js";
import {
  differentiateColumns,
  norm,
  QR,
  type DerivativeOptions,
} from "./numeric.js";
import { search, type SearchResult } from "./search.js";

export type Rates =
  | { derivatives: Columns; time?: never; smoothing?: never }
  | {
      time: ArrayLike<number>;
      smoothing?: Omit<DerivativeOptions, "order">;
      derivatives?: never;
    };

export type InvariantOptions = SearchOptions &
  Rates & {
    validation?: Rates & { inputs: Columns };
  };

export interface InvariantMetrics {
  /** Worst ordered pair's mean log(1 + absolute slope error). */
  error: number;
  /** RMS time derivative divided by the root sum of squared contributions. */
  relativeDrift: number;
}

function prepare(inputs: Columns, rates: Rates, names: string[]) {
  const n = checkColumns(inputs);
  if (names.length < 2)
    throw new RangeError("An invariant requires at least two input columns");
  if ((rates.time === undefined) === (rates.derivatives === undefined))
    throw new RangeError("Provide either time or derivatives");
  for (const name of names) {
    if (!Object.hasOwn(inputs, name))
      throw new RangeError(`Missing state variable ${name}`);
  }
  let derivatives: Record<string, Float64Array>;
  if (rates.derivatives !== undefined) {
    checkColumns(rates.derivatives, n);
    derivatives = Object.create(null);
    for (const name of names) {
      if (!Object.hasOwn(rates.derivatives, name))
        throw new RangeError(`Missing derivative for ${name}`);
      derivatives[name] = Float64Array.from(rates.derivatives[name]);
    }
  } else {
    derivatives = differentiateColumns(
      rates.time,
      Object.fromEntries(names.map((name) => [name, inputs[name]])),
      {
        ...rates.smoothing,
        order: 1,
      },
    );
  }
  for (const name of names) {
    if (!norm(derivatives[name]))
      throw new RangeError(`Expected motion in ${name}`);
  }
  return { inputs, derivatives, n, names, ones: new Float64Array(n).fill(1) };
}

const invalid: InvariantMetrics = { error: Infinity, relativeDrift: Infinity };

/** Compare the measured slope to the one obtained by implicit differentiation.
 * For more than two variables the remaining coordinates move along the observed trajectory.
 */
function measure(
  expression: Expression,
  data: ReturnType<typeof prepare>,
): InvariantMetrics {
  const { inputs, derivatives, n, names, ones } = data;
  const used = variables(expression);
  if (
    used.length !== names.length ||
    !names.every((name) => used.includes(name))
  )
    return invalid;
  const total = new Float64Array(n);
  const gradients: Float64Array[] = [];
  let magnitude = 0;
  for (const name of names) {
    const batch = run(expression, inputs, n, { [name]: ones });
    if (!batch.values.every(Number.isFinite)) return invalid;
    const partial = batch.derivative!;
    gradients.push(partial);
    let energy = 0;
    for (let i = 0; i < n; i++) {
      const term = partial[i] * derivatives[name][i];
      total[i] += term;
      energy += term * term;
    }
    if (!Number.isFinite(energy) || !(energy > 0)) return invalid;
    magnitude += energy;
  }
  if (!Number.isFinite(magnitude)) return invalid;
  let error = 0;
  for (let a = 0; a < names.length; a++) {
    const partial = gradients[a];
    for (let b = 0; b < names.length; b++) {
      if (a === b) continue;
      const rate = derivatives[names[b]];
      let sum = 0,
        count = 0;
      for (let i = 0; i < n; i++) {
        const divisor = partial[i] * rate[i];
        if (!divisor || !Number.isFinite(divisor)) continue;
        // The residual dx_a/dx_b - predicted slope reduces to (dF/dt)/(F_a * dx_b/dt).
        sum += Math.log1p(Math.abs(total[i] / divisor));
        count++;
      }
      if (count < n / 2) return invalid;
      error = Math.max(error, sum / count);
    }
  }
  return { error, relativeDrift: norm(total) / Math.sqrt(magnitude) };
}

export function scoreInvariant(
  expression: Expression,
  inputs: Columns,
  rates: Rates,
): InvariantMetrics {
  return {
    ...measure(
      readExpression(expression),
      prepare(inputs, rates, Object.keys(inputs)),
    ),
  };
}

/** Search for a nontrivial conserved quantity involving all supplied state variables. */
export function discoverInvariant(
  inputs: Columns,
  options: InvariantOptions,
): SearchResult {
  const names = Object.keys(inputs);
  const train = prepare(inputs, options, names);
  const valid =
    options.validation &&
    prepare(options.validation.inputs, options.validation, names);
  return search(names, options, {
    trainingRows: train.n,
    validationRows: valid?.n ?? 0,
    floor: 1e-11,
    make(expression) {
      const batch = run(expression, train.inputs, train.n, train.derivatives);
      if (!batch.values.every(Number.isFinite)) return;
      // Keep exact one-term integrals available for scoring even when dF/dt vanishes.
      const found = feature(
        expression,
        complexity(expression),
        batch.derivative!,
      );
      if (found || !batch.derivative!.every((x) => x === 0)) return found;
      return {
        expression,
        size: complexity(expression),
        column: batch.derivative!,
        norm: 0,
        center: 0,
        quality: Infinity,
      };
    },
    score(expression, validation) {
      return measure(expression, validation ? valid! : train).error;
    },
    fit(pool, fresh, record, config) {
      for (const term of fresh) {
        if (term.size >= 3) record(term.expression, [term]);
      }
      if (config.maxTerms < 2) return;
      const usable = pool.filter((f) => f.norm > 0);
      const simple = usable.filter((f) => f.size <= 3);
      const project = projectSimple(usable, config.maxTerms - 1);
      for (const anchor of fresh) {
        if (anchor.size <= 2 || !anchor.norm) continue;
        const target = anchor.column.map((v) => -v);
        const support = project(target);
        if (
          !support.length ||
          support.reduce((n, t) => n + t.size + 1, anchor.size) >
            config.maxComplexity
        )
          continue;
        const qr = new QR();
        if (!support.every((term) => qr.append(term.column))) continue;
        report(anchor, support, qr.solve(target));
      }
      function report(anchor: Feature, terms: Feature[], weights: number[]) {
        if (!weights.every(Number.isFinite)) return;
        const all = [anchor, ...terms];
        const factors = [
          1,
          ...weights.map((w) =>
            Math.abs(Math.abs(w) - 1) < 1e-12 ? Math.sign(w) : w,
          ),
        ];
        const expr = weightedSum(
          all.map((t) => t.expression),
          factors,
        );
        record(expr, all);
      }
      const anchors = new Set([
        ...simple.slice(0, 24),
        ...usable.slice(0, 10),
        ...fresh.filter((f) => f.norm > 0).slice(0, 6),
      ]);
      for (const anchor of anchors) {
        const target = anchor.column.map((v) => -v);
        const available = config.maxComplexity - anchor.size - 1;
        if (available < 1) continue;
        for (const subset of [simple, usable]) {
          const rest = subset.filter((t) => t !== anchor);
          pursue(
            target,
            rest,
            config.maxTerms - 1,
            available,
            (terms, weights) => report(anchor, terms, weights),
          );
          if (simple.length === usable.length) break;
        }
      }
    },
  });
}
