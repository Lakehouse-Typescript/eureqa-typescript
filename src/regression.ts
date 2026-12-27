import {
  binary,
  checkColumns,
  checkValues,
  complexity,
  constant,
  run,
  unary,
  type Columns,
  type Expression,
} from "./expression.js";
import { feature, fitConstants, pursue, type Feature } from "./fit.js";
import { weightedSum, type SearchOptions } from "./grammar.js";
import { dot, mean, rms } from "./numeric.js";
import { search, type SearchResult } from "./search.js";

export interface RegressionOptions extends SearchOptions {
  /** Include a fitted constant term. Defaults to true. */
  intercept?: boolean;
  /** Tune internal parameters of promising nonlinear expressions. Defaults to true. */
  refine?: boolean;
  validation?: { inputs: Columns; target: ArrayLike<number> };
}

function checkSet(inputs: Columns, target: ArrayLike<number>, names: string[]) {
  const n = checkColumns(inputs);
  checkValues(target, "target", n);
  for (const name of names)
    if (!Object.hasOwn(inputs, name))
      throw new RangeError(`Missing input column ${name}`);
  return { inputs, target: Float64Array.from(target), n };
}

function snap(value: number) {
  const rounded = Math.round(value);
  return rounded !== 0 && Math.abs(value - rounded) < 1e-12 ? rounded : value;
}

// Offer a shorter expression alongside the original so the objective can judge the rounding.
function simplify(tree: Expression): Expression {
  if (tree.op === "var") return tree;
  if (tree.op === "const")
    return constant(Math.abs(tree.value) < 1e-12 ? 0 : snap(tree.value));
  if ("arg" in tree) return unary(tree.op, simplify(tree.arg));
  const a = simplify(tree.left),
    b = simplify(tree.right);
  if (tree.op === "+" && a.op === "const" && !a.value) return b;
  if ((tree.op === "+" || tree.op === "-") && b.op === "const" && !b.value)
    return a;
  if (tree.op === "*" && a.op === "const" && a.value === 1) return b;
  if ((tree.op === "*" || tree.op === "/") && b.op === "const" && b.value === 1)
    return a;
  return binary(tree.op, a, b);
}
function hasConstant(tree: Expression): boolean {
  if ("arg" in tree) return hasConstant(tree.arg);
  if ("left" in tree) return hasConstant(tree.left) || hasConstant(tree.right);
  return tree.op === "const";
}

/** Search for an explicit real-valued function of the input columns. */
export function symbolicRegression(
  inputs: Columns,
  target: ArrayLike<number>,
  options: RegressionOptions = {},
): SearchResult {
  const names = Object.keys(inputs);
  const train = checkSet(inputs, target, names);
  const valid =
    options.validation &&
    checkSet(options.validation.inputs, options.validation.target, names);
  const intercept = options.intercept ?? true;
  const center = intercept ? mean(train.target) : 0;
  const response = train.target.map((v) => v - center);
  const scale = rms(response);
  const floor = Math.max(scale * 1e-12, Math.abs(center) * Number.EPSILON * 4);
  const tuned = new Set<string>();
  return search(names, options, {
    trainingRows: train.n,
    validationRows: valid?.n ?? 0,
    floor,
    make(expression) {
      const column = run(expression, train.inputs, train.n).values;
      const offset = intercept ? mean(column) : 0;
      if (offset) for (let i = 0; i < column.length; i++) column[i] -= offset;
      return feature(expression, complexity(expression), column, offset);
    },
    score(expression, validation) {
      const data = validation ? valid! : train;
      const { values } = run(expression, data.inputs, data.n);
      for (let i = 0; i < data.n; i++) values[i] -= data.target[i];
      return rms(values);
    },
    fit(pool, fresh, record, config, generation) {
      let best = Infinity;
      function offer(expr: Expression, terms: Feature[]) {
        const score = record(expr, terms);
        best = Math.min(best, score);
        return score;
      }
      if (generation === 0) offer(constant(center), []);
      if (scale === 0) return;
      const models: { expr: Expression; score: number; terms: Feature[] }[] =
        [];
      function fit(terms: Feature[], coefficients: number[]) {
        let offset = center;
        const weights = coefficients.map((weight, i) => {
          offset -= weight * terms[i].center;
          return snap(weight);
        });
        if (!Number.isFinite(offset) || !weights.every(Number.isFinite)) return;
        if (Math.abs(offset) <= floor) offset = 0;
        const trees = terms.map((t) => t.expression);
        if (offset !== 0) offer(weightedSum(trees, weights), terms);
        const expr = weightedSum(trees, weights, snap(offset));
        const score = offer(expr, terms);
        if (Number.isFinite(score))
          models.push({ expr, score, terms: terms.slice() });
      }
      for (const term of fresh) {
        offer(term.expression, [term]);
        const weight = dot(term.column, response) / term.norm ** 2;
        fit([term], [weight]);
        if (intercept) {
          const raw = weight * term.norm ** 2 + train.n * term.center * center;
          const throughZero =
            raw / (term.norm ** 2 + train.n * term.center ** 2);
          if (Number.isFinite(throughZero))
            offer(weightedSum([term.expression], [snap(throughZero)]), [term]);
        }
      }
      const ranked = [...pool].sort(
        (a, b) => a.quality - b.quality || a.size - b.size,
      );
      const simple = [...pool].sort(
        (a, b) => a.size - b.size || a.quality - b.quality,
      );
      const starters = new Set([...ranked.slice(0, 5), ...simple.slice(0, 5)]);
      // A small independent pool reduces the temptation to approximate a simple sum with an elaborate term.
      for (const subset of [pool, pool.filter((f) => f.size <= 3)]) {
        pursue(response, subset, config.maxTerms, config.maxComplexity, fit);
        for (const first of starters) {
          if (subset.includes(first))
            pursue(
              response,
              subset,
              config.maxTerms,
              config.maxComplexity,
              fit,
              [first],
            );
        }
      }
      if (options.refine === false || best <= Math.max(config.tolerance, floor))
        return;
      // Free a frequency and phase on a unary term. Its outer scale starts at the fitted value.
      const tunable = ranked.filter(
        (t) =>
          "arg" in t.expression &&
          ["cos", "sin", "exp", "tanh"].includes(t.expression.op),
      );
      for (const term of tunable.slice(0, 6)) {
        const node = term.expression;
        if (!("arg" in node) || !config.binary.includes("*")) continue;
        const arg =
          node.arg.op === "*" && node.arg.left.op === "const"
            ? node.arg
            : binary("*", constant(1), node.arg);
        const shifted =
          config.binary.includes("+") && node.op !== "exp"
            ? binary("+", arg, constant(0))
            : arg;
        const weight = dot(term.column, response) / term.norm ** 2;
        if (!Number.isFinite(weight)) continue;
        const amplitude = binary(
          "*",
          constant(weight),
          unary(node.op, shifted),
        );
        const offset = center - weight * term.center;
        if (!Number.isFinite(offset)) continue;
        const expr = intercept
          ? binary("+", amplitude, constant(offset))
          : amplitude;
        models.push({ expr, score: term.quality, terms: [term] });
      }
      let count = 0;
      for (const { expr, terms } of models.sort((a, b) => a.score - b.score)) {
        if (
          !terms.some((t) => t.size > 1) ||
          complexity(expr) > config.maxComplexity
        )
          continue;
        const key = JSON.stringify(expr);
        if (!hasConstant(expr) || tuned.has(key)) continue;
        tuned.add(key);
        if (!run(expr, train.inputs, train.n).values.every(Number.isFinite))
          continue;
        const tunedTree = fitConstants(expr, train.inputs, train.target, {
          iterations: 20,
        });
        offer(tunedTree, terms);
        offer(simplify(tunedTree), terms);
        if (++count === 8) break;
      }
    },
  });
}
