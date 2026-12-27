import {
  binary,
  binaryOperators,
  complexity,
  constant,
  readExpression,
  unary,
  unaryOperators,
  variable,
  variables,
  type BinaryOperator,
  type Expression,
  type UnaryOperator,
} from "./expression.js";
import { integer } from "./numeric.js";

export interface SearchOptions {
  /** Operators allowed inside individual terms. The outer model is a weighted sum. */
  unary?: readonly UnaryOperator[];
  binary?: readonly BinaryOperator[];
  /** Extra terms for the initial population, e.g. parts of a previously learned law. */
  seeds?: readonly Expression[];
  seed?: number;
  /** Number of fresh terms per generation. */
  populationSize?: number;
  /** Number of evolutionary rounds after initialization. */
  generations?: number;
  maxTerms?: number;
  maxComplexity?: number;
  /** Stop when training error reaches this absolute value. */
  tolerance?: number;
  /** Stop after a generation by returning false. */
  onProgress?: (progress: Progress) => boolean | void;
}
export interface Progress {
  generation: number;
  evaluations: number;
  bestTrainingError: number;
  complexity: number;
}

function operators<T extends string>(
  selected: readonly T[],
  known: readonly T[],
  label: string,
): T[] {
  for (const op of selected)
    if (!known.includes(op))
      throw new RangeError(`Unknown ${label} operator ${op}`);
  return [...new Set(selected)];
}

export function settings(options: SearchOptions) {
  const tolerance = options.tolerance ?? 0;
  if (!Number.isFinite(tolerance) || tolerance < 0)
    throw new RangeError("tolerance must be finite and nonnegative");
  return {
    tolerance,
    seed: integer(options.seed ?? 42, "seed", 0, 0xffffffff),
    populationSize: integer(
      options.populationSize ?? 128,
      "populationSize",
      1,
      100000,
    ),
    generations: integer(options.generations ?? 12, "generations", 0),
    maxTerms: integer(options.maxTerms ?? 5, "maxTerms", 1, 64),
    maxComplexity: integer(
      options.maxComplexity ?? 35,
      "maxComplexity",
      1,
      128,
    ),
    unary: operators(
      options.unary ?? ["square", "sin", "cos"],
      unaryOperators,
      "unary",
    ),
    binary: operators(
      options.binary ?? ["*", "/", "+", "-"],
      binaryOperators,
      "binary",
    ),
    seeds: options.seeds?.map(readExpression) ?? [],
  };
}
export type Settings = ReturnType<typeof settings>;

function randomSource(seed: number) {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let x = Math.imul(state ^ (state >>> 15), state | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function subtree(e: Expression, index: number): Expression {
  if (index === 0) return e;
  if ("arg" in e) return subtree(e.arg, index - 1);
  if ("left" in e) {
    const offset = index - 1 - complexity(e.left);
    return offset < 0 ? subtree(e.left, index - 1) : subtree(e.right, offset);
  }
  return e;
}
function replace(e: Expression, index: number, child: Expression): Expression {
  if (index === 0) return child;
  if ("arg" in e) return unary(e.op, replace(e.arg, index - 1, child));
  if ("left" in e) {
    const offset = index - 1 - complexity(e.left);
    return offset < 0
      ? binary(e.op, replace(e.left, index - 1, child), e.right)
      : binary(e.op, e.left, replace(e.right, offset, child));
  }
  return child;
}

/** Small trees enter first. Larger ones compete with mutations and crossover. */
function* enumerate(
  leaves: Expression[],
  config: Settings,
): Generator<Expression> {
  yield* config.seeds;
  yield* leaves;
  for (const op of config.unary) for (const x of leaves) yield unary(op, x);
  for (const op of config.binary) {
    for (const [i, x] of leaves.entries()) {
      for (const [j, y] of leaves.entries()) {
        if ((op === "+" || op === "*") && i > j) continue;
        if (i === j && (op !== "*" || config.unary.includes("square")))
          continue;
        yield binary(op, x, y);
      }
      if (op === "/") yield binary("/", constant(1), x);
      if (op === "+" || op === "-") yield binary(op, x, constant(1));
    }
  }
  // Four distinct variables can interact before any pair has a useful marginal score.
  if (leaves.length >= 4 && config.maxComplexity >= 8) {
    for (const outer of config.binary)
      for (const left of config.binary)
        for (const right of config.binary) {
          for (const fn of config.unary) {
            for (const [i, a] of leaves.entries())
              for (const [j, b] of leaves.entries()) {
                if (i === j || ((left === "*" || left === "+") && i > j))
                  continue;
                for (const c of leaves)
                  for (const d of leaves) {
                    if (c === d || c === a || c === b || d === a || d === b)
                      continue;
                    yield binary(
                      outer,
                      binary(left, a, b),
                      unary(fn, binary(right, c, d)),
                    );
                  }
              }
          }
        }
  }
  for (const x of leaves) {
    for (const y of leaves) {
      for (const inner of config.unary) {
        const transformed = unary(inner, y);
        if (config.binary.includes("*")) yield binary("*", x, transformed);
        if (config.binary.includes("/")) {
          yield binary("/", x, transformed);
          for (const shift of ["+", "-"] as const)
            if (config.binary.includes(shift)) {
              const denominator = binary(shift, constant(1), transformed);
              yield binary("/", x, denominator);
              if (x === y) yield binary("/", constant(1), denominator);
            }
        }
      }
    }
  }
  for (const x of leaves) {
    for (const op of config.unary) {
      for (const inner of config.unary) {
        const child = unary(inner, x);
        yield unary(op, child);
        if (op === "log" || op === "sqrt" || op === "exp") {
          if (config.binary.includes("+"))
            yield unary(op, binary("+", constant(1), child));
          if (config.binary.includes("-"))
            yield unary(op, binary("-", constant(1), child));
          if (config.binary.includes("*"))
            yield unary(op, binary("*", constant(-1), child));
        }
      }
      if (config.binary.includes("*")) {
        const scales = op === "exp" ? [-1, -2, -0.5, 2, 0.5] : [2, 3, 0.5];
        for (const k of scales) yield unary(op, binary("*", constant(k), x));
      }
      for (const y of leaves) {
        for (const pair of config.binary) {
          if (x !== y || pair === "*") yield unary(op, binary(pair, x, y));
        }
      }
    }
  }
}

export class Grammar {
  private readonly random: () => number;
  private readonly leaves: Expression[];
  private readonly initial: Generator<Expression>;
  private readonly seen = new Set<string>();
  constructor(
    names: string[],
    private readonly config: Settings,
  ) {
    this.random = randomSource(config.seed);
    this.leaves = names.map(variable);
    for (const seed of config.seeds) {
      for (const name of variables(seed))
        if (!names.includes(name))
          throw new RangeError(`Missing seed input ${name}`);
      if (complexity(seed) > config.maxComplexity)
        throw new RangeError("Seed exceeds maxComplexity");
    }
    this.initial = enumerate(this.leaves, config);
  }
  private pick<T>(values: readonly T[]): T {
    return values[Math.floor(this.random() * values.length)];
  }
  private vary(parents: Expression[]) {
    const { unary: one, binary: two } = this.config;
    const parent = () =>
      parents.length && this.random() < 0.8
        ? this.pick(parents)
        : this.pick(this.leaves);
    const a = parent(),
      b = parent();
    const i = Math.floor(this.random() * complexity(a));
    const target = subtree(a, i);
    const chance = this.random();
    let next: Expression;
    if (chance < 0.2)
      next = subtree(b, Math.floor(this.random() * complexity(b)));
    else if (chance < 0.32) next = this.pick(this.leaves);
    else if (one.length && (chance < 0.56 || !two.length))
      next = unary(this.pick(one), target);
    else if (two.length) {
      const rhs =
        this.random() < 0.2 ? constant(this.pick([-1, 0.5, 1, 2, 3])) : b;
      const op = this.pick(two);
      next =
        this.random() < 0.5 ? binary(op, target, rhs) : binary(op, rhs, target);
    } else next = target;
    return replace(a, i, next);
  }
  next(parents: Expression[]): Expression[] {
    const result: Expression[] = [];
    const { populationSize, maxComplexity } = this.config;
    let enumerating = true;
    for (
      let attempt = 0;
      result.length < populationSize && attempt < populationSize * 20;
      attempt++
    ) {
      let term: Expression | undefined;
      if (
        enumerating &&
        (!parents.length || result.length < populationSize / 3)
      ) {
        const sample = this.initial.next();
        if (sample.done) enumerating = false;
        else term = sample.value;
      }
      if (!term && !this.config.unary.length && !this.config.binary.length)
        break;
      term ??= this.vary(parents);
      if (complexity(term) > maxComplexity || term.op === "const") continue;
      const key = JSON.stringify(term);
      if (this.seen.has(key)) continue;
      this.seen.add(key);
      result.push(term);
    }
    return result;
  }
}

export function weightedSum(
  terms: Expression[],
  weights: number[],
  offset = 0,
): Expression {
  let result: Expression | undefined;
  for (let i = 0; i < terms.length; i++) {
    const w = weights[i];
    if (w === 0) continue;
    const negative = result !== undefined && w < 0;
    const factor = negative ? -w : w;
    const scaled =
      factor === 1 ? terms[i] : binary("*", constant(factor), terms[i]);
    result = result ? binary(negative ? "-" : "+", result, scaled) : scaled;
  }
  if (!result) return constant(offset);
  return offset === 0
    ? result
    : binary(offset < 0 ? "-" : "+", result, constant(Math.abs(offset)));
}
