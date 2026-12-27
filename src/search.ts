import { complexity, formatExpression, type Expression } from "./expression.js";
import {
  Grammar,
  settings,
  type SearchOptions,
  type Settings,
} from "./grammar.js";
import type { Feature } from "./fit.js";

export type { Progress, SearchOptions } from "./grammar.js";

export interface Candidate {
  expression: Expression;
  equation: string;
  complexity: number;
  trainError: number;
  /** Validation error when a validation set is supplied. Otherwise training error. */
  error: number;
}

export interface SearchResult {
  best: Candidate;
  frontier: Candidate[];
  evaluations: number;
  generations: number;
  trainingRows: number;
  validationRows: number;
}
export type RecordModel = (
  expression: Expression,
  features: Feature[],
) => number;
export interface Objective {
  trainingRows: number;
  validationRows: number;
  floor: number;
  make: (expression: Expression) => Feature | undefined;
  score: (expression: Expression, validation: boolean) => number;
  fit: (
    pool: Feature[],
    fresh: Feature[],
    record: RecordModel,
    config: Settings,
    generation: number,
  ) => void;
}

function byQuality(a: Feature, b: Feature) {
  return a.quality - b.quality || a.size - b.size;
}

export function search(
  names: string[],
  options: SearchOptions,
  objective: Objective,
): SearchResult {
  const config = settings(options);
  const grammar = new Grammar(names, config);
  const archive = new Map<number, Candidate>();
  let pool: Feature[] = [];
  let evaluations = 0;
  let generations = 0;
  const stop = Math.max(objective.floor, config.tolerance);
  let champion: Candidate | undefined;

  const record: RecordModel = (expression, features) => {
    const size = complexity(expression);
    if (size > config.maxComplexity) return Infinity;
    evaluations++;
    const trainError = objective.score(expression, false);
    if (!Number.isFinite(trainError)) return Infinity;
    for (const feature of features)
      feature.quality = Math.min(feature.quality, trainError);
    if (trainError < (archive.get(size)?.trainError ?? Infinity)) {
      const candidate = {
        expression,
        equation: formatExpression(expression),
        complexity: size,
        trainError,
        error: trainError,
      };
      archive.set(size, candidate);
      if (!champion || trainError < champion.trainError) champion = candidate;
    }
    return trainError;
  };

  for (let generation = 0; generation <= config.generations; generation++) {
    const parents = pool
      .slice(0, Math.max(4, Math.floor(config.populationSize / 3)))
      .map((f) => f.expression);
    const expressions = grammar.next(parents);
    if (!expressions.length && generation > 0) break;
    generations = generation;
    const fresh: Feature[] = [];
    for (const expr of expressions) {
      const candidate = objective.make(expr);
      if (candidate) fresh.push(candidate);
    }
    pool.push(...fresh);
    objective.fit(pool, fresh, record, config, generation);
    pool.sort(byQuality);
    // Keep strong predictors and a reserve of small building blocks for crossover.
    const limit = config.populationSize;
    if (pool.length > limit) {
      const keep = Math.ceil(limit * 0.75);
      const simple = pool
        .slice(keep)
        .sort((a, b) => a.size - b.size || byQuality(a, b));
      pool = pool.slice(0, keep).concat(simple.slice(0, limit - keep));
    }
    const proceed = options.onProgress?.({
      generation,
      evaluations,
      bestTrainingError: champion?.trainError ?? Infinity,
      complexity: champion?.complexity ?? 0,
    });
    if (proceed === false || (champion && champion.trainError <= stop)) break;
  }

  // Validation participates only after evolution, including early stopping, has finished.
  const frontier: Candidate[] = [];
  for (const candidate of [...archive.values()].sort(
    (a, b) => a.complexity - b.complexity,
  )) {
    if (objective.validationRows)
      candidate.error = objective.score(candidate.expression, true);
    if (
      Number.isFinite(candidate.error) &&
      candidate.error < (frontier.at(-1)?.error ?? Infinity)
    )
      frontier.push(candidate);
  }
  if (!frontier.length)
    throw new RangeError(
      "No finite model found. Check the variables, operators and complexity budget.",
    );
  const threshold = Math.max(
    frontier.at(-1)!.error * 1.01 + objective.floor,
    config.tolerance,
  );
  const best = frontier.find((c) => c.error <= threshold)!;
  return {
    best,
    frontier,
    evaluations,
    generations,
    trainingRows: objective.trainingRows,
    validationRows: objective.validationRows,
  };
}
