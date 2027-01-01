#!/usr/bin/env node
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import {
  differentiate,
  discoverInvariant,
  parseTable,
  predict,
  readExpression,
  symbolicRegression,
  type BinaryOperator,
  type Rates,
  type SearchOptions,
  type UnaryOperator,
} from "./index.js";

const usage = `eureqa-ts: Discover equations from numeric tables

Usage:
  eureqa-ts fit <table> --inputs x,z --target y
  eureqa-ts fit <table> --inputs angle,speed --derivative speed --time t
  eureqa-ts invariant <table> --inputs x,v --time t
  eureqa-ts invariant <table> --inputs x,v --rates v,a
  eureqa-ts predict <table> --model result.json

Use a comma, tab or whitespace delimited table with column names on line one.
Use - for standard input. Save --json output to reuse the selected model.

  --validation <table>     Rank the final models on separate observations
  --seed <integer>         Reproducible evolution (default 42)
  --generations <integer>  Evolutionary rounds (default 12)
  --population <integer>   Fresh terms per round (default 128)
  --max-terms <integer>    Maximum terms in the outer sum (default 5)
  --max-complexity <n>     Maximum expression nodes (default 35)
  --tolerance <number>     Absolute error tolerance
  --unary <list>           Comma-separated functions, e.g. square,sin,cos
  --binary <list>          Comma-separated operators, e.g. "*,/"
  --window <integer>       Samples per local fit (default up to 9)
  --degree <integer>       Local polynomial degree (default up to 3)
  --trial <column>         Separate consecutive trajectories
  --order <integer>        Target derivative order (default 1)
  --json                   Print the full result as JSON
  -h, --help               Show this help
      --version            Print the installed version

Example:
  eureqa-ts fit samples.csv --inputs x --target y --json`;

function main() {
  if (process.argv.length === 3 && process.argv[2] === "--version") {
    const { version } = createRequire(import.meta.url)("../package.json") as { version: string };
    console.log(version);
    return;
  }
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      inputs: { type: "string" },
      target: { type: "string" },
      derivative: { type: "string" },
      time: { type: "string" },
      rates: { type: "string" },
      validation: { type: "string" },
      model: { type: "string" },
      seed: { type: "string" },
      generations: { type: "string" },
      population: { type: "string" },
      "max-terms": { type: "string" },
      "max-complexity": { type: "string" },
      tolerance: { type: "string" },
      unary: { type: "string" },
      binary: { type: "string" },
      window: { type: "string" },
      degree: { type: "string" },
      trial: { type: "string" },
      order: { type: "string" },
      json: { type: "boolean" },
      help: { type: "boolean", short: "h" },
    },
  });
  if (values.help || process.argv.length === 2) return console.log(usage);
  const [command, path] = positionals;
  if (
    !["fit", "invariant", "predict"].includes(command) ||
    positionals.length !== 2
  )
    throw new Error("Expected a command and one input table. See --help.");
  const read = (file: string) => readFileSync(file === "-" ? 0 : file, "utf8");
  if (path === "-" && (values.model === "-" || values.validation === "-"))
    throw new Error("Use standard input for one file");
  const data = parseTable(read(path));
  if (command === "predict") {
    if (!values.model) throw new Error("Specify --model");
    const saved = JSON.parse(read(values.model));
    const model = readExpression(
      saved?.best?.expression ?? saved?.expression ?? saved,
    );
    const result = predict(model, data);
    return console.log(
      values.json
        ? JSON.stringify([...result])
        : "prediction\n" + result.join("\n"),
    );
  }
  if (!values.inputs) throw new Error("Specify --inputs");
  const names = values.inputs.split(",");
  if (new Set(names).size !== names.length)
    throw new Error("Input names must be unique");
  const options: SearchOptions = {};
  for (const [key, value] of [
    ["seed", values.seed],
    ["populationSize", values.population],
    ["generations", values.generations],
    ["maxTerms", values["max-terms"]],
    ["maxComplexity", values["max-complexity"]],
    ["tolerance", values.tolerance],
  ] as const)
    if (value !== undefined) options[key] = Number(value);
  if (values.unary !== undefined)
    options.unary = values.unary
      ? (values.unary.split(",") as UnaryOperator[])
      : [];
  if (values.binary !== undefined)
    options.binary = values.binary
      ? (values.binary.split(",") as BinaryOperator[])
      : [];
  const validation = values.validation
    ? parseTable(read(values.validation))
    : undefined;
  type Data = ReturnType<typeof parseTable>;
  function column(table: Data, name: string) {
    if (!Object.hasOwn(table, name)) throw new Error(`Missing column ${name}`);
    return table[name];
  }
  function columns(table: Data) {
    return Object.fromEntries(names.map((name) => [name, column(table, name)]));
  }
  function timeSeries(table: Data) {
    if (!values.time)
      throw new Error("Specify --time for numerical derivatives");
    return {
      time: column(table, values.time),
      smoothing: {
        ...(values.trial !== undefined && {
          trial: column(table, values.trial),
        }),
        ...(values.window !== undefined && { window: Number(values.window) }),
        ...(values.degree !== undefined && { degree: Number(values.degree) }),
      },
    };
  }
  function rates(table: Data): Rates {
    if (!values.rates) return timeSeries(table);
    if (values.time) throw new Error("Specify one of --rates or --time");
    const keys = values.rates.split(",");
    if (keys.length !== names.length)
      throw new Error("Provide one rate per input");
    return {
      derivatives: Object.fromEntries(
        names.map((name, i) => [name, column(table, keys[i])]),
      ),
    };
  }
  function response(table: Data) {
    if (Boolean(values.target) === Boolean(values.derivative))
      throw new Error("Specify one of --target or --derivative");
    if (values.target) {
      if (names.includes(values.target))
        throw new Error("Choose a target outside --inputs");
      return column(table, values.target);
    }
    const { time, smoothing } = timeSeries(table);
    return differentiate(time, column(table, values.derivative!), {
      ...smoothing,
      order: Number(values.order ?? 1),
    });
  }
  const result =
    command === "fit"
      ? symbolicRegression(columns(data), response(data), {
          ...options,
          ...(validation && {
            validation: {
              inputs: columns(validation),
              target: response(validation),
            },
          }),
        })
      : discoverInvariant(columns(data), {
          ...options,
          ...rates(data),
          ...(validation && {
            validation: { inputs: columns(validation), ...rates(validation) },
          }),
        });
  if (values.json) return console.log(JSON.stringify(result));
  console.log(
    `  nodes  ${validation ? "validation" : "training"} ${command === "fit" ? "RMSE" : "slope error"}  equation`,
  );
  for (const model of result.frontier)
    console.log(
      model === result.best ? "*" : " ",
      String(model.complexity).padStart(5),
      model.error.toExponential(5).padStart(16),
      " ",
      model.equation,
    );
  console.log(`* selected from ${result.evaluations} evaluations`);
}

try {
  main();
} catch (error) {
  if (error instanceof Error && "code" in error && error.code === "ERR_PARSE_ARGS_UNKNOWN_OPTION") {
    error.message = error.message.split(". To specify a positional argument")[0] + "\nRun eureqa-ts --help for usage.";
  }
  console.error(
    `eureqa-ts: ${error instanceof Error ? error.message : String(error)}`,
  );
  process.exitCode = 1;
}
