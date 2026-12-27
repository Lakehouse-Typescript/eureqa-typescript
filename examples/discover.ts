import {
  compile,
  discoverInvariant,
  symbolicRegression,
  type Columns,
  type SearchResult,
} from "eureqa-typescript";

const time = Float64Array.from({ length: 401 }, (_, i) => i / 100);
const x = time.map((t) => Math.cos(3 * t));
const v = time.map((t) => -3 * Math.sin(3 * t));
const a = time.map((t) => -9 * Math.cos(3 * t));
const state: Columns = { x, v };
const motion: SearchResult = symbolicRegression(state, a);
const energy = discoverInvariant(state, { derivatives: { x: v, v: a } });
const acceleration = compile(motion.best.expression);

console.log(motion.best.equation, acceleration({ x: 0.5, v: 0 }));
console.log(energy.best.equation);
