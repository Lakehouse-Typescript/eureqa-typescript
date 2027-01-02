export const unaryOperators = [
  "sin",
  "cos",
  "square",
  "cube",
  "exp",
  "log",
  "sqrt",
  "abs",
  "tanh",
] as const;

export type UnaryOperator = (typeof unaryOperators)[number];

export function applyUnary(op: UnaryOperator, x: number): number {
  switch (op) {
    case "square":
      return x * x;
    case "cube":
      return x * x * x;
    case "sin":
      return Math.sin(x);
    case "cos":
      return Math.cos(x);
    case "exp":
      return Math.exp(x);
    case "log":
      return Math.log(x);
    case "sqrt":
      return Math.sqrt(x);
    case "abs":
      return Math.abs(x);
    case "tanh":
      return Math.tanh(x);
  }
}

export function slope(op: UnaryOperator, x: number, value: number) {
  switch (op) {
    case "square":
      return 2 * x;
    case "cube":
      return 3 * x * x;
    case "sin":
      return Math.cos(x);
    case "cos":
      return -Math.sin(x);
    case "exp":
      return value;
    case "log":
      return 1 / x;
    case "sqrt":
      return 0.5 / value;
    case "abs":
      return x === 0 ? NaN : Math.sign(x);
    case "tanh":
      return 1 - value * value;
  }
}
