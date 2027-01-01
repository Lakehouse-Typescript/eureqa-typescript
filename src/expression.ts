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
export const binaryOperators = ["+", "-", "*", "/"] as const;
export type UnaryOperator = (typeof unaryOperators)[number];
export type BinaryOperator = (typeof binaryOperators)[number];
export type Expression =
  | { readonly op: "var"; readonly name: string }
  | { readonly op: "const"; readonly value: number }
  | { readonly op: UnaryOperator; readonly arg: Expression }
  | {
      readonly op: BinaryOperator;
      readonly left: Expression;
      readonly right: Expression;
    };
export type Row = Readonly<Record<string, number>>;
export type Columns = Readonly<Record<string, ArrayLike<number>>>;

export function checkName(name: unknown): asserts name is string {
  if (typeof name !== "string" || !/^[\p{L}_][\p{L}\p{N}_]*$/u.test(name))
    throw new TypeError(`Expected an identifier, received ${String(name)}`);
}

export function variable<Name extends string>(name: Name) {
  checkName(name);
  return { op: "var", name } as const;
}
export function constant<Value extends number>(value: Value) {
  if (!Number.isFinite(value))
    throw new RangeError("A constant must be finite");
  return { op: "const", value } as const;
}
export function unary<Op extends UnaryOperator, const Arg extends Expression>(
  op: Op,
  arg: Arg,
) {
  if (!unaryOperators.includes(op))
    throw new RangeError(`Unknown unary operator ${op}`);
  return { op, arg } as const;
}
export function binary<
  Op extends BinaryOperator,
  const Left extends Expression,
  const Right extends Expression,
>(op: Op, left: Left, right: Right) {
  if (!binaryOperators.includes(op))
    throw new RangeError(`Unknown binary operator ${op}`);
  return { op, left, right } as const;
}

/** Validate and copy a tree from JSON.parse. */
export function readExpression(input: unknown): Expression {
  let nodes = 0;
  function visit(value: unknown, depth: number): Expression {
    if (++nodes > 4096 || depth > 128)
      throw new RangeError("Expression is too large");
    if (!value || typeof value !== "object")
      throw new TypeError("Expected an expression node");
    const node = value as Expression;
    if (node.op === "var") return variable(node.name);
    if (node.op === "const") return constant(node.value);
    if ("arg" in node) return unary(node.op, visit(node.arg, depth + 1));
    if ("left" in node)
      return binary(
        node.op,
        visit(node.left, depth + 1),
        visit(node.right, depth + 1),
      );
    throw new TypeError("Unknown expression node");
  }
  return visit(input, 1);
}

export function complexity(expr: Expression): number {
  if ("left" in expr) return 1 + complexity(expr.left) + complexity(expr.right);
  if ("arg" in expr) return 1 + complexity(expr.arg);
  return 1;
}

export function variables(expr: Expression): string[] {
  const names = new Set<string>();
  function visit(e: Expression) {
    if (e.op === "var") names.add(e.name);
    else if ("arg" in e) visit(e.arg);
    else if ("left" in e) {
      visit(e.left);
      visit(e.right);
    }
  }
  visit(expr);
  return [...names];
}

export function formatExpression(expr: Expression, precision = 8): string {
  if (!Number.isInteger(precision) || precision < 1 || precision > 17)
    throw new RangeError("precision must be an integer from 1 to 17");
  function show(e: Expression, parent = 0): string {
    if (e.op === "var") return e.name;
    if (e.op === "const") {
      const number = String(Number(e.value.toPrecision(precision)));
      return e.value < 0 && parent > 2 ? `(${number})` : number;
    }
    if ("arg" in e) {
      if (e.op === "square" || e.op === "cube") {
        const power = `${show(e.arg, 4)}^${e.op === "square" ? 2 : 3}`;
        return parent > 3 ? `(${power})` : power;
      }
      return `${e.op}(${show(e.arg)})`;
    }
    const priority = e.op === "+" || e.op === "-" ? 1 : 2;
    const subtractNegative =
      priority === 1 && e.right.op === "const" && e.right.value < 0;
    const op = subtractNegative ? (e.op === "+" ? "-" : "+") : e.op;
    const right =
      subtractNegative && e.right.op === "const"
        ? constant(-e.right.value)
        : e.right;
    const text = `${show(e.left, priority)} ${op} ${show(right, priority + 1)}`;
    return parent > priority ? `(${text})` : text;
  }
  return show(expr);
}

function applyUnary(op: UnaryOperator, x: number): number {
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

function slope(op: UnaryOperator, x: number, value: number) {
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
function combine(op: BinaryOperator, x: number, y: number) {
  switch (op) {
    case "+":
      return x + y;
    case "-":
      return x - y;
    case "*":
      return x * y;
    case "/":
      return x / y;
  }
}

/** Compile once when evaluating a model repeatedly, for example inside an integrator. */
export function compile(expression: Expression): (row: Row) => number {
  function build(e: Expression): (row: Row) => number {
    if (e.op === "const") return () => e.value;
    if (e.op === "var")
      return (row) => {
        if (!Object.hasOwn(row, e.name) || !Number.isFinite(row[e.name]))
          throw new RangeError(`Expected a finite value for ${e.name}`);
        return row[e.name];
      };
    if ("arg" in e) {
      const f = build(e.arg);
      return (row) => {
        const a = f(row);
        return Number.isFinite(a) ? applyUnary(e.op, a) : NaN;
      };
    }
    const left = build(e.left),
      right = build(e.right);
    return (row) => {
      const a = left(row),
        b = right(row);
      return Number.isFinite(a) && Number.isFinite(b)
        ? combine(e.op, a, b)
        : NaN;
    };
  }
  const fn = build(readExpression(expression));
  return (row) => {
    const value = fn(row);
    if (!Number.isFinite(value))
      throw new RangeError("Expression is outside its finite domain");
    return value;
  };
}

export function evaluate(expression: Expression, row: Row): number {
  return compile(expression)(row);
}

export function checkValues(
  values: ArrayLike<number>,
  name: string,
  size?: number,
) {
  if (
    !values ||
    !Number.isSafeInteger(values.length) ||
    values.length < 1 ||
    (size !== undefined && values.length !== size)
  )
    throw new RangeError(
      `Expected ${size ?? "one or more"} samples for ${name}`,
    );
  for (let i = 0; i < values.length; i++)
    if (!Number.isFinite(values[i]))
      throw new RangeError(`Expected a finite value for ${name} at index ${i}`);
}

export function checkColumns(columns: Columns, expected?: number): number {
  const names = Object.keys(columns);
  if (!names.length) throw new RangeError("Provide at least one input column");
  let size = expected;
  for (const name of names) {
    checkName(name);
    checkValues(columns[name], name, size);
    size = columns[name].length;
  }
  return size!;
}

type Batch = { values: Float64Array; derivative?: Float64Array };
type Leaf = Extract<Expression, { op: "var" | "const" }>;

/** Forward-mode differentiation. Each leaf has an independent tangent per sample. */
export function run(
  expr: Expression,
  data: Columns,
  size: number,
  tangent?: Columns,
): Batch {
  return runBatch(expr, size, (leaf) => {
    if (leaf.op === "var" && !Object.hasOwn(data, leaf.name))
      throw new RangeError(`Missing input column ${leaf.name}`);
    const values =
      leaf.op === "var"
        ? Float64Array.from(data[leaf.name])
        : new Float64Array(size).fill(leaf.value);
    if (!tangent) return { values };
    return {
      values,
      derivative:
        leaf.op === "var" && Object.hasOwn(tangent, leaf.name)
          ? Float64Array.from(tangent[leaf.name])
          : new Float64Array(size),
    };
  });
}

function runBatch(
  expr: Expression,
  size: number,
  leaf: (expr: Leaf) => Batch,
): Batch {
  if (expr.op === "var" || expr.op === "const") return leaf(expr);
  if ("arg" in expr) {
    const batch = runBatch(expr.arg, size, leaf);
    const { values, derivative } = batch;
    for (let i = 0; i < size; i++) {
      const x = values[i];
      values[i] = applyUnary(expr.op, x);
      if (derivative) derivative[i] *= slope(expr.op, x, values[i]);
      if (!Number.isFinite(x)) values[i] = NaN;
    }
    return batch;
  }
  const batch = runBatch(expr.left, size, leaf);
  const right = runBatch(expr.right, size, leaf);
  const { values, derivative } = batch;
  for (let i = 0; i < size; i++) {
    const x = values[i],
      y = right.values[i];
    values[i] =
      Number.isFinite(x) && Number.isFinite(y) ? combine(expr.op, x, y) : NaN;
    if (derivative) {
      const dx = derivative[i],
        dy = right.derivative![i];
      switch (expr.op) {
        case "+":
          derivative[i] = dx + dy;
          break;
        case "-":
          derivative[i] = dx - dy;
          break;
        case "*":
          derivative[i] = dx * y + x * dy;
          break;
        case "/":
          derivative[i] = (dx - values[i] * dy) / y;
          break;
      }
    }
  }
  return batch;
}

export function predict(expression: Expression, inputs: Columns): Float64Array {
  const size = checkColumns(inputs);
  const { values } = run(readExpression(expression), inputs, size);
  checkValues(values, "prediction");
  return values;
}

export function gradient(
  expression: Expression,
  row: Row,
): Record<string, number> {
  const tree = readExpression(expression);
  const names = variables(tree);
  const size = names.length;
  if (!size) {
    evaluate(tree, row);
    return {};
  }
  const values = names.map((name) => row[name]);
  const indices = new Map<string, number>();
  names.forEach((name, i) => {
    checkValues([values[i]], name);
    indices.set(name, i);
  });

  // Each lane evaluates the same point with a different unit tangent.
  const batch = runBatch(tree, size, (leaf) => {
    const derivative = new Float64Array(size);
    let value: number;
    if (leaf.op === "const") value = leaf.value;
    else {
      const index = indices.get(leaf.name)!;
      value = values[index];
      derivative[index] = 1;
    }
    return { values: new Float64Array(size).fill(value), derivative };
  });
  checkValues(batch.values, "prediction");
  return Object.fromEntries(
    names.map((name, i) => {
      const partial = batch.derivative![i];
      checkValues([partial], "derivative");
      return [name, partial];
    }),
  );
}
