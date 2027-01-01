import {
  binary,
  constant,
  unary,
  variable,
  type Expression,
} from "eureqa-typescript";

const tree = binary("*", constant(2), unary("square", variable("x")));
const coefficient: 2 = tree.left.value;
const operation: "square" = tree.right.op;
const column: "x" = tree.right.arg.name;
const inline = unary("sin", { op: "var", name: "time" });
const time: "time" = inline.arg.name;
// @ts-expect-error The coefficient is a constant.
void tree.left.name;
// @ts-expect-error The result is a readonly tree.
tree.right = unary("square", variable("x"));
let expression: Expression = tree;
expression = inline;
void [coefficient, operation, column, time, expression];
