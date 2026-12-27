import { checkName } from "./expression.js";

/** Numeric CSV, TSV or whitespace-separated observations. Headers are identifiers. */
export function parseTable(text: string): Record<string, Float64Array> {
  const lines = text.split(/\r\n?|\n/);
  const first = lines.findIndex((line) => line.trim().length > 0);
  while (lines.length && !lines[lines.length - 1].trim()) lines.pop();
  if (first < 0 || lines.length - first < 2)
    throw new RangeError("Expected a header and at least one data row");
  const delimiter = lines[first].includes(",")
    ? ","
    : lines[first].includes("\t")
      ? "\t"
      : /\s+/;
  function fields(line: string) {
    // Padding is part of the separator for space-aligned tables. Tabs in TSV
    // mark column boundaries even when the first or last cell is empty.
    const row = (typeof delimiter === "string" ? line : line.trim()).split(
      delimiter,
    );
    for (let j = 0; j < row.length; j++) {
      const value = row[j].trim();
      row[j] =
        value.startsWith('"') && value.endsWith('"')
          ? value.slice(1, -1)
          : value;
    }
    return row;
  }
  const names = fields(lines[first]);
  for (const name of names) checkName(name);
  if (new Set(names).size !== names.length)
    throw new RangeError("Column names must be unique");
  const data = names.map(() => new Float64Array(lines.length - first - 1));
  for (let i = first + 1; i < lines.length; i++) {
    const row = fields(lines[i]);
    if (row.length !== names.length)
      throw new RangeError(`Expected ${names.length} columns at line ${i + 1}`);
    for (let j = 0; j < row.length; j++) {
      const value = Number(row[j]);
      if (
        !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(row[j]) ||
        !Number.isFinite(value)
      )
        throw new RangeError(
          `Expected a finite number for ${names[j]} at line ${i + 1}`,
        );
      data[j][i - first - 1] = value;
    }
  }
  return Object.fromEntries(names.map((name, i) => [name, data[i]]));
}
