"""Puzzle CSV reader and exact integer arithmetic VM verifier for Santa 2026 Elf Calculator."""

import ast
import csv
from pathlib import Path

csv.field_size_limit(10**9)


def read_puzzles(csv_path: str | Path) -> list[tuple[str, list[int], list[int], int, int]]:
    """Read (pid, starting_values, targets, value_limit, registers) tuples from puzzles.csv."""
    rows = []
    with open(csv_path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            starts = [int(v) for v in ast.literal_eval(row["starting_values"])]
            targets = [int(v) for v in ast.literal_eval(row["targets"])]
            limit = int(row["value_limit"])
            registers = int(row.get("registers", 48))
            rows.append((row["id"], starts, targets, limit, registers))
    return rows


def replay(
    starts: list[int],
    targets: list[int],
    limit: int,
    program: list,
    registers: int = 48,
) -> tuple[bool, str]:
    """Execute a straight-line 4-op register machine program and verify all targets."""
    reg: list[int | None] = list(starts) + [None] * max(0, registers - len(starts))
    if len(reg) != registers:
        return False, f"register count mismatch: {len(reg)} vs {registers}"

    # A target is satisfied when it is produced at any point in the program.
    # It may be overwritten later, so checking only the final register state
    # rejects valid programs that reuse registers after reaching a target.
    produced = {v for v in reg if v is not None}

    for step, ins in enumerate(program):
        if not isinstance(ins, (list, tuple)) or len(ins) != 4:
            return False, f"step {step}: malformed instruction"
        op, i, j, d = ins
        if not (0 <= i < registers and 0 <= j < registers and 0 <= d < registers):
            return False, f"step {step}: register out of range"
        a, b = reg[i], reg[j]
        if a is None or b is None:
            return False, f"step {step}: uninitialized source register"
        if op == "+":
            val = a + b
        elif op == "-":
            if a <= b:
                return False, f"step {step}: non-positive subtraction {a}-{b}"
            val = a - b
        elif op == "*":
            val = a * b
        elif op == "/":
            if b == 0 or a % b != 0:
                return False, f"step {step}: non-exact division {a}/{b}"
            val = a // b
        else:
            return False, f"step {step}: unknown opcode {op!r}"
        if not (0 < val <= limit):
            return False, f"step {step}: value {val} outside (0, {limit}]"
        reg[d] = val
        produced.add(val)

    missing = [t for t in targets if t not in produced]
    if missing:
        return False, f"missing {len(missing)} targets (first={missing[0]})"
    return True, f"ok ({len(program)} steps)"
