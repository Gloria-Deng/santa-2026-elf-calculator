<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# Santa 2026 Elf Calculator — Straight-Line Register Program Synthesis & DAG Compression

An independent combinatorial synthesis and compiler backend project for **Kaggle Santa 2026** (finite-register straight-line arithmetic program optimization). Under strict constraints of **48 positive-integer registers** and single-instruction four-operation arithmetic (`+`, `-`, `*`, exact division `/`), the task requires generating the shortest valid straight-line calculation programs across 1,000 large-value multi-target instances.

## Key Results & Verification

- **Latest Submission (2026-12-23)**: **123,897 steps** (Kaggle ref `60309874`, `COMPLETE`), with all `1,000 / 1,000` instances independently replayed and verified on HPC (`missing=0, invalid=0`). This reduction comes from per-instance optimal valid merging over the Dec 22–23 public program pool.
- **48-Register Feasibility**: All 1,000 instances are reconstructed via hypergraph DAGs and strictly scheduled within 48 positive-integer registers with zero spills.
- **Deterministic VM Auditing**: Verifies every instruction for positivity validity, exact divisibility, value upper bounds, and target historical residency (a target value counts once produced, without false negatives from subsequent register reuse).

## Core Pipeline

1. **Multi-Program Hypergraph Decomposition & Set-Cover Union (`src/dag_union.py`)**: Reconstructs shared value-definition DAGs across candidate programs, reuses common subexpressions via greedy set cover and local substitution, and emits 48-register linear programs using liveness reference counting and LRU-aware spill-free scheduling.
2. **Peephole Rewriting (`src/peephole_rewrite.py`)**: Performs equivalence substitutions and redundancy elimination on valid programs to relieve register pressure.
3. **Exact Replay & Incremental Merging (`src/santa_io.py`, `src/incremental_merge.py`, `src/verify_merge.py`)**: Strictly reproduces official four-operation instruction semantics and merges strictly shorter valid solutions into the incumbent pool in milliseconds.
4. **Native Basin Hopping (`src/native/`)**: C++20 handles value-graph rewriting, 48-register scheduling, and legality checking; CUDA searches `hub * q ± residue` arithmetic constructions in parallel with support for unbounded long-running search.

## Repository Structure

```text
santa-2026-elf-calculator/
├── src/
│   ├── santa_io.py           # Pure Python problem loader and strict 48-register VM verifier
│   ├── dag_union.py          # Hypergraph CSE set-cover merging and LRU register allocation
│   ├── peephole_rewrite.py   # Equivalent value-graph peephole elimination and instruction rewriter
│   ├── incremental_merge.py  # Fast short-circuit incremental merger for strictly shorter solutions
│   ├── verify_merge.py       # Full candidate validation and shortest-valid merge script
│   ├── score_submission.py   # Submission CSV total step counter and per-cell byte-limit checker
│   └── native/               # C++20/CUDA basin-hopping engine and construction notes
├── tests/
│   └── test_santa_vm.py      # Unit tests for VM semantics and register reuse
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
# 1. Run VM semantics unit tests
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Count total submission steps and verify per-cell size limits
python src/score_submission.py outputs/submission.csv

# 3. Run multi-candidate DAG union and strict replay merge
SANTA_DIR=data/ python src/dag_union.py outputs/union.csv cand1.csv cand2.csv
SANTA_DIR=data/ python src/incremental_merge.py incumbent.csv outputs/union.csv outputs/merged.csv
```
