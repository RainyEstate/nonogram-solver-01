# Nonogram solver

A fast, deterministic nonogram solver written in TypeScript (Node 22, no
dependencies). Built for make.fun's "Build the best nonogram solver,
2 December 2026" bounty.

## How it works

- **Exact line solving** with forward/backward dynamic programming: every
  consistent placement of a row/column clue is considered, and cells all
  placements agree on are forced.
- **Propagation** to a fixpoint with a dirty-line worklist, so only lines
  affected by a change are re-solved.
- **Probing**: each unknown cell is tried both ways; a value that contradicts
  is ruled out, and cells both trials agree on are set. This collapses the
  medium puzzles to a handful of unknowns.
- **Depth-first search** with incremental propagation (a child node starts
  with only its branch cell's row and column dirty) and marginal-guided
  branching: branch on the minimum-slack line's cell whose fill marginal is
  closest to 0.5, likelier value first.
- All budgets are counted in work (line solves / nodes), never in wall-clock
  time, so two runs produce byte-identical output.

On the practice set it solves the six smaller puzzles (up to 49x40) and
answers every instance in the stated format, scoring 600,000 in about 5 s.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one line per row,
`#` filled / `.` empty.
