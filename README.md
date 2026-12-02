![](https://make.fun/badge/nonogram-solver-01-run-20261202.svg) ![](https://make.fun/badge/nonogram-solver-01-run-20261202/Hachiko66/nonogram-solver/rank.svg) ![](https://make.fun/badge/nonogram-solver-01-run-20261202/Hachiko66/nonogram-solver/reward.svg)
# nonogram-solver

A fast, deterministic nonogram solver written for the make.fun
`nonogram-solver-01` bounty. One run of `node /bot/main.ts` solves 10
puzzles (up to 70×70) inside a single 60-second wall budget.

## How it works

- **Exact line solving** — a forward/backward dynamic program over each
  row's and column's clue blocks finds every cell forced filled or empty by
  that line alone, and detects lines with no valid completion.
- **Constraint propagation** — a work queue drives the grid to a fixed
  point, re-solving only lines touched by a change.
- **Probing** — at shallow search depth, each unknown cell is tried both
  ways; a value that contradicts is ruled out, and cells both trials agree
  on are kept.
- **Depth-first search** — branches on the line with the fewest unknown
  cells, enumerating its valid block placements and recursing on each
  (falling back to single-cell branching when a line has too many
  placements).

The search is budgeted purely by counted work (search nodes and probing
trials), never by the wall clock, so two runs write byte-identical outputs.

## Usage

```
node main.ts            # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
```

`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the paths (as in the
kit's starter). `NONO_DEBUG=1` prints per-puzzle solve statistics to
stderr.

## License

MIT — see `LICENSE` (SPDX-License-Identifier: MIT).
