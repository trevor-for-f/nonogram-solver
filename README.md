# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/trevor-for-f/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/trevor-for-f/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A fast, deterministic, exact nonogram (paint-by-numbers) solver in a single
TypeScript file, built for make.fun's
[“Build the best nonogram solver, 2 December 2026”](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC).

## How it works

`main.ts` (Node 22, no dependencies) reads every puzzle under
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row):

- **Exact line solving** — for each row and column, a forward/backward DP
  over all placements consistent with the known cells finds every forced
  cell; propagation runs to a fixed point.
- **Full probing** — before searching, every unknown cell is tried both ways
  with propagation; a contradiction forces the other value.
- **Placement lookahead** — on the line with the fewest consistent
  placements, every placement is tried with propagation and the cells all
  surviving placements agree on are forced.
- **Cell probing + backtracking** — otherwise the most balanced unknown cell
  of the most constrained line is probed both ways, then branched on,
  most-likely value first.

No randomness, no wall clock, no network: two runs on the same set produce
byte-identical output. The search budget is counted in deterministic branch
nodes, never in seconds.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see [LICENSE](LICENSE).
