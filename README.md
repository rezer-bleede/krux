# krux

A performance-first programming language authored by AI agents. The canonical program is a
versioned binary graph (`.kxir`); `.kx` S-expressions are the agent-facing assembler syntax.

## Layout

- `spec/core.md` — core IR, types, layout, effects/ownership/refinement placeholders
- `compiler/` — parser, type checker, binary codec, MLIR lowering, CLI
- `runtime/` — reserved for the future runtime
- `tests/` — reserved for external golden tests (unit tests live in `compiler/src/main.rs`)
- `bench/` — five kernels with C and Rust baselines and a shared timing driver
- `docs/decisions.md`, `docs/milestones/` — design decisions and milestone reports (M0–M5)
- `tests/*.kx` — golden fixtures for strided arrays, effects/ownership violations, and schedules

## Build and test

```sh
cargo build
cargo test
./target/debug/kruxc check  bench/kernels/dot.kx
./target/debug/kruxc emit-mlir bench/kernels/dot.kx -o /tmp/dot.mlir
./target/debug/kruxc assemble bench/kernels/dot.kx -o /tmp/dot.kxir
./target/debug/kruxc disassemble /tmp/dot.kxir -o /tmp/dot.roundtrip.kx
./target/debug/kruxc verify bench/kernels/dot.kx
python3 bench/run.py
```

## Phase status

- M0: KIR, codec, MLIR lowering, C/Rust benchmarks.
- M1: explicit array stride/alignment (SoA) with byte-GEP lowering.
- M2: effect enforcement, linear owned pointers, bounds/ownership facts.
- M3: `kruxc verify` interval proofs for unchecked bounds.
- M4: `(schedule (unroll N) (fastmath))` facts driving final codegen flags.
- M5: SIMD reductions via `(schedule (vectorize N) (fastmath))`; dot is ~4× faster than both
  baselines with declared reassociation. GPU/Cranelift deferred (MLIR/LLVM-only brief).
  See `docs/milestones/m5.md`.

Requires Rust stable (rustup) and Homebrew LLVM/MLIR 17 to build melior. To get Rust-parity codegen,
point `KRUX_LLVM_PREFIX` at an LLVM 23 install; `bench/run.py` auto-detects
`~/.local/opt/llvm-23.1.5` and falls back to Homebrew LLVM 17. See `docs/decisions.md` and
`docs/milestones/m0.md` for the measured effect.
