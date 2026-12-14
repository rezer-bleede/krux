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
- M5: SIMD reductions via `(schedule (vectorize N) (fastmath))`. GPU/Cranelift deferred
  (MLIR/LLVM-only brief). See `docs/milestones/m5.md` (numbers superseded by M6/M7).
- M6: fair benchmarks (same LLVM 23 backend for C, `restrict` bindings, strict checksums).
  Declared `noalias` is emitted as LLVM argument attributes; a reduction-interchange pass
  makes matmul ~14× faster than the baselines, bit-exact. `(schedule (scan N) (fastmath))`
  lowers prefix sums to a vector exclusive scan (~3.5×, declared reassociation); a block
  argmax lowering gives ~3.6×, bit-exact. See `docs/milestones/m6.md`.
- M7: output-channel blocking pass for convolution-shaped reductions (~7.8× vs baselines,
  bit-exact). See `docs/milestones/m7.md`.

Requires Rust stable (rustup) and Homebrew LLVM/MLIR 17 to build melior. To get Rust-parity codegen,
point `KRUX_LLVM_PREFIX` at an LLVM 23 install; `bench/run.py` auto-detects
`~/.local/opt/llvm-23.1.5` and falls back to Homebrew LLVM 17. See `docs/decisions.md` and
`docs/milestones/m0.md` for the measured effect.
