# Design decisions

Dated 2026-12-13. Superseding entries append below.

## D1 — Canonical representation
Binary `.kxir` is canonical. `.kx` S-expressions are an assembler/disassembler rendering used by
agents. Reason: principle 2, while keeping a practical authoring surface. Versioned, little-endian,
length-prefixed, no maps; deterministic byte-for-byte output.

## D2 — Backend
MLIR via melior 0.16.0, then `mlir-opt`, `mlir-translate`, clang. Alternatives: textual LLVM IR
(rejected: weaker future schedule support); inkwell (rejected by user). Homebrew has no LLVM 22
bottle for this host and built it from source, so we pinned to the installed LLVM/MLIR 17 instead.
`vendor/mlir-sys` is a two-line fork of mlir-sys 0.2.2 that accepts LLVM 17 and omits C API headers
not present in 17. Revisit at M4 if newer transform-dialect tooling demands an upgrade.

## D3 — IR shape
Structured typed KIR, not SSA. MLIR/LLVM do mem2reg. Keeps the spec small and gives the schedule
layer intact loop nests.

## D4 — Safety fallback
Checked by default with `cf.assert` traps. `unchecked` operations record proof obligations in KIR
and emit no-wrap flags. Benchmarks include checked and unchecked variants; their ratio is reported.

## D5 — Aliasing
`noalias` is the declared default for pointer parameters; `mayalias` opts out. Trusted in M0,
verified later.

## D6 — Layout
Struct field offsets, size and alignment are explicit and validated. Arrays are contiguous in M0.

## D7 — Toolchain
Rust stable 1.100 via rustup. Building melior 0.16 needs LLVM/MLIR 17 (Homebrew), pinned by
`.cargo/config.toml`. Running `kruxc` accepts a `KRUX_LLVM_PREFIX` override: benchmarks use a
prebuilt LLVM 23.1.5 at `~/.local/opt/llvm-23.1.5` because MLIR 23 still accepts the IR melior 0.16
emits, and its backend matches rustc's. C baselines and the shared driver are compiled by Apple
clang (Homebrew clang lacks SDK detection on this host); that older backend is a fairness caveat,
documented in `docs/milestones/m0.md`. No compiler API rewrite needed for the upgrade.

## D8 — Benchmarks
Five kernels (dot, matmul, prefix sum, stencil, histogram), C and Rust baselines, shared C driver,
`clock_gettime` internal timing, warmup, multiple runs, median/min/spread reported. Flags:
`clang -O3 -march=native`, `rustc -O -C target-cpu=native`. Krux must eventually beat both; M0
reports gaps and investigates any kernel that does not.

## D9 — Non-goals for M0
Effects enforcement, regions/linear types, verifier, schedule language, SIMD/GPU, threads,
generics, incremental compilation, query API. Implemented later where marked below.

## D10 — M1 array layout
`(array T N (stride S) (align A))` is a typed KIR variant, so stride survives the binary codec and
canonical text. Unstrided arrays keep the old syntax and the old GEP. Strided access lowers to a byte
GEP (`i8`, `index * stride`) with the declared alignment; no new runtime or pointer arithmetic type.

## D11 — M2 effects and ownership
Effects are an enum (`pure`, `readonly`, `io`; `write` aliases `io`) checked in KIR, not a string.
`pure` allows loads but no stores/io calls. `(owned p)` is a linear rule on pointer parameters: no
aliasing into locals, no store through it, at most one call consumption. No region system yet.

## D12 — M3 verifier
Interval analysis over KIR discharges bounds obligations; unchecked arithmetic is counted as
declared trust rather than silently dropped. `kruxc verify` is a separate command/text+JSON report,
not part of `build`, so trusted kernels can still be compiled while proofs are being written.

## D13 — M4 schedule
Function-level `(schedule (unroll N) (fastmath))` facts drive the final clang flags. No custom
codegen and no transform-dialect dependency; this is deliberately crude (one factor for the whole
function) and is the first thing to replace with per-loop MLIR transform schedules.

## D14 — M5 SIMD, GPU/Cranelift deferred
A `(vectorize N)` schedule lowers reduction loops to `llvm.load` of vector types plus `arith.mulf`
and a loop-carried vector accumulator, reduced with `vector.reduction <add>`. Without fastmath the
ordered intrinsic keeps strict IEEE order; with `(fastmath)` lanes are independent and reassociated,
which is the only mode that beats the backend's scalar codegen. GPU placement and Cranelift remain
out of scope: the brief mandates MLIR/LLVM only and defines no GPU target.

## D15 — Fair benchmark rules (M6)
All three implementations are timed on the same LLVM 23 backend (C objects compiled with
LLVM 23 clang, linked by the system driver), single-threaded, from identical naive loop
sources. C `restrict` mirrors Krux's declared `noalias`; checksums must match exactly except
where a kernel declares `(fastmath)`. This retracts the M5 dot claim (~4×): it compared
declared-fastmath Krux against strict baselines built with an older clang. Under matched
licenses the same source ties.

## D16 — Declared noalias emission (M6)
`(ptr T noalias)` parameters are emitted as LLVM `noalias` argument attributes (`arg_attrs`),
so backend alias analysis can use the declared fact. `mayalias` parameters get none. This is
what lets the backend vectorize the stencil and the interchanged matmul inner loop.

## D17 — Reduction interchange (M6)
`opt.rs` recognizes `for j { s=0; for k { s += A[k,i]*B[k,j] }; C[i,j]=s }` and rewrites it to
zero-init + `for i { for k { av=A[k,i]; for j { C[i,j] += av*B[k,j] } } }`. Gates: all bases
declared `noalias` and pairwise distinct, A-index independent of `j`, C-index affine in `j`
with coefficient 1, duplicated bound/index expressions pure. Each output still adds its `k`
terms in ascending order, so results are bit-identical. LLVM does not perform this
transformation on the naive nest.

## D18 — Vector scan (M6)
`(schedule (scan N) (fastmath))` lowers an exclusive prefix sum to a Hillis-Steele vector scan
plus scalar tail; reassociation is the declared fact, and the C baseline receives the
equivalent `#pragma clang fp reassociate(on)`. Lane shifts are built from
`llvm.extractelement`/`insertelement`: `vector.shuffle`'s mask is an op property in MLIR 23
(and in 17), which melior 0.16's builder cannot set. KXIR v4 added the `scan` schedule field.

## D19 — Block argmax (M6)
The lowering recognizes a first-index argmax loop (`if (a[i] > bv) { bv = a[i]; bi = i; }`)
and lowers it to 4-wide blocks: block-local first maximum with strict `>`, merged into the
running best with strict `>`, `arith.select` instead of branches. Blocks ascend and ties keep
the earlier index, so the result matches the scalar loop exactly, including NaN behavior.
Also fixed: float comparisons previously all lowered to `olt` regardless of predicate.

## D20 — Convolution channel blocking (M7)
`opt.rs` recognizes a convolution-shaped reduction nest and blocks the output-channel loop by
8 with eight accumulators sharing one input load. Gates mirror D17 plus: channel start/end/step
are literals with trip count divisible by 8, the weight and output indices are affine in the
channel with coefficient 1, and the input index is channel-invariant. Per-output summation
order is unchanged, so results are bit-identical.
