# Krux Core v0

Krux is a whole-program, statically typed language for kernels. Agents author programs in a
structured S-expression surface; the canonical program is a versioned binary encoding of the
typed program graph (`.kxir`). Text is an assembler/disassembler rendering, never the source of
truth.

## 1. Program structure

```
module := (module decl*)
decl   := layout | extern | fn
layout := (struct NAME (field TYPE OFFSET) ... (size N) (align A))
extern := (extern NAME (TYPE ...) TYPE)
fn     := (fn NAME ((NAME TYPE) ...) TYPE (stmt*))
```

Names are ASCII identifiers. All numeric conversions are explicit.

## 2. Types

| Type | Meaning |
|---|---|
| `i8 i16 i32 i64 u8 u16 u32 u64` | two's-complement / unsigned integers |
| `f32 f64` | IEEE-754, strict semantics by default |
| `bool` | `i1` |
| `unit` | no value |
| `(ptr T MODE)` | opaque pointer to `T`; `MODE` is `noalias` or `mayalias` |
| `(array T N)` | fixed-size array of `T`, element stride = `sizeof(T)` |
| `(array T N (stride S) (align A))` | explicit byte stride and alignment (M1), for SoA layouts |
| `(struct NAME)` | nominal struct declared by `layout` |

`noalias` is the default declared aliasing mode; `mayalias` must be written when pointers may
overlap. Violating a declared fact is an invalid program.

### Layouts

Struct size, alignment and every field offset are declared. Fields must be in strictly ascending,
non-overlapping order and satisfy their type's alignment. Arrays are contiguous unless an explicit
`stride` is declared (M1): `stride >= sizeof(T)`, `align` a power of two, and `stride % align == 0`.
Loads/stores through a pointer to a strided array address bytes at `index * stride`, with the
declared alignment on the memory op.

## 3. Statements and expressions

Statements: `var`, `set`, `if`, `for`, `while`, `store`, `ret`, `call`, `expr`.
Expressions: literals, variables, arithmetic (`add sub mul div rem`, `fadd fsub fmul fdiv`),
comparisons (`lt le gt ge eq ne`, `flt fle fgt fge feq fne`), bitwise (`and or xor shl shr`),
`cast`, `load`, `cload`, `call`.

`for` carries an explicit trip-count fact when known; hotness and branch probability are
parseable facts stored in the IR.

### Memory operations

* `(load T p i)` — trusted unchecked access. Emits no bounds check and records a proof obligation
  that `0 <= i` and `i` is within the object.
* `(cload T p i len)` — checked access. Emits `cf.assert` and traps otherwise.
* `(store p i v)` / `(cstore p i len v)` mirror the above.
* Integer `uadd/usub/umul/udiv/urem` are unchecked; `add/sub/mul/div/rem` are checked and trap on
  overflow or division by zero. Unchecked forms record obligations and permit `nuw`/`nsw`.

Every unchecked operation creates an obligation in the canonical graph. From M3, `kruxc verify`
discharges bounds obligations by interval analysis and reports what remains open. Unchecked
arithmetic overflow is declared-trust: the agent asserts the proof out of band and the verifier
counts it as `trusted`.

## 4. Effects, ownership, refinements (M2/M3)

Functions declare `(effects pure|readonly|io)` (`write` is accepted as `io`). `pure` forbids stores
and calls to non-pure functions; `readonly` forbids stores and calls to `io` functions. Loads are
allowed in both. `(owned p)` marks a pointer parameter as linear: it must not be aliased into a
local, stored through, or consumed by more than one call. `(bounds p N)` or `(bounds p n)` declares
the object length for pointer parameter `p`, as a constant or a symbolic parameter. Regions and
general refinement predicates remain reserved.

## 5. Semantics

* Evaluation order is left-to-right, source order.
* Integer overflow in checked operations traps; there is no wraparound unless `u*` is used.
* Shifts by a count greater than or equal to the operand width trap in checked form.
* Floats are strict IEEE-754; reassociation requires a declared `(schedule (fastmath))` fact.
* No undefined behavior from bounds or overflow in checked code. Unchecked code is a proof
  obligation, not a license for arbitrary UB.

## 6. Lowering

KIR → MLIR (`func`, `arith`, `scf`, `cf`, `llvm`) via melior → `mlir-opt` verify/canonicalize/
convert-to-llvm → `mlir-translate --mlir-to-llvmir` → clang. Facts are retained in KIR; the MLIR
lowering emits alignment/no-wrap attributes where MLIR models them. M4 schedule facts
`(schedule (unroll N) (fastmath))` drive the final clang invocation (`-mllvm` unroll flags,
`-ffast-math`) instead of a custom code generator. Declared `(ptr T noalias)` parameters are
emitted as LLVM `noalias` argument attributes. Semantics-preserving loop transformations in
`opt.rs` (reduction interchange, convolution output-channel blocking) run on KIR before
lowering; both are gated on declared `noalias` bases and affine index facts, and both keep
every output's reduction order, so results stay bit-identical.

## 7. Status and open questions

* Implemented: M0 pipeline, M1 explicit array stride/align, M2 effects/ownership checks, M3
  interval verifier, M4 schedule facts.
* M5 SIMD is implemented: a declared `(vectorize N)` schedule lowers dot-product reductions to
  vector loads/multiplies and a loop-carried vector accumulator. With `(fastmath)`, lanes are
  independent and the sum is reassociated (checksums may differ from strict IEEE baselines);
  without it, an ordered reduction preserves exact IEEE summation order. GPU placement and a
  Cranelift debug path remain unimplemented: the brief forbids a second code generator and defines
  no GPU target.
* M6/M7: `(schedule (scan N) (fastmath))` lowers an exclusive prefix sum to a vector
  Hillis-Steele scan (shifted lanes built from `llvm.extractelement`/`insertelement`, since
  `vector.shuffle`'s mask is an op property melior cannot set under MLIR 17) plus a scalar
  tail. The lowering also recognizes a first-index argmax loop and lowers it to a 4-wide
  block argmax with strict-`>` selects, preserving tie-breaking exactly. KXIR v4 added the
  `scan` schedule field.
* Future verifier work: richer refinement predicates and an SMT backend; per-loop transform-dialect
  schedules instead of the current function-wide backend flags.
