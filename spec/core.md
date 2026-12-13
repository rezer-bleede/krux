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
| `(struct NAME)` | nominal struct declared by `layout` |

`noalias` is the default declared aliasing mode; `mayalias` must be written when pointers may
overlap. Violating a declared fact is an invalid program.

### Layouts

Struct size, alignment and every field offset are declared. Fields must be in strictly ascending,
non-overlapping order and satisfy their type's alignment. Arrays are contiguous; stride/alignment
overrides arrive with the SoA/AoS work in M1.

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

M0 has no verifier. Every unchecked operation creates an obligation in the canonical graph for
M3 to discharge. Until then, unchecked code is trusted and unsound if the fact is false.

## 4. Effects, ownership, refinements

Syntax for `(effects pure|readonly|io)` is accepted and stored, but not enforced in M0. Regions,
linear/affine ownership, and refinement predicates are reserved fields in the binary format; they
carry no semantics until M2/M3.

## 5. Semantics

* Evaluation order is left-to-right, source order.
* Integer overflow in checked operations traps; there is no wraparound unless `u*` is used.
* Shifts by a count greater than or equal to the operand width trap in checked form.
* Floats are strict IEEE-754; reassociation requires a declared fast-math fact (unused in M0).
* No undefined behavior from bounds or overflow in checked code. Unchecked code is a proof
  obligation, not a license for arbitrary UB.

## 6. Lowering

KIR → MLIR (`func`, `arith`, `scf`, `cf`, `llvm`) via melior → `mlir-opt` verify/canonicalize/
convert-to-llvm → `mlir-translate --mlir-to-llvmir` → clang. Facts are retained in KIR; the MLIR
lowering emits `noalias`/alignment/no-wrap attributes where MLIR models them.

## 7. Open questions

* Exact refinement-type syntax and the SMT backend (M3): interval-only first, then Z3?
* Schedule language shape (M4): annotate KIR loops vs a separate MLIR transform dialect script.
* SIMD/GPU placement and the Cranelift debug path (M5).
