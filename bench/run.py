#!/usr/bin/env python3
"""Build and time krux vs C vs Rust kernels. Standard library only."""
import os
import pathlib
import re
import statistics
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
BUILD = BENCH / "build"
LLVM = pathlib.Path("/opt/homebrew/opt/llvm/bin")
CLANG = "/usr/bin/clang"
KRUXC = ROOT / "target/debug/kruxc"
_PREFIX = os.environ.get("KRUX_LLVM_PREFIX") or next(
    (p for p in (str(pathlib.Path.home() / ".local/opt/llvm-23.1.5"), "/opt/homebrew/opt/llvm@23")
     if (pathlib.Path(p) / "bin/mlir-opt").exists()),
    "/opt/homebrew/opt/llvm",
)
KRUX_ENV = {**os.environ, "KRUX_LLVM_PREFIX": _PREFIX}
KERNELS = ["dot", "matmul", "prefix", "stencil", "histogram"]
REPS = {"dot": 8, "matmul": 3, "prefix": 8, "stencil": 8, "histogram": 4}
RUNS = 5


def sh(args, **kw):
    p = subprocess.run([str(a) for a in args], check=True, capture_output=True, text=True, **kw)
    return p.stdout


def build():
    BUILD.mkdir(exist_ok=True)
    krux_objs = []
    for k in KERNELS:
        obj = BUILD / f"{k}_krux.o"
        sh([KRUXC, "build", "--object", BENCH / f"kernels/{k}.kx", "-o", obj], env=KRUX_ENV)
        krux_objs.append(obj)
    sh([CLANG, "-O3", "-march=native", "-c", BENCH / "baseline_c/kernels.c", "-o", BUILD / "c_kernels.o"])
    sh(["rustc", "-O", "-C", "target-cpu=native", "--crate-type", "staticlib",
        BENCH / "baseline_rust/kernels.rs", "-o", BUILD / "librust_kernels.a"])
    sets = {
        "krux": krux_objs,
        "c": [BUILD / "c_kernels.o"],
        "rust": [BUILD / "librust_kernels.a"],
    }
    for impl, objs in sets.items():
        sh([CLANG, "-O3", "-march=native", BENCH / "driver.c", *objs,
            "-o", BUILD / f"kernels_{impl}"])


def measure(k, impl):
    vals, checks = [], []
    for _ in range(RUNS):
        out = sh([BUILD / f"kernels_{impl}", k, str(REPS[k])]).strip().split()
        vals.append(float(out[0]))
        checks.append(out[1])
    assert len(set(checks)) == 1, f"checksum mismatch for {k}/{impl}: {checks}"
    return statistics.median(vals), min(vals), checks[0]


def main():
    build()
    print(f"krux backend: {_PREFIX}")
    print(f"{'kernel':12} {'krux ns':>12} {'C ns':>12} {'Rust ns':>12} {'k/C':>7} {'k/R':>7}  checksum")
    rows = []
    for k in KERNELS:
        kr, km, ck = measure(k, "krux")
        cr, cm, cc = measure(k, "c")
        rr, rm, rc = measure(k, "rust")
        assert abs(float(ck) - float(cc)) < max(1, abs(float(ck)) * 1e-3), f"krux/C checksum mismatch {k}: {ck} vs {cc}"
        assert abs(float(ck) - float(rc)) < max(1, abs(float(ck)) * 1e-3), f"krux/Rust checksum mismatch {k}: {ck} vs {rc}"
        print(f"{k:12} {kr:12.1f} {cr:12.1f} {rr:12.1f} {kr/cr:7.3f} {kr/rr:7.3f}  {ck}")
        rows.append((k, kr, km, cr, cm, rr, rm))
    print("\nmedian of 5 runs; ns per kernel invocation (min omitted for brevity)")
    return 0 if all(r[1] <= min(r[3], r[5]) * 1.10 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
