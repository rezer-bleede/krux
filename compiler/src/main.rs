mod codec;
mod ir;
mod lower;
mod opt;
mod sexpr;
mod verify;

use std::{
    env,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn main() {
    if let Err(e) = run() {
        eprintln!("kruxc: {e}");
        std::process::exit(1);
    }
}

fn llvm_bin(name: &str) -> PathBuf {
    let prefix = env::var("KRUX_LLVM_PREFIX").unwrap_or_else(|_| "/opt/homebrew/opt/llvm".into());
    Path::new(&prefix).join("bin").join(name)
}

fn run_tool(name: &str, args: &[&str], input: Option<&str>) -> Result<String, String> {
    let mut cmd = Command::new(llvm_bin(name));
    cmd.args(args);
    if let Some(input) = input {
        use std::io::Write;
        let mut child = cmd
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot run {name}: {e}"))?;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .map_err(|e| e.to_string())?;
        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(format!(
                "{name} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    let out = cmd.output().map_err(|e| format!("cannot run {name}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{name} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn load_program(path: &str, json: bool) -> Result<ir::Program, String> {
    let src = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let sexps = sexpr::parse(&src)?;
    let mut program = ir::parse_program(&sexps)?;
    match ir::check(&mut program) {
        Ok(()) => Ok(program),
        Err(errors) => {
            if json {
                let items = errors
                    .iter()
                    .map(|e| format!("{{\"message\":{}}}", json_string(e)))
                    .collect::<Vec<_>>()
                    .join(",");
                Err(format!("{{\"errors\":[{items}]}}"))
            } else {
                Err(format!("type errors:\n  {}", errors.join("\n  ")))
            }
        }
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_out(path: Option<&str>, data: &[u8]) -> Result<(), String> {
    match path {
        Some(p) => fs::write(p, data).map_err(|e| format!("{p}: {e}")),
        None => {
            use std::io::Write;
            std::io::stdout().write_all(data).map_err(|e| e.to_string())
        }
    }
}

fn mlir_and_llvm(program: &ir::Program) -> Result<(String, String), String> {
    let mlir = lower::lower_to_mlir(program)?;
    let optimized = run_tool(
        "mlir-opt",
        &[
            "--verify-each",
            "--canonicalize",
            "--cse",
            "--convert-scf-to-cf",
            "--convert-func-to-llvm",
            "--convert-cf-to-llvm",
            "--convert-arith-to-llvm",
            "--convert-vector-to-llvm",
            "--reconcile-unrealized-casts",
        ],
        Some(&mlir),
    )?;
    let llvm = run_tool("mlir-translate", &["--mlir-to-llvmir"], Some(&optimized))?;
    Ok((mlir, llvm))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    let positional: Vec<&str> = args
        .iter()
        .skip(2)
        .filter(|a| !a.starts_with('-'))
        .map(String::as_str)
        .collect();
    let flag = |name: &str| -> Option<&str> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
    };
    let json = args.iter().any(|a| a == "--json");
    let input = positional.first().copied().ok_or("missing input file")?;

    match cmd {
        "assemble" => {
            let program = load_program(input, json)?;
            write_out(flag("-o"), &codec::encode(&program))?;
        }
        "disassemble" => {
            let bytes = fs::read(input).map_err(|e| format!("{input}: {e}"))?;
            let program = codec::decode(&bytes)?;
            let sexps = ir::to_sexps(&program);
            write_out(flag("-o"), sexpr::print_program(&sexps).as_bytes())?;
        }
        "check" => {
            let program = load_program(input, json)?;
            if json {
                println!("{{\"ok\":true,\"functions\":{}}}", program.functions.len());
            } else {
                println!("ok: {} function(s)", program.functions.len());
            }
        }
        "verify" => {
            let program = load_program(input, json)?;
            let reports = verify::verify(&program);
            if json {
                let items: Vec<String> = reports.iter().map(|r| {
                    let open: Vec<String> = r.open.iter().map(|o| json_string(o)).collect();
                    format!(
                        "{{\"function\":{},\"discharged\":{},\"trusted\":{},\"open\":[{}]}}",
                        json_string(&r.function), r.discharged, r.trusted, open.join(",")
                    )
                }).collect();
                println!("{{\"reports\":[{}]}}", items.join(","));
            } else {
                for r in &reports {
                    println!("{}: discharged {} trusted {} open {}", r.function, r.discharged, r.trusted, r.open.len());
                    for o in &r.open {
                        println!("  {o}");
                    }
                }
            }
            if reports.iter().any(|r| !r.open.is_empty()) {
                return Err("verification failed".into());
            }
        }
        "emit-mlir" => {
            let program = load_program(input, json)?;
            let mlir = lower::lower_to_mlir(&program)?;
            write_out(flag("-o"), mlir.as_bytes())?;
        }
        "emit-llvm" => {
            let program = load_program(input, json)?;
            let (_, llvm) = mlir_and_llvm(&program)?;
            write_out(flag("-o"), llvm.as_bytes())?;
        }
        "build" => {
            let program = load_program(input, json)?;
            let (_, llvm) = mlir_and_llvm(&program)?;
            let output = flag("-o").ok_or("build needs -o <file>")?;
            let object = args.iter().any(|a| a == "--object");
            // M4 schedule facts drive the final backend without a custom code generator.
            let mut schedule_flags: Vec<String> = Vec::new();
            if let Some(n) = program.functions.iter().find_map(|f| f.schedule.unroll) {
                schedule_flags.extend([
                    "-mllvm".into(),
                    "-unroll-threshold=1000".into(),
                    "-mllvm".into(),
                    format!("-unroll-count={n}"),
                    "-mllvm".into(),
                    "-unroll-runtime".into(),
                ]);
            }
            if program.functions.iter().any(|f| f.schedule.fast_math) {
                schedule_flags.push("-ffast-math".into());
            }
            let mut clang = Command::new(llvm_bin("clang"));
            clang.arg(if object { "-c" } else { "-o" });
            if !object {
                clang.arg(output);
            }
            clang.args(&schedule_flags);
            clang
                .args(["-O3", "-march=native", "-x", "ir", "-"])
                .stdin(std::process::Stdio::piped());
            if object {
                clang.arg("-o").arg(output);
            }
            use std::io::Write;
            let mut child = clang.spawn().map_err(|e| format!("clang: {e}"))?;
            child.stdin.take().unwrap().write_all(llvm.as_bytes()).map_err(|e| e.to_string())?;
            let status = child.wait().map_err(|e| e.to_string())?;
            if !status.success() {
                return Err("clang failed".into());
            }
        }
        other => return Err(format!("unknown command {other:?}")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> &'static str {
        "(module (fn dot ((a (ptr f32 noalias)) (b (ptr f32 noalias)) (n i64)) f32 \
         (effects pure) ((var s f32 (f32 0)) \
         (for i i64 0 n 1 ((set s (fadd s (fmul (load f32 a i) (load f32 b i)))))) \
         (ret s))))"
    }

    fn checked_program() -> ir::Program {
        let sexps = sexpr::parse(sample()).unwrap();
        let mut program = ir::parse_program(&sexps).unwrap();
        ir::check(&mut program).unwrap();
        program
    }

    #[test]
    fn sexpr_roundtrip() {
        let sexps = sexpr::parse(sample()).unwrap();
        let text = sexpr::print_program(&sexps);
        assert_eq!(sexpr::parse(&text).unwrap(), sexps);
    }

    #[test]
    fn binary_roundtrip() {
        let program = checked_program();
        let bytes = codec::encode(&program);
        assert_eq!(&bytes[0..4], b"KXIR");
        let decoded = codec::decode(&bytes).unwrap();
        assert_eq!(decoded, program);
    }

    #[test]
    fn canonical_text_roundtrip() {
        let program = checked_program();
        let sexps = ir::to_sexps(&program);
        let text = sexpr::print_program(&sexps);
        let mut reparsed = ir::parse_program(&sexpr::parse(&text).unwrap()).unwrap();
        ir::check(&mut reparsed).unwrap();
        assert_eq!(reparsed, program);
    }

    #[test]
    fn layout_validation() {
        let src = "(module (struct P ((x f32 0) (y f32 2)) (size 8) (align 4)))";
        let sexps = sexpr::parse(src).unwrap();
        let mut program = ir::parse_program(&sexps).unwrap();
        assert!(ir::check(&mut program).is_err());
    }

    #[test]
    fn lower_to_valid_mlir() {
        let program = checked_program();
        let mlir = lower::lower_to_mlir(&program).unwrap();
        assert!(mlir.contains("func.func @dot"));
    }

    fn parse_path(path: &str) -> ir::Program {
        let src = fs::read_to_string(path).unwrap();
        ir::parse_program(&sexpr::parse(&src).unwrap()).unwrap()
    }

    fn fixture(name: &str) -> ir::Program {
        let path = format!("{}/../tests/{name}", env!("CARGO_MANIFEST_DIR"));
        let mut p = parse_path(&path);
        ir::check(&mut p).unwrap();
        p
    }

    #[test]
    fn m1_strided_array_lowering() {
        let p = fixture("soa.kx");
        assert_eq!(codec::decode(&codec::encode(&p)).unwrap(), p);
        let mlir = lower::lower_to_mlir(&p).unwrap();
        assert!(mlir.contains("arith.muli"), "expected byte-stride GEP: {mlir}");
    }

    #[test]
    fn m2_effects_and_ownership() {
        let root = env!("CARGO_MANIFEST_DIR");
        let mut bad_effect = parse_path(&format!("{root}/../tests/effects_bad.kx"));
        let errors = ir::check(&mut bad_effect).unwrap_err();
        assert!(errors.iter().any(|e| e.contains("store in pure")), "{errors:?}");
        let mut bad_owned = parse_path(&format!("{root}/../tests/owned_bad.kx"));
        let errors = ir::check(&mut bad_owned).unwrap_err();
        assert!(errors.iter().any(|e| e.contains("consumed twice")), "{errors:?}");
    }

    #[test]
    fn m3_kernels_verify() {
        let root = env!("CARGO_MANIFEST_DIR");
        for k in ["dot", "matmul", "prefix", "stencil", "histogram"] {
            let mut p = parse_path(&format!("{root}/../bench/kernels/{k}.kx"));
            ir::check(&mut p).unwrap();
            let reports = verify::verify(&p);
            assert!(reports.iter().all(|r| r.open.is_empty()), "{k}: {reports:?}");
        }
    }

    #[test]
    fn m4_schedule_roundtrip() {
        let p = fixture("schedule.kx");
        assert_eq!(p.functions[0].schedule.unroll, Some(4));
        assert!(p.functions[0].schedule.fast_math);
        assert_eq!(codec::decode(&codec::encode(&p)).unwrap(), p);
        let text = sexpr::print_program(&ir::to_sexps(&p));
        let mut reparsed = ir::parse_program(&sexpr::parse(&text).unwrap()).unwrap();
        ir::check(&mut reparsed).unwrap();
        assert_eq!(reparsed, p);
    }

    #[test]
    fn m5_vector_lowering() {
        let p = fixture("vector.kx");
        assert_eq!(p.functions[0].schedule.vectorize, Some(4));
        assert_eq!(codec::decode(&codec::encode(&p)).unwrap(), p);
        let mlir = lower::lower_to_mlir(&p).unwrap();
        assert!(mlir.contains("llvm.intr.vector.reduce.fadd"), "{mlir}");
        assert!(mlir.contains("vector<4xf32>"), "{mlir}");
        let llvm = mlir_and_llvm(&p).unwrap().1;
        assert!(llvm.contains("llvm.vector.reduce.fadd"), "{llvm}");
    }

    #[test]
    fn m5_fastmath_vector_accumulator() {
        let p = fixture("vector_fast.kx");
        assert!(p.functions[0].schedule.fast_math);
        let mlir = lower::lower_to_mlir(&p).unwrap();
        assert!(mlir.contains("vector.reduction"), "{mlir}");
        assert!(mlir.contains("dense<") && mlir.contains("vector<4xf32>"), "{mlir}");
        let llvm = mlir_and_llvm(&p).unwrap().1;
        assert!(llvm.contains("llvm.vector.reduce.fadd"), "{llvm}");
    }

    #[test]
    fn m6_noalias_argument_attributes() {
        let root = env!("CARGO_MANIFEST_DIR");
        let mut p = parse_path(&format!("{root}/../bench/kernels/matmul.kx"));
        ir::check(&mut p).unwrap();
        let mlir = lower::lower_to_mlir(&p).unwrap();
        assert!(mlir.contains("llvm.noalias"), "{mlir}");
        let llvm = mlir_and_llvm(&p).unwrap().1;
        assert!(llvm.contains("ptr noalias"), "{llvm}");
    }

    #[test]
    fn m6b_scan_lowering() {
        let p = fixture("scan.kx");
        assert_eq!(p.functions[0].schedule.scan, Some(4));
        assert!(p.functions[0].schedule.fast_math);
        assert_eq!(codec::decode(&codec::encode(&p)).unwrap(), p);
        let mlir = lower::lower_to_mlir(&p).unwrap();
        assert!(mlir.contains("llvm.extractelement"), "{mlir}");
        assert!(mlir.contains("llvm.insertelement"), "{mlir}");
        assert!(mlir.contains("vector.broadcast"), "{mlir}");
        let llvm = mlir_and_llvm(&p).unwrap().1;
        assert!(llvm.contains("extractelement"), "{llvm}");
        assert!(llvm.contains("insertelement"), "{llvm}");
    }

    #[test]
    fn m6c_argmax_lowering() {
        let root = env!("CARGO_MANIFEST_DIR");
        let mut p = parse_path(&format!("{root}/../bench/kernels/argmax.kx"));
        ir::check(&mut p).unwrap();
        let mlir = lower::lower_to_mlir(&p).unwrap();
        assert!(mlir.contains("arith.cmpf"), "{mlir}");
        assert!(mlir.contains("arith.select"), "{mlir}");
        assert_eq!(codec::decode(&codec::encode(&p)).unwrap(), p);
    }

    #[test]
    fn m7_conv_blocking() {
        let root = env!("CARGO_MANIFEST_DIR");
        let mut p = parse_path(&format!("{root}/../bench/kernels/conv.kx"));
        ir::check(&mut p).unwrap();
        let before = p.clone();
        opt::optimize(&mut p);
        assert_ne!(p, before, "conv blocking must fire");
        let mlir = lower::lower_to_mlir(&before).unwrap();
        assert!(mlir.contains("arith.muli"), "{mlir}");
        // A mayalias weight blocks the transform.
        let mut bad = before;
        bad.functions[0].params[1].1 = ir::Ty::Ptr {
            inner: Box::new(ir::Ty::Float { bits: 32 }),
            alias: ir::Alias::Mayalias,
        };
        let unchanged = bad.clone();
        opt::optimize(&mut bad);
        assert_eq!(bad, unchanged, "mayalias weight must not be blocked");
    }

    #[test]
    fn m6_reduction_interchange() {
        let root = env!("CARGO_MANIFEST_DIR");
        let mut p = parse_path(&format!("{root}/../bench/kernels/matmul.kx"));
        ir::check(&mut p).unwrap();
        let before = p.clone();
        opt::optimize(&mut p);
        assert_ne!(p, before, "interchange must fire on the benchmark matmul");
        let ir::Stmt::For { body, .. } = &p.functions[0].body[0] else {
            panic!("expected outer i loop");
        };
        assert!(matches!(body[0], ir::Stmt::For { .. }), "zero-init loop missing");
        assert!(
            matches!(&body[1], ir::Stmt::For { name, .. } if name == "k"),
            "interchanged k loop missing"
        );
        let ir::Stmt::For { body: kbody, .. } = &body[1] else { unreachable!() };
        assert!(matches!(kbody[0], ir::Stmt::Var { .. }), "hoisted A load missing");
        assert!(matches!(kbody[1], ir::Stmt::For { .. }), "inner j loop missing");
        // A mayalias output must block the transform.
        let mut bad = before;
        bad.functions[0].params[2].1 = ir::Ty::Ptr {
            inner: Box::new(ir::Ty::Float { bits: 32 }),
            alias: ir::Alias::Mayalias,
        };
        let unchanged = bad.clone();
        opt::optimize(&mut bad);
        assert_eq!(bad, unchanged, "mayalias output must not be interchanged");
    }
}
