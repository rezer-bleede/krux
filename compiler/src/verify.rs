//! M3 verifier: interval proofs for unchecked memory obligations.
//! Overflow obligations on `u*` arithmetic are declared-trust (recorded as counts);
//! this pass discharges bounds proofs and reports what remains open.

use crate::ir::*;
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Hi {
    Const(i128),
    Var(String),
}

#[derive(Clone, Debug)]
struct Interval {
    lo: i128,
    hi: Option<Hi>,
}

impl Interval {
    fn unknown() -> Interval {
        Interval { lo: 0, hi: None }
    }
    fn consts(lo: i128, hi: i128) -> Interval {
        Interval { lo, hi: Some(Hi::Const(hi)) }
    }
}

fn int_range(bits: u8, signed: bool) -> Interval {
    if signed {
        Interval::consts(-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        Interval::consts(0, (1i128 << bits) - 1)
    }
}

fn eval(e: &Expr, env: &HashMap<String, Interval>) -> Option<Interval> {
    match &e.kind {
        ExprKind::Int(v) => Some(Interval::consts(*v, *v)),
        ExprKind::Bool(v) => Some(Interval::consts(*v as i128, *v as i128)),
        ExprKind::Float(_) => None,
        ExprKind::Var(n) => env.get(n).cloned(),
        ExprKind::Cast(ty, inner) => match ty {
            Ty::Int { bits, signed } => {
                let range = int_range(*bits, *signed);
                match eval(inner, env) {
                    // A widening cast preserves the source interval; narrowing does not.
                    Some(src) if src.lo >= range.lo && src.hi.as_ref().map_or(false, |h| match h {
                        Hi::Const(v) => *v <= match &range.hi {
                            Some(Hi::Const(v)) => *v,
                            _ => i128::MAX,
                        },
                        Hi::Var(_) => false,
                    }) => Some(src),
                    _ => Some(range),
                }
            }
            Ty::Bool => Some(Interval::consts(0, 1)),
            _ => eval(inner, env),
        },
        ExprKind::Bin(op, _, a, b) => {
            let x = eval(a, env)?;
            let y = eval(b, env)?;
            match op {
                BinOp::Add => Some(Interval {
                    lo: x.lo + y.lo,
                    hi: match (x.hi, y.hi) {
                        (Some(Hi::Const(a)), Some(Hi::Const(b))) => Some(Hi::Const(a + b)),
                        (Some(Hi::Var(v)), Some(Hi::Const(_)))
                        | (Some(Hi::Const(_)), Some(Hi::Var(v))) => Some(Hi::Var(v)),
                        _ => None,
                    },
                }),
                BinOp::Sub => Some(Interval {
                    lo: x.lo - y.hi.and_then(|h| if let Hi::Const(v) = h { Some(v) } else { None }).unwrap_or(x.lo),
                    hi: match (x.hi, y.lo) {
                        (Some(Hi::Const(a)), b) => Some(Hi::Const(a - b)),
                        (Some(Hi::Var(v)), _) => Some(Hi::Var(v)),
                        _ => None,
                    },
                }),
                BinOp::Mul => match (x.hi, y.hi) {
                    (Some(Hi::Const(a)), Some(Hi::Const(b))) if x.lo >= 0 && y.lo >= 0 => {
                        Some(Interval::consts(x.lo * y.lo, a * b))
                    }
                    _ => None,
                },
                _ => None,
            }
        }
        ExprKind::Cmp(..) => Some(Interval::consts(0, 1)),
        ExprKind::Load { elem, .. } => match elem {
            Ty::Int { bits, signed } => Some(int_range(*bits, *signed)),
            Ty::Bool => Some(Interval::consts(0, 1)),
            _ => None,
        },
        ExprKind::Call(..) => None,
    }
}

#[derive(Debug)]
pub struct Report {
    pub function: String,
    pub discharged: usize,
    pub trusted: usize,
    pub open: Vec<String>,
}

struct Ctx<'a> {
    facts: &'a HashMap<String, Hi>,
    report: &'a mut Report,
}

fn prove(ptr: &Expr, idx: &Expr, ctx: &mut Ctx<'_>, env: &HashMap<String, Interval>) -> bool {
    let name = match &ptr.kind {
        ExprKind::Var(n) => n,
        _ => return false,
    };
    let bound = match ctx.facts.get(name) {
        Some(b) => b,
        None => return false,
    };
    let iv = match eval(idx, env) {
        Some(v) => v,
        None => return false,
    };
    if iv.lo < 0 {
        return false;
    }
    match (&iv.hi, bound) {
        (Some(Hi::Const(i)), Hi::Const(n)) => *i < *n,
        (Some(Hi::Var(v)), Hi::Var(b)) => v == b,
        _ => false,
    }
}

fn check_expr(e: &Expr, ctx: &mut Ctx<'_>, env: &HashMap<String, Interval>) {
    match &e.kind {
        ExprKind::Load { ptr, idx, len, .. } => {
            if len.is_none() && !prove(ptr, idx, ctx, env) {
                ctx.report.open.push(format!("unproved bounds: load {:?}", expr_name(idx)));
            }
        }
        ExprKind::Bin(_, checked, a, b) => {
            if !checked {
                ctx.report.trusted += 1;
            }
            check_expr(a, ctx, env);
            check_expr(b, ctx, env);
        }
        ExprKind::Cast(_, inner) => check_expr(inner, ctx, env),
        ExprKind::Call(_, args) => {
            for a in args {
                check_expr(a, ctx, env);
            }
        }
        ExprKind::Cmp(_, a, b) => {
            check_expr(a, ctx, env);
            check_expr(b, ctx, env);
        }
        _ => {}
    }
}

fn expr_name(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Var(n) => n.clone(),
        ExprKind::Int(v) => v.to_string(),
        _ => "expr".into(),
    }
}

fn walk(stmts: &[Stmt], ctx: &mut Ctx<'_>, env: &mut HashMap<String, Interval>) {
    for st in stmts {
        match st {
            Stmt::Var { name, init, .. } => {
                check_expr(init, ctx, env);
                if let Some(v) = eval(init, env) {
                    env.insert(name.clone(), v);
                }
            }
            Stmt::Set { name, expr } => {
                check_expr(expr, ctx, env);
                if let Some(v) = eval(expr, env) {
                    env.insert(name.clone(), v);
                }
            }
            Stmt::If { cond, then, els } => {
                check_expr(cond, ctx, env);
                walk(then, ctx, &mut env.clone());
                walk(els, ctx, &mut env.clone());
            }
            Stmt::For { name, start, end, step, body } => {
                let s = eval(start, env);
                let e = eval(end, env);
                let p = eval(step, env);
                let iv = match (s, e, p) {
                    (
                        Some(Interval { lo, .. }),
                        Some(Interval { hi: Some(h), .. }),
                        Some(Interval { lo: 1, .. }),
                    ) => Interval {
                        lo,
                        hi: Some(match h {
                            Hi::Const(c) => Hi::Const(c - 1),
                            Hi::Var(v) => Hi::Var(v),
                        }),
                    },
                    (Some(Interval { lo, .. }), Some(Interval { hi: None, .. }), _) => {
                        Interval { lo, hi: None }
                    }
                    _ => Interval::unknown(),
                };
                let mut inner = env.clone();
                inner.insert(name.clone(), iv);
                walk(body, ctx, &mut inner);
            }
            Stmt::While { cond, body } => {
                check_expr(cond, ctx, env);
                walk(body, ctx, &mut env.clone());
            }
            Stmt::Store { ptr, idx, value, len } => {
                check_expr(value, ctx, env);
                if len.is_none() && !prove(ptr, idx, ctx, env) {
                    ctx.report.open.push(format!("unproved bounds: store {:?}", expr_name(idx)));
                }
            }
            Stmt::Ret(Some(e)) => check_expr(e, ctx, env),
            Stmt::Expr(e) => check_expr(e, ctx, env),
            _ => {}
        }
    }
}

pub fn verify(program: &Program) -> Vec<Report> {
    program.functions.iter().map(|f| {
        let mut report = Report {
            function: f.name.clone(),
            discharged: 0,
            trusted: 0,
            open: Vec::new(),
        };
        let facts: HashMap<String, Hi> = f.bounds.iter().map(|(n, b)| (n.clone(), match b {
            Bound::Const(v) => Hi::Const(*v as i128),
            Bound::Var(v) => Hi::Var(v.clone()),
        })).collect();
        let mut env: HashMap<String, Interval> = HashMap::new();
        for (name, ty) in &f.params {
            env.insert(name.clone(), match ty {
                Ty::Int { .. } => Interval { lo: 0, hi: Some(Hi::Var(name.clone())) },
                _ => Interval::unknown(),
            });
        }
        let before = report.open.len();
        walk(&f.body, &mut Ctx { facts: &facts, report: &mut report }, &mut env);
        // Each unchecked load/store that proved is counted by the checker's obligation total.
        report.discharged = f.obligations.saturating_sub(report.trusted + report.open.len() - before);
        report
    }).collect()
}
