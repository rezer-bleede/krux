//! Pattern-directed KIR optimizations.
//!
//! These are semantics-preserving loop transformations on the structured IR, not
//! rewrites of benchmark source. The reduction-nest interchange turns a strided
//! reduction into a contiguous one while keeping every output's reduction order.

use crate::ir::*;
use std::collections::HashSet;

const F32: Ty = Ty::Float { bits: 32 };

pub fn optimize(program: &mut Program) {
    for f in &mut program.functions {
        let noalias: HashSet<String> = f
            .params
            .iter()
            .filter(|(_, ty)| matches!(ty, Ty::Ptr { alias: Alias::Noalias, .. }))
            .map(|(n, _)| n.clone())
            .collect();
        if noalias.is_empty() {
            continue;
        }
        let mut used = HashSet::new();
        collect_names(&f.body, &mut used);
        f.body = rewrite(std::mem::take(&mut f.body), &noalias, &used);
    }
}

fn collect_names(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::Var { name, .. } | Stmt::Set { name, .. } => {
                out.insert(name.clone());
            }
            Stmt::For { name, body, .. } => {
                out.insert(name.clone());
                collect_names(body, out);
            }
            Stmt::If { then, els, .. } => {
                collect_names(then, out);
                collect_names(els, out);
            }
            Stmt::While { body, .. } => collect_names(body, out),
            _ => {}
        }
    }
}

fn rewrite(stmts: Vec<Stmt>, noalias: &HashSet<String>, used: &HashSet<String>) -> Vec<Stmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        if let Some((zero, update)) = interchange(&s, noalias, used) {
            out.push(zero);
            out.push(update);
            continue;
        }
        out.push(match s {
            Stmt::For { name, start, end, step, body } => Stmt::For {
                name,
                start,
                end,
                step,
                body: rewrite(body, noalias, used),
            },
            Stmt::If { cond, then, els } => Stmt::If {
                cond,
                then: rewrite(then, noalias, used),
                els: rewrite(els, noalias, used),
            },
            Stmt::While { cond, body } => Stmt::While {
                cond,
                body: rewrite(body, noalias, used),
            },
            other => other,
        });
    }
    out
}

/// Recognize `for j { s=0; for k { s += A[f(k,i)]*B[g(k,j)] }; C[h(i,j)]=s }`
/// and return the zero-init loop plus the interchanged k -> j loop.
fn interchange(
    stmt: &Stmt,
    noalias: &HashSet<String>,
    used: &HashSet<String>,
) -> Option<(Stmt, Stmt)> {
    let Stmt::For { name: j, start: js, end: je, step: jstep, body } = stmt else {
        return None;
    };
    if body.len() != 3 {
        return None;
    }
    let (
        Stmt::Var { name: acc, ty: init_ty, init },
        Stmt::For { name: k, start: ks, end: ke, step: kstep, body: kbody },
        Stmt::Store { ptr, idx: cj, value, len: store_len },
    ) = (&body[0], &body[1], &body[2]) else {
        return None;
    };
    if *init_ty != F32 || !matches!(init.kind, ExprKind::Float(v) if v == 0.0) || kbody.len() != 1 {
        return None;
    }
    let Stmt::Set { name: set_name, expr: sum } = &kbody[0] else {
        return None;
    };
    if set_name != acc || !matches!(&value.kind, ExprKind::Var(v) if v == acc) {
        return None;
    }
    let ExprKind::Var(c) = &ptr.kind else { return None };
    let ExprKind::Bin(BinOp::FAdd, _, lhs, rhs) = &sum.kind else { return None };
    if !matches!(&lhs.kind, ExprKind::Var(v) if v == acc) {
        return None;
    }
    let ExprKind::Bin(BinOp::FMul, _, a, b) = &rhs.kind else { return None };
    let (
        ExprKind::Load { elem: ea, ptr: pa, idx: e1, len: l1 },
        ExprKind::Load { elem: eb, ptr: pb, idx: e2, len: l2 },
    ) = (&a.kind, &b.kind) else { return None };
    if *ea != F32 || *eb != F32 {
        return None;
    }
    let (ExprKind::Var(pa), ExprKind::Var(pb)) = (&pa.kind, &pb.kind) else { return None };
    if !(noalias.contains(pa)
        && noalias.contains(pb)
        && noalias.contains(c)
        && pa != pb
        && pa != c
        && pb != c)
    {
        return None;
    }
    // A's index must not depend on j so it can be hoisted out of the j loop.
    if mentions(e1, j) {
        return None;
    }
    // The j trip count must not depend on k (k moves outside j).
    if mentions(js, k) || mentions(je, k) || mentions(jstep, k) {
        return None;
    }
    // These expressions are duplicated, so they must be pure values.
    if !pure_value(js) || !pure_value(je) || !pure_value(jstep) || !pure_value(cj) {
        return None;
    }
    // j must index distinct output elements.
    if affine_coeff(cj, j) != Some(1) {
        return None;
    }
    let mut av_name = format!("{acc}_ik");
    let mut n = 0;
    while used.contains(&av_name) {
        n += 1;
        av_name = format!("{acc}_ik{n}");
    }

    let zero = Expr {
        kind: ExprKind::Float(0.0),
        ty: F32,
    };
    let out_ptr = || -> Expr {
        Expr {
            kind: ExprKind::Var(c.clone()),
            ty: Ty::Ptr { inner: Box::new(F32), alias: Alias::Noalias },
        }
    };
    let out_idx = || -> Expr { (*cj).clone() };
    let load_out = Expr {
        kind: ExprKind::Load {
            elem: F32,
            ptr: Box::new(out_ptr()),
            idx: Box::new(out_idx()),
            len: store_len.as_ref().map(|l| Box::new((*l).clone())),
        },
        ty: F32,
    };
    let prod = Expr {
        kind: ExprKind::Bin(
            BinOp::FMul,
            true,
            Box::new(Expr { kind: ExprKind::Var(av_name.clone()), ty: F32 }),
            Box::new((**b).clone()),
        ),
        ty: F32,
    };
    let sum_expr = Expr {
        kind: ExprKind::Bin(BinOp::FAdd, true, Box::new(load_out), Box::new(prod)),
        ty: F32,
    };
    let store = |value: Expr| -> Stmt {
        Stmt::Store {
            ptr: out_ptr(),
            idx: out_idx(),
            value,
            len: (*store_len).clone(),
        }
    };

    let zero_loop = Stmt::For {
        name: j.clone(),
        start: (*js).clone(),
        end: (*je).clone(),
        step: (*jstep).clone(),
        body: vec![store(zero)],
    };
    let update_j = Stmt::For {
        name: j.clone(),
        start: (*js).clone(),
        end: (*je).clone(),
        step: (*jstep).clone(),
        body: vec![store(sum_expr)],
    };
    let k_loop = Stmt::For {
        name: k.clone(),
        start: (*ks).clone(),
        end: (*ke).clone(),
        step: (*kstep).clone(),
        body: vec![
            Stmt::Var {
                name: av_name,
                ty: F32,
                init: (**a).clone(),
            },
            update_j,
        ],
    };
    let _ = (l1, l2); // checked loads are preserved verbatim in the cloned expressions
    Some((zero_loop, k_loop))
}

fn mentions(e: &Expr, name: &str) -> bool {
    match &e.kind {
        ExprKind::Var(n) => n == name,
        ExprKind::Bin(_, _, a, b) | ExprKind::Cmp(_, a, b) => mentions(a, name) || mentions(b, name),
        ExprKind::Cast(_, a) => mentions(a, name),
        ExprKind::Load { ptr, idx, len, .. } => {
            mentions(ptr, name) || mentions(idx, name) || len.as_ref().is_some_and(|l| mentions(l, name))
        }
        ExprKind::Call(_, args) => args.iter().any(|a| mentions(a, name)),
        _ => false,
    }
}

fn pure_value(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Var(_) | ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) => true,
        ExprKind::Bin(_, _, a, b) | ExprKind::Cmp(_, a, b) => pure_value(a) && pure_value(b),
        ExprKind::Cast(_, a) => pure_value(a),
        _ => false,
    }
}

/// Coefficient of `name` in an affine expression, if it is affine.
fn affine_coeff(e: &Expr, name: &str) -> Option<i128> {
    match &e.kind {
        ExprKind::Int(_) => Some(0),
        ExprKind::Var(n) => Some((n == name) as i128),
        ExprKind::Cast(_, a) => affine_coeff(a, name),
        ExprKind::Bin(BinOp::Add | BinOp::Sub, _, a, b) => {
            let x = affine_coeff(a, name)?;
            let y = affine_coeff(b, name)?;
            Some(if matches!(e.kind, ExprKind::Bin(BinOp::Sub, _, _, _)) { x - y } else { x + y })
        }
        ExprKind::Bin(BinOp::Mul, _, a, b) => {
            if let Some(v) = const_val(a) {
                return Some(affine_coeff(b, name)? * v);
            }
            if let Some(v) = const_val(b) {
                return Some(affine_coeff(a, name)? * v);
            }
            let x = affine_coeff(a, name)?;
            let y = affine_coeff(b, name)?;
            if x == 0 || y == 0 { Some(x + y) } else { None }
        }
        _ => None,
    }
}

fn const_val(e: &Expr) -> Option<i128> {
    match &e.kind {
        ExprKind::Int(v) => Some(*v),
        _ => None,
    }
}
