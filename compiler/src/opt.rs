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
        if let Some(blocked) = conv_block(&s, noalias, used) {
            out.push(blocked);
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

/// Block the output-channel loop of a convolution-shaped reduction by 8:
/// `for oc { s=0; for ky,kx,ic { s += in[..ic] * w[..ic,oc] }; out[..,oc]=s }`
/// becomes 8 accumulators sharing each input load. Each output still sums its
/// (ky,kx,ic) terms in the original order, so results are bit-identical.
fn conv_block(stmt: &Stmt, noalias: &HashSet<String>, used: &HashSet<String>) -> Option<Stmt> {
    const B: i128 = 8;
    let Stmt::For { name: oc, start: os, end: oe, step: ostep, body } = stmt else {
        return None;
    };
    if body.len() != 3 {
        return None;
    }
    let (ExprKind::Int(ostep_v), ExprKind::Int(start_v), ExprKind::Int(end_v)) =
        (&ostep.kind, &os.kind, &oe.kind)
    else {
        return None;
    };
    if *ostep_v != 1 || (end_v - start_v) % B != 0 || end_v - start_v <= 0 {
        return None;
    }
    let (
        Stmt::Var { name: acc, ty: acc_ty, init },
        Stmt::For { name: ky, start: kys, end: kye, step: kystep, body: kybody },
        Stmt::Store { ptr: out_ptr, idx: out_idx, value: out_val, len: out_len },
    ) = (&body[0], &body[1], &body[2])
    else {
        return None;
    };
    if *acc_ty != F32 || !matches!(init.kind, ExprKind::Float(v) if v == 0.0) {
        return None;
    }
    if !matches!(&out_val.kind, ExprKind::Var(v) if v == acc) || kybody.len() != 1 {
        return None;
    }
    let Stmt::For { name: kx, start: kxs, end: kxe, step: kxstep, body: kxbody } = &kybody[0]
    else {
        return None;
    };
    if kxbody.len() != 1 {
        return None;
    }
    let Stmt::For { name: ic, start: ics, end: ice, step: icstep, body: icbody } = &kxbody[0]
    else {
        return None;
    };
    if icbody.len() != 1 || ky == oc || kx == oc || ic == oc || ky == kx || kx == ic || ky == ic {
        return None;
    }
    // Inner bounds are cloned into the blocked nest: they must be pure and
    // must not depend on the channel loop variable.
    for (s_, e_, st_) in [(kys, kye, kystep), (kxs, kxe, kxstep), (ics, ice, icstep)] {
        if mentions(s_, oc) || mentions(e_, oc) || mentions(st_, oc)
            || !pure_value(s_) || !pure_value(e_) || !pure_value(st_)
        {
            return None;
        }
    }
    let Stmt::Set { name: set_name, expr: sum } = &icbody[0] else { return None };
    if set_name != acc {
        return None;
    }
    let ExprKind::Bin(BinOp::FAdd, _, lhs, rhs) = &sum.kind else { return None };
    if !matches!(&lhs.kind, ExprKind::Var(v) if v == acc) {
        return None;
    }
    let ExprKind::Bin(BinOp::FMul, _, fa, fb) = &rhs.kind else { return None };
    let loads = [fa.as_ref(), fb.as_ref()];
    let mut in_load: Option<&Expr> = None;
    let mut w_load: Option<&Expr> = None;
    for load in loads {
        let ExprKind::Load { elem, ptr, len: None, .. } = &load.kind else { return None };
        if *elem != F32 {
            return None;
        }
        let ExprKind::Var(base) = &ptr.kind else { return None };
        let idx: &Expr = match &load.kind {
            ExprKind::Load { idx, .. } => idx,
            _ => unreachable!(),
        };
        if !noalias.contains(base.as_str()) {
            return None;
        }
        if affine_coeff(idx, oc) == Some(1) {
            if w_load.is_some() {
                return None;
            }
            w_load = Some(load);
        } else if !mentions(idx, oc) {
            if in_load.is_some() {
                return None;
            }
            in_load = Some(load);
        } else {
            return None;
        }
    }
    let (in_load, w_load) = (in_load?, w_load?);
    let in_first = matches!(&fa.kind, ExprKind::Load { .. }) && std::ptr::eq(fa.as_ref(), in_load);
    let ExprKind::Var(in_base) = (match &in_load.kind {
        ExprKind::Load { ptr, .. } => &ptr.kind,
        _ => unreachable!(),
    }) else {
        return None;
    };
    let ExprKind::Var(out_base) = &out_ptr.kind else { return None };
    if !noalias.contains(out_base.as_str())
        || affine_coeff(out_idx, oc) != Some(1)
        || !pure_value(out_idx)
    {
        return None;
    }
    let w_base = match &w_load.kind {
        ExprKind::Load { ptr, .. } => match &ptr.kind {
            ExprKind::Var(n) => n.clone(),
            _ => return None,
        },
        _ => return None,
    };
    if in_base == &w_base || in_base == out_base || &w_base == out_base {
        return None;
    }

    let fresh = |stem: &str| -> String {
        let mut name = stem.to_string();
        let mut n = 0;
        while used.contains(&name) {
            n += 1;
            name = format!("{stem}{n}");
        }
        name
    };
    let ocb = fresh(&format!("{oc}b"));
    let av = fresh(&format!("{acc}in"));
    let accs: Vec<String> = (0..B).map(|r| fresh(&format!("{acc}b{r}"))).collect();

    let subst = |e: &Expr, r: i128| -> Expr { subst_var(e, oc, &ocb, r) };
    let w_at = |r: i128| -> Expr {
        let mut w = subst(w_load, r);
        w.ty = F32;
        w
    };
    let mut ic_body: Vec<Stmt> = vec![Stmt::Var {
        name: av.clone(),
        ty: F32,
        init: (*in_load).clone(),
    }];
    for r in 0..B {
        let prod = if in_first {
            Expr {
                kind: ExprKind::Bin(BinOp::FMul, true,
                    Box::new(Expr { kind: ExprKind::Var(av.clone()), ty: F32 }),
                    Box::new(w_at(r))),
                ty: F32,
            }
        } else {
            Expr {
                kind: ExprKind::Bin(BinOp::FMul, true,
                    Box::new(w_at(r)),
                    Box::new(Expr { kind: ExprKind::Var(av.clone()), ty: F32 })),
                ty: F32,
            }
        };
        ic_body.push(Stmt::Set {
            name: accs[r as usize].clone(),
            expr: Expr {
                kind: ExprKind::Bin(BinOp::FAdd, true,
                    Box::new(Expr { kind: ExprKind::Var(accs[r as usize].clone()), ty: F32 }),
                    Box::new(prod)),
                ty: F32,
            },
        });
    }
    let ic_loop = Stmt::For {
        name: ic.clone(),
        start: (*ics).clone(),
        end: (*ice).clone(),
        step: (*icstep).clone(),
        body: ic_body,
    };
    let kx_loop = Stmt::For {
        name: kx.clone(),
        start: (*kxs).clone(),
        end: (*kxe).clone(),
        step: (*kxstep).clone(),
        body: vec![ic_loop],
    };
    let ky_loop = Stmt::For {
        name: ky.clone(),
        start: (*kys).clone(),
        end: (*kye).clone(),
        step: (*kystep).clone(),
        body: vec![kx_loop],
    };
    let mut body_new: Vec<Stmt> = accs
        .iter()
        .map(|a| Stmt::Var {
            name: a.clone(),
            ty: F32,
            init: Expr { kind: ExprKind::Float(0.0), ty: F32 },
        })
        .collect();
    body_new.push(ky_loop);
    for r in 0..B {
        body_new.push(Stmt::Store {
            ptr: Expr {
                kind: ExprKind::Var(out_base.clone()),
                ty: Ty::Ptr { inner: Box::new(F32), alias: Alias::Noalias },
            },
            idx: subst(out_idx, r),
            value: Expr { kind: ExprKind::Var(accs[r as usize].clone()), ty: F32 },
            len: (*out_len).clone(),
        });
    }
    Some(Stmt::For {
        name: ocb,
        start: (*os).clone(),
        end: (*oe).clone(),
        step: Expr { kind: ExprKind::Int(B), ty: Ty::int(64, true) },
        body: body_new,
    })
}

/// Replace `Var(target)` with `(uadd Var(block) r)`.
fn subst_var(e: &Expr, target: &str, block: &str, r: i128) -> Expr {
    let kind = match &e.kind {
        ExprKind::Var(n) if n == target => ExprKind::Bin(
            BinOp::Add,
            false,
            Box::new(Expr { kind: ExprKind::Var(block.to_string()), ty: Ty::int(64, true) }),
            Box::new(Expr { kind: ExprKind::Int(r), ty: Ty::int(64, true) }),
        ),
        ExprKind::Bin(op, c, a, b) => {
            ExprKind::Bin(*op, *c, Box::new(subst_var(a, target, block, r)), Box::new(subst_var(b, target, block, r)))
        }
        ExprKind::Cmp(op, a, b) => ExprKind::Cmp(*op, Box::new(subst_var(a, target, block, r)), Box::new(subst_var(b, target, block, r))),
        ExprKind::Cast(ty, a) => ExprKind::Cast(ty.clone(), Box::new(subst_var(a, target, block, r))),
        ExprKind::Load { elem, ptr, idx, len } => ExprKind::Load {
            elem: elem.clone(),
            ptr: Box::new(subst_var(ptr, target, block, r)),
            idx: Box::new(subst_var(idx, target, block, r)),
            len: len.as_ref().map(|l| Box::new(subst_var(l, target, block, r))),
        },
        ExprKind::Call(name, args) => {
            ExprKind::Call(name.clone(), args.iter().map(|a| subst_var(a, target, block, r)).collect())
        }
        other => other.clone(),
    };
    Expr { kind, ty: e.ty.clone() }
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
