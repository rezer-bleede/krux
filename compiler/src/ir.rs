//! Typed program graph (KIR). One canonical shape for parsing, checking, encoding and lowering.

use crate::sexpr::Sexp;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alias {
    Noalias,
    Mayalias,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    Unknown,
    Unit,
    Bool,
    Int { bits: u8, signed: bool },
    Float { bits: u8 },
    Ptr { inner: Box<Ty>, alias: Alias },
    Array {
        inner: Box<Ty>,
        len: usize,
        stride: usize,
        align: usize,
    },
    Struct(String),
}

impl Ty {
    pub fn int(bits: u8, signed: bool) -> Ty {
        Ty::Int { bits, signed }
    }
    pub fn size(&self) -> usize {
        match self {
            Ty::Bool => 1,
            Ty::Int { bits, .. } | Ty::Float { bits } => (*bits as usize).div_ceil(8),
            Ty::Ptr { .. } => 8,
            Ty::Array { inner, len, stride, .. } => {
                if *len == 0 { 0 } else { (*len - 1) * stride + inner.size() }
            }
            Ty::Struct(_) => 0, // resolved by the layout table
            Ty::Unknown | Ty::Unit => 0,
        }
    }
    pub fn align(&self) -> usize {
        match self {
            Ty::Array { align, .. } => *align,
            _ => self.size().max(1),
        }
    }
    pub fn stride(&self) -> usize {
        match self {
            Ty::Array { stride, .. } => *stride,
            _ => self.size().max(1),
        }
    }
    pub fn is_float(&self) -> bool {
        matches!(self, Ty::Float { .. })
    }
    pub fn is_int(&self) -> bool {
        matches!(self, Ty::Bool | Ty::Int { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    FAdd,
    FSub,
    FMul,
    FDiv,
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    FLt,
    FLe,
    FGt,
    FGe,
    FEq,
    FNe,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    Int(i128),
    Float(f64),
    Bool(bool),
    Var(String),
    Bin(BinOp, bool, Box<Expr>, Box<Expr>), // checked?
    Cmp(CmpOp, Box<Expr>, Box<Expr>),
    Cast(Ty, Box<Expr>),
    Load {
        elem: Ty,
        ptr: Box<Expr>,
        idx: Box<Expr>,
        len: Option<Box<Expr>>, // Some => checked
    },
    Call(String, Vec<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub ty: Ty,
}

impl Expr {
    fn new(kind: ExprKind, ty: Ty) -> Expr {
        Expr { kind, ty }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Var {
        name: String,
        ty: Ty,
        init: Expr,
    },
    Set {
        name: String,
        expr: Expr,
    },
    If {
        cond: Expr,
        then: Vec<Stmt>,
        els: Vec<Stmt>,
    },
    For {
        name: String,
        start: Expr,
        end: Expr,
        step: Expr,
        body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Store {
        ptr: Expr,
        idx: Expr,
        value: Expr,
        len: Option<Expr>,
    },
    Ret(Option<Expr>),
    Expr(Expr),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    pub ty: Ty,
    pub offset: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub name: String,
    pub fields: Vec<Field>,
    pub size: usize,
    pub align: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Extern {
    pub name: String,
    pub args: Vec<Ty>,
    pub ret: Ty,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    Pure,
    Readonly,
    Io,
}

impl Effect {
    pub fn parse(s: &str) -> Result<Effect, String> {
        match s {
            "pure" => Ok(Effect::Pure),
            "readonly" => Ok(Effect::Readonly),
            "io" | "write" => Ok(Effect::Io),
            other => Err(format!("unknown effect {other}")),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Effect::Pure => "pure",
            Effect::Readonly => "readonly",
            Effect::Io => "io",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Bound {
    Const(usize),
    Var(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Schedule {
    pub unroll: Option<u32>,
    pub vectorize: Option<u32>,
    pub scan: Option<u32>,
    pub fast_math: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub name: String,
    pub params: Vec<(String, Ty)>,
    pub ret: Ty,
    pub body: Vec<Stmt>,
    pub effects: Effect,
    pub owned: Vec<String>,
    pub bounds: Vec<(String, Bound)>,
    pub schedule: Schedule,
    pub obligations: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub layouts: Vec<Layout>,
    pub externs: Vec<Extern>,
    pub functions: Vec<Function>,
}

fn atom<'a>(s: &'a Sexp, ctx: &str) -> Result<&'a str, String> {
    s.atom()
        .ok_or_else(|| format!("{ctx}: expected atom, got {s:?}"))
}

fn list<'a>(s: &'a Sexp, ctx: &str) -> Result<&'a [Sexp], String> {
    s.list()
        .ok_or_else(|| format!("{ctx}: expected list, got {s:?}"))
}

fn head<'a>(s: &'a Sexp, ctx: &str) -> Result<(&'a str, &'a [Sexp]), String> {
    let items = list(s, ctx)?;
    let h = items
        .first()
        .ok_or_else(|| format!("{ctx}: empty list"))?
        .atom()
        .ok_or_else(|| format!("{ctx}: head is not an atom"))?;
    Ok((h, &items[1..]))
}

fn parse_ty(s: &Sexp) -> Result<Ty, String> {
    if let Some(name) = s.atom() {
        return match name {
            "unit" => Ok(Ty::Unit),
            "bool" => Ok(Ty::Bool),
            "i8" => Ok(Ty::int(8, true)),
            "i16" => Ok(Ty::int(16, true)),
            "i32" => Ok(Ty::int(32, true)),
            "i64" => Ok(Ty::int(64, true)),
            "u8" => Ok(Ty::int(8, false)),
            "u16" => Ok(Ty::int(16, false)),
            "u32" => Ok(Ty::int(32, false)),
            "u64" => Ok(Ty::int(64, false)),
            "f32" => Ok(Ty::Float { bits: 32 }),
            "f64" => Ok(Ty::Float { bits: 64 }),
            other => Ok(Ty::Struct(other.to_string())),
        };
    }
    let (h, args) = head(s, "type")?;
    match h {
        "ptr" => {
            let inner = parse_ty(&args[0])?;
            let alias = match args.get(1).and_then(|s| s.atom()) {
                Some("mayalias") => Alias::Mayalias,
                _ => Alias::Noalias,
            };
            Ok(Ty::Ptr {
                inner: Box::new(inner),
                alias,
            })
        }
        "array" => {
            let inner = Box::new(parse_ty(&args[0])?);
            let len: usize = args[1].atom().ok_or("expected atom")?.parse().map_err(|_| "bad array length".to_string())?;
            let stride = find_kv_usize(args, "stride")?.unwrap_or(inner.size());
            let align = find_kv_usize(args, "align")?.unwrap_or(inner.align());
            Ok(Ty::Array { inner, len, stride, align })
        }
        "structref" => Ok(Ty::Struct(args[0].atom().ok_or("expected atom")?.to_string())),
        _ => Err(format!("unknown type constructor {h}")),
    }
}

fn literal(s: &Sexp) -> Option<Expr> {
    let text = s.atom()?;
    if let Ok(v) = text.parse::<i128>() {
        return Some(Expr::new(ExprKind::Int(v), Ty::int(64, true)));
    }
    if let Ok(v) = text.parse::<f64>() {
        return Some(Expr::new(ExprKind::Float(v), Ty::Float { bits: 64 }));
    }
    None
}

fn parse_expr(s: &Sexp) -> Result<Expr, String> {
    if let Some(e) = literal(s) {
        return Ok(e);
    }
    if let Some(name) = s.atom() {
        if name == "true" || name == "false" {
            return Ok(Expr::new(
                ExprKind::Bool(name == "true"),
                Ty::Bool,
            ));
        }
        return Ok(Expr::new(ExprKind::Var(name.to_string()), Ty::Unknown));
    }
    let (h, args) = head(s, "expression")?;
    if let Ok(ty) = parse_ty(&Sexp::Atom(h.to_string())) {
        if !matches!(ty, Ty::Unknown | Ty::Unit | Ty::Struct(_)) {
            let e = parse_expr(&args[0])?;
            let kind = match (e.kind, &ty) {
                (ExprKind::Int(v), Ty::Int { .. }) => ExprKind::Int(v),
                (ExprKind::Int(v), Ty::Float { .. }) => ExprKind::Float(v as f64),
                (ExprKind::Float(v), Ty::Float { .. }) => ExprKind::Float(v),
                (k, _) => k,
            };
            return Ok(Expr::new(kind, ty));
        }
    }
    let bin = |s: &Sexp, op: BinOp, checked: bool| -> Result<Expr, String> {
        Ok(Expr::new(
            ExprKind::Bin(
                op,
                checked,
                Box::new(parse_expr(&s.list().ok_or("bad bin")?[1])?),
                Box::new(parse_expr(&s.list().ok_or("bad bin")?[2])?),
            ),
            Ty::Unknown,
        ))
    };
    match h {
        "true" => Ok(Expr::new(ExprKind::Bool(true), Ty::Bool)),
        "false" => Ok(Expr::new(ExprKind::Bool(false), Ty::Bool)),
        "add" | "uadd" => bin(s, BinOp::Add, h == "add"),
        "sub" | "usub" => bin(s, BinOp::Sub, h == "sub"),
        "mul" | "umul" => bin(s, BinOp::Mul, h == "mul"),
        "div" | "udiv" => bin(s, BinOp::Div, h == "div"),
        "rem" | "urem" => bin(s, BinOp::Rem, h == "rem"),
        "fadd" => bin(s, BinOp::FAdd, true),
        "fsub" => bin(s, BinOp::FSub, true),
        "fmul" => bin(s, BinOp::FMul, true),
        "fdiv" => bin(s, BinOp::FDiv, true),
        "and" => bin(s, BinOp::And, true),
        "or" => bin(s, BinOp::Or, true),
        "xor" => bin(s, BinOp::Xor, true),
        "shl" | "ushl" => bin(s, BinOp::Shl, h == "shl"),
        "shr" | "ushr" => bin(s, BinOp::Shr, h == "shr"),
        "lt" => cmp(s, CmpOp::Lt),
        "le" => cmp(s, CmpOp::Le),
        "gt" => cmp(s, CmpOp::Gt),
        "ge" => cmp(s, CmpOp::Ge),
        "eq" => cmp(s, CmpOp::Eq),
        "ne" => cmp(s, CmpOp::Ne),
        "flt" => cmp(s, CmpOp::FLt),
        "fle" => cmp(s, CmpOp::FLe),
        "fgt" => cmp(s, CmpOp::FGt),
        "fge" => cmp(s, CmpOp::FGe),
        "feq" => cmp(s, CmpOp::FEq),
        "fne" => cmp(s, CmpOp::FNe),
        "cast" => Ok(Expr::new(
            ExprKind::Cast(parse_ty(&args[0])?, Box::new(parse_expr(&args[1])?)),
            Ty::Unknown,
        )),
        "load" | "cload" => {
            let elem = parse_ty(&args[0])?;
            Ok(Expr::new(
                ExprKind::Load {
                    elem: elem.clone(),
                    ptr: Box::new(parse_expr(&args[1])?),
                    idx: Box::new(parse_expr(&args[2])?),
                    len: if h == "cload" {
                        Some(Box::new(parse_expr(&args[3])?))
                    } else {
                        None
                    },
                },
                elem,
            ))
        }
        "call" => {
            let name = atom(&args[0], "call name")?.to_string();
            let mut call_args = Vec::new();
            for a in &args[1..] {
                call_args.push(parse_expr(a)?);
            }
            Ok(Expr::new(ExprKind::Call(name, call_args), Ty::Unknown))
        }
        _ if args.is_empty() => Ok(Expr::new(ExprKind::Var(h.to_string()), Ty::Unknown)),
        _ => Err(format!("unknown expression {h}")),
    }
}

fn cmp(s: &Sexp, op: CmpOp) -> Result<Expr, String> {
    let args = s.list().ok_or("bad cmp")?;
    Ok(Expr::new(
        ExprKind::Cmp(
            op,
            Box::new(parse_expr(&args[1])?),
            Box::new(parse_expr(&args[2])?),
        ),
        Ty::Bool,
    ))
}

fn parse_stmts(items: &[Sexp]) -> Result<Vec<Stmt>, String> {
    items.iter().map(parse_stmt).collect()
}

fn parse_stmt(s: &Sexp) -> Result<Stmt, String> {
    let (h, args) = head(s, "statement")?;
    match h {
        "var" => Ok(Stmt::Var {
            name: atom(&args[0], "var name")?.to_string(),
            ty: parse_ty(&args[1])?,
            init: parse_expr(&args[2])?,
        }),
        "set" => Ok(Stmt::Set {
            name: atom(&args[0], "set name")?.to_string(),
            expr: parse_expr(&args[1])?,
        }),
        "if" => Ok(Stmt::If {
            cond: parse_expr(&args[0])?,
            then: parse_stmts(list(&args[1], "then")?)?,
            els: parse_stmts(list(&args[2], "else")?)?,
        }),
        "for" => Ok(Stmt::For {
            name: atom(&args[0], "for name")?.to_string(),
            start: parse_expr(&args[2])?,
            end: parse_expr(&args[3])?,
            step: parse_expr(&args[4])?,
            body: parse_stmts(list(&args[5], "for body")?)?,
        }),
        "while" => Ok(Stmt::While {
            cond: parse_expr(&args[0])?,
            body: parse_stmts(list(&args[1], "while body")?)?,
        }),
        "store" | "cstore" => Ok(Stmt::Store {
            ptr: parse_expr(&args[0])?,
            idx: parse_expr(&args[1])?,
            value: parse_expr(&args[2])?,
            len: if h == "cstore" {
                Some(parse_expr(&args[3])?)
            } else {
                None
            },
        }),
        "ret" => Ok(Stmt::Ret(if args.is_empty() {
            None
        } else {
            Some(parse_expr(&args[0])?)
        })),
        _ => Ok(Stmt::Expr(parse_expr(s)?)),
    }
}

pub fn parse_program(items: &[Sexp]) -> Result<Program, String> {
    let mut program = Program {
        layouts: Vec::new(),
        externs: Vec::new(),
        functions: Vec::new(),
    };
    for item in items {
        let (h, args) = head(item, "module item")?;
        match h {
            "module" => {
                for child in list(&Sexp::List(vec![Sexp::Atom("module".into())]), "module")? {
                    let _ = child;
                }
                for child in args {
                    // Nested module contents are handled by the same arm recursively.
                    let (ch, ca) = head(child, "module child")?;
                    match ch {
                        "struct" => program.layouts.push(parse_layout(ca)?),
                        "extern" => program.externs.push(parse_extern(ca)?),
                        "fn" => program.functions.push(parse_function(ca)?),
                        _ => return Err(format!("unknown module child {ch}")),
                    }
                }
            }
            "struct" => program.layouts.push(parse_layout(args)?),
            "extern" => program.externs.push(parse_extern(args)?),
            "fn" => program.functions.push(parse_function(args)?),
            _ => return Err(format!("unknown module item {h}")),
        }
    }
    Ok(program)
}

fn parse_layout(args: &[Sexp]) -> Result<Layout, String> {
    let name = atom(&args[0], "struct name")?.to_string();
    let mut fields = Vec::new();
    for f in list(&args[1], "struct fields")? {
        let fa = list(f, "field")?;
        fields.push(Field {
            name: atom(&fa[0], "field name")?.to_string(),
            ty: parse_ty(&fa[1])?,
            offset: fa[2].atom().ok_or("expected atom")?.parse().map_err(|_| "bad offset".to_string())?,
        });
    }
    let size = parse_kv(args, "size")?;
    let align = parse_kv(args, "align")?;
    Ok(Layout {
        name,
        fields,
        size,
        align,
    })
}

fn parse_kv(args: &[Sexp], key: &str) -> Result<usize, String> {
    for (i, s) in args.iter().enumerate() {
        if s.atom() == Some(key) {
            return args[i + 1]
                .atom().ok_or("expected atom")?
                .parse()
                .map_err(|_| format!("bad {key}"));
        }
        if let Some(items) = s.list() {
            if items.first().and_then(|x| x.atom()) == Some(key) {
                return items[1].atom().ok_or("expected atom")?.parse().map_err(|_| format!("bad {key}"));
            }
        }
    }
    Err(format!("missing {key}"))
}

fn find_kv_usize(args: &[Sexp], key: &str) -> Result<Option<usize>, String> {
    for s in args {
        if let Some(items) = s.list() {
            if items.first().and_then(|x| x.atom()) == Some(key) {
                let v: usize = items[1]
                    .atom()
                    .ok_or("expected atom")?
                    .parse()
                    .map_err(|_| format!("bad {key}"))?;
                return Ok(Some(v));
            }
        }
    }
    Ok(None)
}

fn parse_extern(args: &[Sexp]) -> Result<Extern, String> {
    let mut arg_types = Vec::new();
    for t in list(&args[1], "extern args")? {
        arg_types.push(parse_ty(t)?);
    }
    Ok(Extern {
        name: atom(&args[0], "extern name")?.to_string(),
        args: arg_types,
        ret: parse_ty(&args[2])?,
    })
}

fn parse_function(args: &[Sexp]) -> Result<Function, String> {
    let name = atom(&args[0], "fn name")?.to_string();
    let mut params = Vec::new();
    for p in list(&args[1], "fn params")? {
        let pa = list(p, "param")?;
        params.push((atom(&pa[0], "param name")?.to_string(), parse_ty(&pa[1])?));
    }
    let ret = parse_ty(&args[2])?;
    let mut effects = Effect::Io;
    let mut owned = Vec::new();
    let mut bounds = Vec::new();
    let mut schedule = Schedule::default();
    let mut body_items = None;
    for item in &args[3..] {
        let (h, a) = match head(item, "fn item") {
            Ok(v) => v,
            Err(_) => {
                body_items = Some(list(item, "fn body")?);
                break;
            }
        };
        match h {
            "effects" => effects = Effect::parse(atom(&a[0], "effects")?)?,
            "owned" => {
                for n in a {
                    owned.push(atom(n, "owned")?.to_string());
                }
            }
            "bounds" => {
                let mut i = 0;
                while i < a.len() {
                    let nested = a[i].list().is_some();
                    let (param, text) = if nested {
                        let ba = list(&a[i], "bounds")?;
                        (atom(&ba[0], "bounds name")?, atom(&ba[1], "bounds value")?)
                    } else {
                        (
                            atom(&a[i], "bounds name")?,
                            atom(a.get(i + 1).ok_or("missing bounds value")?, "bounds value")?,
                        )
                    };
                    let param = param.to_string();
                    let bound = match text.parse::<usize>() {
                        Ok(v) => Bound::Const(v),
                        Err(_) => Bound::Var(text.to_string()),
                    };
                    bounds.push((param, bound));
                    i += if nested { 1 } else { 2 };
                }
            }
            "schedule" => {
                for fact in a {
                    let (fh, fa) = head(fact, "schedule")?;
                    match fh {
                        "unroll" => {
                            schedule.unroll = Some(
                                fa[0].atom().ok_or("expected unroll factor")?
                                    .parse().map_err(|_| "bad unroll factor".to_string())?,
                            );
                        }
                        "vectorize" => {
                            schedule.vectorize = Some(
                                fa[0].atom().ok_or("expected vectorize factor")?
                                    .parse().map_err(|_| "bad vectorize factor".to_string())?,
                            );
                        }
                        "scan" => {
                            schedule.scan = Some(
                                fa[0].atom().ok_or("expected scan factor")?
                                    .parse().map_err(|_| "bad scan factor".to_string())?,
                            );
                        }
                        "fastmath" => schedule.fast_math = true,
                        _ => return Err(format!("unknown schedule fact {fh}")),
                    }
                }
            }
            _ => {
                body_items = Some(list(item, "fn body")?);
                break;
            }
        }
    }
    let body = parse_stmts(body_items.ok_or("missing fn body")?)?;
    Ok(Function {
        name,
        params,
        ret,
        body,
        effects,
        owned,
        bounds,
        schedule,
        obligations: 0,
    })
}

// ---- type checking -------------------------------------------------------

struct CheckCtx<'a> {
    program: &'a Program,
    env: HashMap<String, Ty>,
    rets: Ty,
    effects: Effect,
    owned: HashSet<String>,
    consumed: HashSet<String>,
    callee_effects: HashMap<String, Effect>,
    obligations: usize,
    errors: Vec<String>,
}

fn validate_ty(ty: &Ty, errors: &mut Vec<String>) {
    match ty {
        Ty::Array { inner, stride, align, .. } => {
            validate_ty(inner, errors);
            if *stride < inner.size() {
                errors.push("array stride smaller than element size".into());
            }
            if *align == 0 || !align.is_power_of_two() {
                errors.push("array align must be a power of two".into());
            } else if *stride % *align != 0 {
                errors.push("array stride not a multiple of align".into());
            }
        }
        Ty::Ptr { inner, .. } => validate_ty(inner, errors),
        _ => {}
    }
}

pub fn check(program: &mut Program) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    for layout in &program.layouts {
        let mut end = 0;
        for field in &layout.fields {
            if field.offset < end {
                errors.push(format!("struct {}: field {} overlaps", layout.name, field.name));
            }
            if field.offset % field.ty.align() != 0 {
                errors.push(format!("struct {}: field {} misaligned", layout.name, field.name));
            }
            end = field.offset + field.ty.size();
        }
        if end > layout.size || layout.align == 0 || !layout.align.is_power_of_two() {
            errors.push(format!("struct {}: invalid size/align", layout.name));
        }
    }
    let program_snapshot = program.clone();
    let callee_effects: HashMap<String, Effect> = program_snapshot
        .functions
        .iter()
        .map(|f| (f.name.clone(), f.effects))
        .collect();
    for f in &mut program.functions {
        let mut ctx = CheckCtx {
            program: &program_snapshot,
            env: HashMap::new(),
            rets: f.ret.clone(),
            effects: f.effects,
            owned: f.owned.iter().cloned().collect(),
            consumed: HashSet::new(),
            callee_effects: callee_effects.clone(),
            obligations: 0,
            errors: Vec::new(),
        };
        for (name, ty) in &f.params {
            validate_ty(ty, &mut ctx.errors);
            ctx.env.insert(name.clone(), ty.clone());
            if ctx.owned.contains(name) && !matches!(ty, Ty::Ptr { .. }) {
                ctx.errors.push(format!("owned {name}: not a pointer"));
            }
        }
        for name in &f.owned {
            if !ctx.env.contains_key(name) {
                ctx.errors.push(format!("owned {name}: unknown parameter"));
            }
        }
        for (name, _) in &f.bounds {
            if !ctx.env.contains_key(name) {
                ctx.errors.push(format!("bounds {name}: unknown parameter"));
            }
        }
        let mut body = std::mem::take(&mut f.body);
        check_stmts(&mut body, &mut ctx);
        f.body = body;
        f.obligations = ctx.obligations;
        errors.extend(ctx.errors);
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn check_stmts(stmts: &mut [Stmt], ctx: &mut CheckCtx<'_>) {
    for stmt in stmts {
        match stmt {
            Stmt::Var { name, ty, init } => {
                check_expr(init, ctx);
                if init.ty != Ty::Unknown && init.ty != *ty {
                    ctx.errors.push(format!("var {name}: type mismatch {:?} vs {ty:?}", init.ty));
                }
                if let ExprKind::Var(src) = &init.kind {
                    if ctx.owned.contains(src) {
                        ctx.errors.push(format!("owned {src}: pointer aliased by {name}"));
                    }
                }
                init.ty = ty.clone();
                ctx.env.insert(name.clone(), ty.clone());
            }
            Stmt::Set { name, expr } => {
                check_expr(expr, ctx);
                let ty = ctx.env.get(name).cloned().unwrap_or(Ty::Unknown);
                if expr.ty != Ty::Unknown && expr.ty != ty {
                    ctx.errors.push(format!("set {name}: type mismatch"));
                }
                if let ExprKind::Var(src) = &expr.kind {
                    if ctx.owned.contains(src) {
                        ctx.errors.push(format!("owned {src}: pointer stored in {name}"));
                    }
                }
                expr.ty = ty;
            }
            Stmt::If { cond, then, els } => {
                check_expr(cond, ctx);
                check_stmts(then, ctx);
                check_stmts(els, ctx);
            }
            Stmt::For { name, start, end, step, body } => {
                check_expr(start, ctx);
                check_expr(end, ctx);
                check_expr(step, ctx);
                ctx.env.insert(name.clone(), Ty::int(64, true));
                check_stmts(body, ctx);
            }
            Stmt::While { cond, body } => {
                check_expr(cond, ctx);
                check_stmts(body, ctx);
            }
            Stmt::Store { ptr, idx, value, len } => {
                if ctx.effects != Effect::Io {
                    ctx.errors.push(format!(
                        "effect {}: store in {} function",
                        ctx.effects.as_str(),
                        ctx.effects.as_str()
                    ));
                }
                if let ExprKind::Var(p) = &ptr.kind {
                    if ctx.owned.contains(p) {
                        ctx.errors.push(format!("owned {p}: pointer stored through"));
                    }
                }
                check_expr(ptr, ctx);
                check_expr(idx, ctx);
                check_expr(value, ctx);
                if let Some(l) = len {
                    check_expr(l, ctx);
                } else {
                    ctx.obligations += 1;
                }
            }
            Stmt::Ret(expr) => {
                if let Some(e) = expr {
                    check_expr(e, ctx);
                    if e.ty != Ty::Unknown && e.ty != ctx.rets {
                        ctx.errors.push("return type mismatch".into());
                    }
                    e.ty = ctx.rets.clone();
                }
            }
            Stmt::Expr(e) => check_expr(e, ctx),
        }
    }
}

fn check_expr(expr: &mut Expr, ctx: &mut CheckCtx<'_>) {
    match &mut expr.kind {
        ExprKind::Var(name) => {
            if let Some(ty) = ctx.env.get(name) {
                expr.ty = ty.clone();
            } else {
                // An undeclared identifier might be an extern function used as a call target.
                ctx.errors.push(format!("unknown variable {name}"));
            }
        }
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) => {}
        ExprKind::Bin(_, checked, lhs, rhs) => {
            check_expr(lhs, ctx);
            check_expr(rhs, ctx);
            if lhs.ty == Ty::Unknown {
                lhs.ty = rhs.ty.clone();
            }
            if rhs.ty == Ty::Unknown {
                rhs.ty = lhs.ty.clone();
            }
            if lhs.ty != rhs.ty {
                ctx.errors.push("binary operand type mismatch".into());
            }
            expr.ty = lhs.ty.clone();
            if !*checked {
                ctx.obligations += 1;
            }
        }
        ExprKind::Cmp(_, lhs, rhs) => {
            check_expr(lhs, ctx);
            check_expr(rhs, ctx);
            expr.ty = Ty::Bool;
        }
        ExprKind::Cast(ty, e) => {
            check_expr(e, ctx);
            expr.ty = ty.clone();
        }
        ExprKind::Load { elem, ptr, idx, len } => {
            check_expr(ptr, ctx);
            check_expr(idx, ctx);
            if let Some(l) = len {
                check_expr(l, ctx);
            } else {
                ctx.obligations += 1;
            }
            expr.ty = elem.clone();
        }
        ExprKind::Call(name, args) => {
            for a in args {
                check_expr(a, ctx);
                if let ExprKind::Var(p) = &a.kind {
                    if ctx.owned.contains(p) && !ctx.consumed.insert(p.clone()) {
                        ctx.errors.push(format!("owned {p}: pointer consumed twice"));
                    }
                }
            }
            if let Some(callee) = ctx.callee_effects.get(name) {
                if ctx.effects == Effect::Pure && *callee != Effect::Pure {
                    ctx.errors.push(format!("effect pure: calls {name} ({})", callee.as_str()));
                }
                if ctx.effects == Effect::Readonly && *callee == Effect::Io {
                    ctx.errors.push(format!("effect readonly: calls io function {name}"));
                }
            }
            if let Some(ext) = ctx.program.externs.iter().find(|e| e.name == *name) {
                expr.ty = ext.ret.clone();
            } else if let Some(f) = ctx.program.functions.iter().find(|f| f.name == *name) {
                expr.ty = f.ret.clone();
            } else {
                ctx.errors.push(format!("unknown function {name}"));
            }
        }
    }
}

// ---- canonical text rendering -------------------------------------------

pub fn to_sexps(program: &Program) -> Vec<Sexp> {
    let mut items = vec![Sexp::Atom("module".into())];
    for l in &program.layouts {
        let mut fields = Vec::new();
        for f in &l.fields {
            fields.push(Sexp::List(vec![
                Sexp::Atom(f.name.clone()),
                ty_sexp(&f.ty),
                Sexp::Atom(f.offset.to_string()),
            ]));
        }
        items.push(Sexp::List(vec![
            Sexp::Atom("struct".into()),
            Sexp::Atom(l.name.clone()),
            Sexp::List(fields),
            Sexp::Atom("size".into()),
            Sexp::Atom(l.size.to_string()),
            Sexp::Atom("align".into()),
            Sexp::Atom(l.align.to_string()),
        ]));
    }
    for e in &program.externs {
        items.push(Sexp::List(vec![
            Sexp::Atom("extern".into()),
            Sexp::Atom(e.name.clone()),
            Sexp::List(e.args.iter().map(ty_sexp).collect()),
            ty_sexp(&e.ret),
        ]));
    }
    for f in &program.functions {
        let mut params = Vec::new();
        for (name, ty) in &f.params {
            params.push(Sexp::List(vec![Sexp::Atom(name.clone()), ty_sexp(ty)]));
        }
        let mut decls = vec![Sexp::List(vec![
            Sexp::Atom("effects".into()),
            Sexp::Atom(f.effects.as_str().into()),
        ])];
        if !f.owned.is_empty() {
            decls.push(Sexp::List(
                std::iter::once(Sexp::Atom("owned".into()))
                    .chain(f.owned.iter().map(|n| Sexp::Atom(n.clone())))
                    .collect(),
            ));
        }
        if !f.bounds.is_empty() {
            decls.push(Sexp::List(
                std::iter::once(Sexp::Atom("bounds".into()))
                    .chain(f.bounds.iter().map(|(n, b)| Sexp::List(vec![
                        Sexp::Atom(n.clone()),
                        Sexp::Atom(match b {
                            Bound::Const(v) => v.to_string(),
                            Bound::Var(v) => v.clone(),
                        }),
                    ])))
                    .collect(),
            ));
        }
        if f.schedule.unroll.is_some()
            || f.schedule.vectorize.is_some()
            || f.schedule.scan.is_some()
            || f.schedule.fast_math
        {
            let mut facts = vec![Sexp::Atom("schedule".into())];
            if let Some(n) = f.schedule.unroll {
                facts.push(Sexp::List(vec![Sexp::Atom("unroll".into()), Sexp::Atom(n.to_string())]));
            }
            if let Some(n) = f.schedule.vectorize {
                facts.push(Sexp::List(vec![Sexp::Atom("vectorize".into()), Sexp::Atom(n.to_string())]));
            }
            if let Some(n) = f.schedule.scan {
                facts.push(Sexp::List(vec![Sexp::Atom("scan".into()), Sexp::Atom(n.to_string())]));
            }
            if f.schedule.fast_math {
                facts.push(Sexp::List(vec![Sexp::Atom("fastmath".into())]));
            }
            decls.push(Sexp::List(facts));
        }
        decls.push(Sexp::List(f.body.iter().map(stmt_sexp).collect()));
        let mut fn_item = vec![
            Sexp::Atom("fn".into()),
            Sexp::Atom(f.name.clone()),
            Sexp::List(params),
            ty_sexp(&f.ret),
        ];
        fn_item.extend(decls);
        items.push(Sexp::List(fn_item));
    }
    vec![Sexp::List(items)]
}

fn ty_sexp(ty: &Ty) -> Sexp {
    match ty {
        Ty::Unit => Sexp::Atom("unit".into()),
        Ty::Bool => Sexp::Atom("bool".into()),
        Ty::Int { bits, signed } => Sexp::Atom(format!("{}{}", if *signed { "i" } else { "u" }, bits)),
        Ty::Float { bits } => Sexp::Atom(format!("f{bits}")),
        Ty::Ptr { inner, alias } => Sexp::List(vec![
            Sexp::Atom("ptr".into()),
            ty_sexp(inner),
            Sexp::Atom(if *alias == Alias::Noalias { "noalias" } else { "mayalias" }.into()),
        ]),
        Ty::Array { inner, len, stride, align } => {
            let mut v = vec![
                Sexp::Atom("array".into()),
                ty_sexp(inner),
                Sexp::Atom(len.to_string()),
            ];
            if *stride != inner.size() {
                v.push(Sexp::List(vec![Sexp::Atom("stride".into()), Sexp::Atom(stride.to_string())]));
            }
            if *align != inner.align() {
                v.push(Sexp::List(vec![Sexp::Atom("align".into()), Sexp::Atom(align.to_string())]));
            }
            Sexp::List(v)
        }
        Ty::Struct(name) => Sexp::List(vec![Sexp::Atom("structref".into()), Sexp::Atom(name.clone())]),
        Ty::Unknown => Sexp::Atom("unknown".into()),
    }
}

fn expr_sexp(e: &Expr) -> Sexp {
    match &e.kind {
        ExprKind::Int(v) => Sexp::Atom(format!("(i{} {v})", e.ty.size() * 8)),
        ExprKind::Float(v) => Sexp::Atom(format!("(f{} {v})", e.ty.size() * 8)),
        ExprKind::Bool(v) => Sexp::Atom(v.to_string()),
        ExprKind::Var(n) => Sexp::Atom(n.clone()),
        ExprKind::Bin(op, checked, a, b) => {
            let name = match (op, checked) {
                (BinOp::Add, true) => "add",
                (BinOp::Add, false) => "uadd",
                (BinOp::Sub, true) => "sub",
                (BinOp::Sub, false) => "usub",
                (BinOp::Mul, true) => "mul",
                (BinOp::Mul, false) => "umul",
                (BinOp::Div, true) => "div",
                (BinOp::Div, false) => "udiv",
                (BinOp::Rem, true) => "rem",
                (BinOp::Rem, false) => "urem",
                (BinOp::FAdd, _) => "fadd",
                (BinOp::FSub, _) => "fsub",
                (BinOp::FMul, _) => "fmul",
                (BinOp::FDiv, _) => "fdiv",
                (BinOp::And, _) => "and",
                (BinOp::Or, _) => "or",
                (BinOp::Xor, _) => "xor",
                (BinOp::Shl, true) => "shl",
                (BinOp::Shl, false) => "ushl",
                (BinOp::Shr, true) => "shr",
                (BinOp::Shr, false) => "ushr",
            };
            Sexp::List(vec![
                Sexp::Atom(name.into()),
                expr_sexp(a),
                expr_sexp(b),
            ])
        }
        ExprKind::Cmp(op, a, b) => {
            let name = match op {
                CmpOp::Lt => "lt",
                CmpOp::Le => "le",
                CmpOp::Gt => "gt",
                CmpOp::Ge => "ge",
                CmpOp::Eq => "eq",
                CmpOp::Ne => "ne",
                CmpOp::FLt => "flt",
                CmpOp::FLe => "fle",
                CmpOp::FGt => "fgt",
                CmpOp::FGe => "fge",
                CmpOp::FEq => "feq",
                CmpOp::FNe => "fne",
            };
            Sexp::List(vec![
                Sexp::Atom(name.into()),
                expr_sexp(a),
                expr_sexp(b),
            ])
        }
        ExprKind::Cast(ty, e) => Sexp::List(vec![
            Sexp::Atom("cast".into()),
            ty_sexp(ty),
            expr_sexp(e),
        ]),
        ExprKind::Load { elem, ptr, idx, len } => {
            let mut v = vec![
                Sexp::Atom(if len.is_some() { "cload" } else { "load" }.into()),
                ty_sexp(elem),
                expr_sexp(ptr),
                expr_sexp(idx),
            ];
            if let Some(l) = len {
                v.push(expr_sexp(l));
            }
            Sexp::List(v)
        }
        ExprKind::Call(name, args) => {
            let mut v = vec![Sexp::Atom("call".into()), Sexp::Atom(name.clone())];
            v.extend(args.iter().map(expr_sexp));
            Sexp::List(v)
        }
    }
}

fn stmt_sexp(s: &Stmt) -> Sexp {
    match s {
        Stmt::Var { name, ty, init } => Sexp::List(vec![
            Sexp::Atom("var".into()),
            Sexp::Atom(name.clone()),
            ty_sexp(ty),
            expr_sexp(init),
        ]),
        Stmt::Set { name, expr } => Sexp::List(vec![
            Sexp::Atom("set".into()),
            Sexp::Atom(name.clone()),
            expr_sexp(expr),
        ]),
        Stmt::If { cond, then, els } => Sexp::List(vec![
            Sexp::Atom("if".into()),
            expr_sexp(cond),
            Sexp::List(then.iter().map(stmt_sexp).collect()),
            Sexp::List(els.iter().map(stmt_sexp).collect()),
        ]),
        Stmt::For { name, start, end, step, body } => Sexp::List(vec![
            Sexp::Atom("for".into()),
            Sexp::Atom(name.clone()),
            Sexp::Atom("i64".into()),
            expr_sexp(start),
            expr_sexp(end),
            expr_sexp(step),
            Sexp::List(body.iter().map(stmt_sexp).collect()),
        ]),
        Stmt::While { cond, body } => Sexp::List(vec![
            Sexp::Atom("while".into()),
            expr_sexp(cond),
            Sexp::List(body.iter().map(stmt_sexp).collect()),
        ]),
        Stmt::Store { ptr, idx, value, len } => {
            let mut v = vec![
                Sexp::Atom(if len.is_some() { "cstore" } else { "store" }.into()),
                expr_sexp(ptr),
                expr_sexp(idx),
                expr_sexp(value),
            ];
            if let Some(l) = len {
                v.push(expr_sexp(l));
            }
            Sexp::List(v)
        }
        Stmt::Ret(e) => match e {
            Some(e) => Sexp::List(vec![Sexp::Atom("ret".into()), expr_sexp(e)]),
            None => Sexp::List(vec![Sexp::Atom("ret".into())]),
        },
        Stmt::Expr(e) => expr_sexp(e),
    }
}
