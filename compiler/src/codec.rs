//! Versioned, deterministic binary encoding of KIR.

use crate::ir::*;

const MAGIC: &[u8; 4] = b"KXIR";
const VERSION: u16 = 4;

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i128(&mut self, v: i128) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.extend_from_slice(s.as_bytes());
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err("unexpected end of KXIR".into());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i128(&mut self) -> Result<i128, String> {
        Ok(i128::from_le_bytes(self.take(16)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(u64::from_le_bytes(
            self.take(8)?.try_into().unwrap(),
        )))
    }
    fn str(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "invalid UTF-8".into())
    }
}

fn ty_tag(ty: &Ty) -> u8 {
    match ty {
        Ty::Unknown => 0,
        Ty::Unit => 1,
        Ty::Bool => 2,
        Ty::Int { .. } => 3,
        Ty::Float { .. } => 4,
        Ty::Ptr { .. } => 5,
        Ty::Array { .. } => 6,
        Ty::Struct(_) => 7,
    }
}

fn write_ty(w: &mut Writer, ty: &Ty) {
    w.u8(ty_tag(ty));
    match ty {
        Ty::Int { bits, signed } => {
            w.u8(*bits);
            w.u8(*signed as u8);
        }
        Ty::Float { bits } => w.u8(*bits),
        Ty::Ptr { inner, alias } => {
            write_ty(w, inner);
            w.u8((*alias == Alias::Noalias) as u8);
        }
        Ty::Array { inner, len, stride, align } => {
            write_ty(w, inner);
            w.u64(*len as u64);
            w.u64(*stride as u64);
            w.u64(*align as u64);
        }
        Ty::Struct(name) => w.str(name),
        _ => {}
    }
}

fn read_ty(r: &mut Reader) -> Result<Ty, String> {
    Ok(match r.u8()? {
        0 => Ty::Unknown,
        1 => Ty::Unit,
        2 => Ty::Bool,
        3 => Ty::Int {
            bits: r.u8()?,
            signed: r.u8()? != 0,
        },
        4 => Ty::Float { bits: r.u8()? },
        5 => {
            let inner = Box::new(read_ty(r)?);
            let alias = if r.u8()? == 1 {
                Alias::Noalias
            } else {
                Alias::Mayalias
            };
            Ty::Ptr { inner, alias }
        }
        6 => Ty::Array {
            inner: Box::new(read_ty(r)?),
            len: r.u64()? as usize,
            stride: r.u64()? as usize,
            align: r.u64()? as usize,
        },
        7 => Ty::Struct(r.str()?),
        _ => return Err("bad type tag".into()),
    })
}

fn bin_tag(op: BinOp) -> u8 {
    match op {
        BinOp::Add => 0,
        BinOp::Sub => 1,
        BinOp::Mul => 2,
        BinOp::Div => 3,
        BinOp::Rem => 4,
        BinOp::FAdd => 5,
        BinOp::FSub => 6,
        BinOp::FMul => 7,
        BinOp::FDiv => 8,
        BinOp::And => 9,
        BinOp::Or => 10,
        BinOp::Xor => 11,
        BinOp::Shl => 12,
        BinOp::Shr => 13,
    }
}

fn read_bin(t: u8) -> Result<BinOp, String> {
    Ok(match t {
        0 => BinOp::Add,
        1 => BinOp::Sub,
        2 => BinOp::Mul,
        3 => BinOp::Div,
        4 => BinOp::Rem,
        5 => BinOp::FAdd,
        6 => BinOp::FSub,
        7 => BinOp::FMul,
        8 => BinOp::FDiv,
        9 => BinOp::And,
        10 => BinOp::Or,
        11 => BinOp::Xor,
        12 => BinOp::Shl,
        13 => BinOp::Shr,
        _ => return Err("bad bin op".into()),
    })
}

fn cmp_tag(op: CmpOp) -> u8 {
    match op {
        CmpOp::Lt => 0,
        CmpOp::Le => 1,
        CmpOp::Gt => 2,
        CmpOp::Ge => 3,
        CmpOp::Eq => 4,
        CmpOp::Ne => 5,
        CmpOp::FLt => 6,
        CmpOp::FLe => 7,
        CmpOp::FGt => 8,
        CmpOp::FGe => 9,
        CmpOp::FEq => 10,
        CmpOp::FNe => 11,
    }
}

fn read_cmp(t: u8) -> Result<CmpOp, String> {
    Ok(match t {
        0 => CmpOp::Lt,
        1 => CmpOp::Le,
        2 => CmpOp::Gt,
        3 => CmpOp::Ge,
        4 => CmpOp::Eq,
        5 => CmpOp::Ne,
        6 => CmpOp::FLt,
        7 => CmpOp::FLe,
        8 => CmpOp::FGt,
        9 => CmpOp::FGe,
        10 => CmpOp::FEq,
        11 => CmpOp::FNe,
        _ => return Err("bad cmp op".into()),
    })
}

fn write_expr(w: &mut Writer, e: &Expr) {
    match &e.kind {
        ExprKind::Int(v) => {
            w.u8(0);
            w.i128(*v);
        }
        ExprKind::Float(v) => {
            w.u8(1);
            w.f64(*v);
        }
        ExprKind::Bool(v) => {
            w.u8(2);
            w.u8(*v as u8);
        }
        ExprKind::Var(n) => {
            w.u8(3);
            w.str(n);
        }
        ExprKind::Bin(op, checked, a, b) => {
            w.u8(4);
            w.u8(bin_tag(*op));
            w.u8(*checked as u8);
            write_expr(w, a);
            write_expr(w, b);
        }
        ExprKind::Cmp(op, a, b) => {
            w.u8(5);
            w.u8(cmp_tag(*op));
            write_expr(w, a);
            write_expr(w, b);
        }
        ExprKind::Cast(ty, e) => {
            w.u8(6);
            write_ty(w, ty);
            write_expr(w, e);
        }
        ExprKind::Load { elem, ptr, idx, len } => {
            w.u8(7);
            write_ty(w, elem);
            write_expr(w, ptr);
            write_expr(w, idx);
            w.u8(len.is_some() as u8);
            if let Some(l) = len {
                write_expr(w, l);
            }
        }
        ExprKind::Call(name, args) => {
            w.u8(8);
            w.str(name);
            w.u64(args.len() as u64);
            for a in args {
                write_expr(w, a);
            }
        }
    }
    write_ty(w, &e.ty);
}

fn read_expr(r: &mut Reader) -> Result<Expr, String> {
    let tag = r.u8()?;
    let kind = match tag {
        0 => ExprKind::Int(r.i128()?),
        1 => ExprKind::Float(r.f64()?),
        2 => ExprKind::Bool(r.u8()? != 0),
        3 => ExprKind::Var(r.str()?),
        4 => {
            let op = read_bin(r.u8()?)?;
            let checked = r.u8()? != 0;
            let a = Box::new(read_expr(r)?);
            let b = Box::new(read_expr(r)?);
            ExprKind::Bin(op, checked, a, b)
        }
        5 => {
            let op = read_cmp(r.u8()?)?;
            ExprKind::Cmp(
                op,
                Box::new(read_expr(r)?),
                Box::new(read_expr(r)?),
            )
        }
        6 => ExprKind::Cast(read_ty(r)?, Box::new(read_expr(r)?)),
        7 => {
            let elem = read_ty(r)?;
            let ptr = Box::new(read_expr(r)?);
            let idx = Box::new(read_expr(r)?);
            let len = if r.u8()? != 0 {
                Some(Box::new(read_expr(r)?))
            } else {
                None
            };
            ExprKind::Load { elem, ptr, idx, len }
        }
        8 => {
            let name = r.str()?;
            let n = r.u64()? as usize;
            let mut args = Vec::with_capacity(n);
            for _ in 0..n {
                args.push(read_expr(r)?);
            }
            ExprKind::Call(name, args)
        }
        _ => return Err("bad expression tag".into()),
    };
    let ty = read_ty(r)?;
    Ok(Expr { kind, ty })
}

fn write_stmts(w: &mut Writer, stmts: &[Stmt]) {
    w.u64(stmts.len() as u64);
    for s in stmts {
        match s {
            Stmt::Var { name, ty, init } => {
                w.u8(0);
                w.str(name);
                write_ty(w, ty);
                write_expr(w, init);
            }
            Stmt::Set { name, expr } => {
                w.u8(1);
                w.str(name);
                write_expr(w, expr);
            }
            Stmt::If { cond, then, els } => {
                w.u8(2);
                write_expr(w, cond);
                write_stmts(w, then);
                write_stmts(w, els);
            }
            Stmt::For { name, start, end, step, body } => {
                w.u8(3);
                w.str(name);
                write_expr(w, start);
                write_expr(w, end);
                write_expr(w, step);
                write_stmts(w, body);
            }
            Stmt::While { cond, body } => {
                w.u8(4);
                write_expr(w, cond);
                write_stmts(w, body);
            }
            Stmt::Store { ptr, idx, value, len } => {
                w.u8(5);
                write_expr(w, ptr);
                write_expr(w, idx);
                write_expr(w, value);
                w.u8(len.is_some() as u8);
                if let Some(l) = len {
                    write_expr(w, l);
                }
            }
            Stmt::Ret(e) => {
                w.u8(6);
                w.u8(e.is_some() as u8);
                if let Some(e) = e {
                    write_expr(w, e);
                }
            }
            Stmt::Expr(e) => {
                w.u8(7);
                write_expr(w, e);
            }
        }
    }
}

fn read_stmts(r: &mut Reader) -> Result<Vec<Stmt>, String> {
    let n = r.u64()? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(match r.u8()? {
            0 => Stmt::Var {
                name: r.str()?,
                ty: read_ty(r)?,
                init: read_expr(r)?,
            },
            1 => Stmt::Set {
                name: r.str()?,
                expr: read_expr(r)?,
            },
            2 => Stmt::If {
                cond: read_expr(r)?,
                then: read_stmts(r)?,
                els: read_stmts(r)?,
            },
            3 => Stmt::For {
                name: r.str()?,
                start: read_expr(r)?,
                end: read_expr(r)?,
                step: read_expr(r)?,
                body: read_stmts(r)?,
            },
            4 => Stmt::While {
                cond: read_expr(r)?,
                body: read_stmts(r)?,
            },
            5 => {
                let ptr = read_expr(r)?;
                let idx = read_expr(r)?;
                let value = read_expr(r)?;
                let len = if r.u8()? != 0 {
                    Some(read_expr(r)?)
                } else {
                    None
                };
                Stmt::Store { ptr, idx, value, len }
            }
            6 => {
                if r.u8()? != 0 {
                    Stmt::Ret(Some(read_expr(r)?))
                } else {
                    Stmt::Ret(None)
                }
            }
            7 => Stmt::Expr(read_expr(r)?),
            _ => return Err("bad statement tag".into()),
        });
    }
    Ok(out)
}

fn effect_tag(e: Effect) -> u8 {
    match e {
        Effect::Pure => 0,
        Effect::Readonly => 1,
        Effect::Io => 2,
    }
}

fn read_effect(t: u8) -> Result<Effect, String> {
    Ok(match t {
        0 => Effect::Pure,
        1 => Effect::Readonly,
        2 => Effect::Io,
        _ => return Err("bad effect tag".into()),
    })
}

fn write_bound(w: &mut Writer, b: &Bound) {
    match b {
        Bound::Const(v) => {
            w.u8(0);
            w.u64(*v as u64);
        }
        Bound::Var(v) => {
            w.u8(1);
            w.str(v);
        }
    }
}

fn read_bound(r: &mut Reader) -> Result<Bound, String> {
    Ok(match r.u8()? {
        0 => Bound::Const(r.u64()? as usize),
        1 => Bound::Var(r.str()?),
        _ => return Err("bad bound tag".into()),
    })
}

pub fn encode(program: &Program) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.0.extend_from_slice(MAGIC);
    w.u16(VERSION);
    w.u64(program.layouts.len() as u64);
    for l in &program.layouts {
        w.str(&l.name);
        w.u64(l.fields.len() as u64);
        for f in &l.fields {
            w.str(&f.name);
            write_ty(&mut w, &f.ty);
            w.u64(f.offset as u64);
        }
        w.u64(l.size as u64);
        w.u64(l.align as u64);
    }
    w.u64(program.externs.len() as u64);
    for e in &program.externs {
        w.str(&e.name);
        w.u64(e.args.len() as u64);
        for t in &e.args {
            write_ty(&mut w, t);
        }
        write_ty(&mut w, &e.ret);
    }
    w.u64(program.functions.len() as u64);
    for f in &program.functions {
        w.str(&f.name);
        w.u64(f.params.len() as u64);
        for (n, t) in &f.params {
            w.str(n);
            write_ty(&mut w, t);
        }
        write_ty(&mut w, &f.ret);
        w.u8(effect_tag(f.effects));
        w.u64(f.owned.len() as u64);
        for n in &f.owned {
            w.str(n);
        }
        w.u64(f.bounds.len() as u64);
        for (n, b) in &f.bounds {
            w.str(n);
            write_bound(&mut w, b);
        }
        w.u64(f.schedule.unroll.unwrap_or(0) as u64);
        w.u64(f.schedule.vectorize.unwrap_or(0) as u64);
        w.u64(f.schedule.scan.unwrap_or(0) as u64);
        w.u8(f.schedule.fast_math as u8);
        w.u64(f.obligations as u64);
        write_stmts(&mut w, &f.body);
    }
    w.0
}

pub fn decode(bytes: &[u8]) -> Result<Program, String> {
    let mut r = Reader { data: bytes, pos: 0 };
    if r.take(4)? != MAGIC {
        return Err("bad KXIR magic".into());
    }
    if r.u16()? != VERSION {
        return Err("unsupported KXIR version".into());
    }
    let mut layouts = Vec::new();
    for _ in 0..r.u64()? {
        let name = r.str()?;
        let mut fields = Vec::new();
        for _ in 0..r.u64()? {
            fields.push(Field {
                name: r.str()?,
                ty: read_ty(&mut r)?,
                offset: r.u64()? as usize,
            });
        }
        layouts.push(Layout {
            name,
            fields,
            size: r.u64()? as usize,
            align: r.u64()? as usize,
        });
    }
    let mut externs = Vec::new();
    for _ in 0..r.u64()? {
        let name = r.str()?;
        let mut args = Vec::new();
        for _ in 0..r.u64()? {
            args.push(read_ty(&mut r)?);
        }
        externs.push(Extern {
            name,
            args,
            ret: read_ty(&mut r)?,
        });
    }
    let mut functions = Vec::new();
    for _ in 0..r.u64()? {
        let name = r.str()?;
        let mut params = Vec::new();
        for _ in 0..r.u64()? {
            params.push((r.str()?, read_ty(&mut r)?));
        }
        let ret = read_ty(&mut r)?;
        let effects = read_effect(r.u8()?)?;
        let mut owned = Vec::new();
        for _ in 0..r.u64()? {
            owned.push(r.str()?);
        }
        let mut bounds = Vec::new();
        for _ in 0..r.u64()? {
            bounds.push((r.str()?, read_bound(&mut r)?));
        }
        let unroll = r.u64()? as u32;
        let vectorize = r.u64()? as u32;
        let scan = r.u64()? as u32;
        let schedule = Schedule {
            unroll: if unroll == 0 { None } else { Some(unroll) },
            vectorize: if vectorize == 0 { None } else { Some(vectorize) },
            scan: if scan == 0 { None } else { Some(scan) },
            fast_math: r.u8()? != 0,
        };
        let obligations = r.u64()? as usize;
        let body = read_stmts(&mut r)?;
        functions.push(Function {
            name,
            params,
            ret,
            body,
            effects,
            owned,
            bounds,
            schedule,
            obligations,
        });
    }
    if r.pos != r.data.len() {
        return Err("trailing bytes in KXIR".into());
    }
    Ok(Program {
        layouts,
        externs,
        functions,
    })
}
