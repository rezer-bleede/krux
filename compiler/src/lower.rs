//! KIR -> MLIR lowering via melior.

use crate::{ir::*, opt};
use melior::{
    Context,
    dialect::{DialectRegistry, arith, cf, func, llvm, scf},
    ir::{
        Block, Identifier, Location, Module, Operation, Region, Type, Value,
        attribute::{
            Attribute, FlatSymbolRefAttribute, FloatAttribute, IntegerAttribute, StringAttribute,
            TypeAttribute,
        },
        operation::OperationBuilder,
        r#type::{FunctionType, IntegerType},
    },
    utility::register_all_dialects,
};
use std::collections::{HashMap, HashSet};

pub struct Lowering<'c> {
    ctx: &'c Context,
    loc: Location<'c>,
    program: &'c Program,
    module: Module<'c>,
    vectorize: Option<u32>,
    scan: Option<u32>,
    fast_math: bool,
}

pub fn lower_to_mlir(program: &Program) -> Result<String, String> {
    let mut optimized = program.clone();
    opt::optimize(&mut optimized);
    let program = &optimized;
    let registry = DialectRegistry::new();
    register_all_dialects(&registry);
    let context = Context::new();
    context.append_dialect_registry(&registry);
    context.load_all_available_dialects();
    let loc = Location::unknown(&context);
    let mut lowering = Lowering {
        ctx: &context,
        loc,
        program,
        module: Module::new(loc),
        vectorize: None,
        scan: None,
        fast_math: false,
    };
    for f in &program.functions {
        lowering.function(f)?;
    }
    if !lowering.module.as_operation().verify() {
        return Err("generated MLIR failed verification".into());
    }
    Ok(lowering.module.as_operation().to_string())
}

impl<'c> Lowering<'c> {
    fn ty(&self, ty: &Ty) -> Type<'c> {
        match ty {
            Ty::Bool => IntegerType::new(self.ctx, 1).into(),
            Ty::Int { bits, .. } => IntegerType::new(self.ctx, *bits as u32).into(),
            Ty::Float { bits: 32 } => Type::parse(self.ctx, "f32").unwrap(),
            Ty::Float { bits: 64 } => Type::parse(self.ctx, "f64").unwrap(),
            Ty::Float { .. } => Type::parse(self.ctx, "f16").unwrap(),
            Ty::Ptr { .. } => llvm::r#type::opaque_pointer(self.ctx),
            Ty::Array { inner, len, .. } => llvm::r#type::array(self.ty(inner), *len as u32),
            Ty::Struct(name) => {
                let layout = self.program.layouts.iter().find(|l| l.name == *name).unwrap();
                let mut fields = Vec::new();
                let mut end = 0usize;
                for f in &layout.fields {
                    if f.offset > end {
                        fields.push(llvm::r#type::array(
                            IntegerType::new(self.ctx, 8).into(),
                            (f.offset - end) as u32,
                        ));
                    }
                    fields.push(self.ty(&f.ty));
                    end = f.offset + f.ty.size();
                }
                if end < layout.size {
                    fields.push(llvm::r#type::array(
                        IntegerType::new(self.ctx, 8).into(),
                        (layout.size - end) as u32,
                    ));
                }
                llvm::r#type::r#struct(self.ctx, &fields, true)
            }
            Ty::Unit | Ty::Unknown => llvm::r#type::void(self.ctx),
        }
    }

    fn index_ty(&self) -> Type<'c> {
        Type::index(self.ctx)
    }

    fn access_align(&self, ptr: &Expr, elem: &Ty) -> usize {
        match &ptr.ty {
            Ty::Ptr { inner, .. } => match &**inner {
                Ty::Array { align, .. } => *align,
                _ => elem.align(),
            },
            _ => elem.align(),
        }
    }

    fn constant<'s, 'b>(&'s self, block: &'b Block<'c>, ty: &Ty, v: i128) -> Value<'c, 'b> {
        let t = self.ty(ty);
        let op = arith::constant(
            self.ctx,
            IntegerAttribute::new(v as i64, t).into(),
            self.loc,
        );
        block.append_operation(op).result(0).unwrap().into()
    }

    fn fconstant<'s, 'b>(&'s self, block: &'b Block<'c>, ty: &Ty, v: f64) -> Value<'c, 'b> {
        let t = self.ty(ty);
        let op = arith::constant(self.ctx, FloatAttribute::new(self.ctx, v, t).into(), self.loc);
        block.append_operation(op).result(0).unwrap().into()
    }

    fn assert(&self, block: &Block<'c>, cond: Value<'c, '_>, msg: &str) {
        block.append_operation(cf::assert(self.ctx, cond, msg, self.loc));
    }

    fn load_var<'a, 'b>(
        &self,
        block: &'b Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        name: &str,
        ty: &Ty,
    ) -> Value<'c, 'b> {
        let ptr = env[name];
        let opts = llvm::LoadStoreOptions::new().align(Some(IntegerAttribute::new(
            ty.align() as i64,
            IntegerType::new(self.ctx, 64).into(),
        )));
        block
            .append_operation(llvm::load(self.ctx, ptr, self.ty(ty), self.loc, opts))
            .result(0)
            .unwrap()
            .into()
    }

    fn store_var<'a>(
        &self,
        block: &Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        name: &str,
        value: Value<'c, '_>,
        ty: &Ty,
    ) {
        let ptr = env[name];
        let opts = llvm::LoadStoreOptions::new().align(Some(IntegerAttribute::new(
            ty.align() as i64,
            IntegerType::new(self.ctx, 64).into(),
        )));
        block.append_operation(llvm::store(self.ctx, value, ptr, self.loc, opts));
    }

    fn function(&mut self, f: &Function) -> Result<(), String> {
        self.vectorize = f.schedule.vectorize;
        self.scan = f.schedule.scan;
        self.fast_math = f.schedule.fast_math;
        let mut param_types = Vec::new();
        for (_, ty) in &f.params {
            param_types.push(self.ty(ty));
        }
        let result_ty = self.ty(&f.ret);
        let fn_type = if f.ret == Ty::Unit {
            FunctionType::new(self.ctx, &param_types, &[]).into()
        } else {
            FunctionType::new(self.ctx, &param_types, &[result_ty]).into()
        };

        // Hoist every local into an alloca in the entry block so nested regions can share one env.
        let mut locals: Vec<(String, Ty)> = Vec::new();
        let mut seen = HashSet::new();
        collect_locals(&f.body, &mut locals, &mut seen);
        for (name, ty) in &f.params {
            if seen.insert(name.clone()) {
                locals.push((name.clone(), ty.clone()));
            }
        }

        let block = Block::new(
            &param_types
                .iter()
                .map(|t| (*t, self.loc))
                .collect::<Vec<_>>(),
        );
        let mut env: HashMap<String, Value<'c, '_>> = HashMap::new();

        let one = self.constant(&block, &Ty::int(64, true), 1);
        for (name, ty) in &locals {
            let elem = self.ty(ty);
            if matches!(ty, Ty::Unit) {
                continue;
            }
            let opts = llvm::AllocaOptions::new()
                .elem_type(Some(TypeAttribute::new(elem)))
                .align(Some(IntegerAttribute::new(
                    ty.align() as i64,
                    IntegerType::new(self.ctx, 64).into(),
                )));
            let ptr: Value<'c, '_> = block
                .append_operation(llvm::alloca(self.ctx, one, llvm::r#type::opaque_pointer(self.ctx), self.loc, opts))
                .result(0)
                .unwrap()
                .into();
            env.insert(name.clone(), ptr);
        }
        for (i, (name, ty)) in f.params.iter().enumerate() {
            let arg: Value<'c, '_> = block.argument(i).unwrap().into();
            self.store_var(&block, &env, name, arg, ty);
        }

        self.stmts(&block, &env, &f.body);

        let mut region = Region::new();
        region.append_block(block);
        // Declared noalias facts become LLVM argument attributes so backend alias
        // analysis can use them. mayalias parameters get an empty dictionary.
        let mut fn_attrs: Vec<(Identifier, Attribute)> = Vec::new();
        if f.params.iter().any(|(_, ty)| matches!(ty, Ty::Ptr { alias: Alias::Noalias, .. })) {
            let entries: Vec<&str> = f
                .params
                .iter()
                .map(|(_, ty)| {
                    if matches!(ty, Ty::Ptr { alias: Alias::Noalias, .. }) {
                        "{llvm.noalias}"
                    } else {
                        "{}"
                    }
                })
                .collect();
            let arg_attrs = Attribute::parse(self.ctx, &format!("[{}]", entries.join(", ")))
                .expect("valid arg_attrs");
            fn_attrs.push((Identifier::new(self.ctx, "arg_attrs"), arg_attrs));
        }
        self.module.body().append_operation(func::func(
            self.ctx,
            StringAttribute::new(self.ctx, &f.name),
            TypeAttribute::new(fn_type),
            region,
            &fn_attrs,
            self.loc,
        ));
        Ok(())
    }

    fn stmts<'a>(
        &self,
        block: &Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        stmts: &[Stmt],
    ) {
        for stmt in stmts {
            match stmt {
                Stmt::Var { name, ty, init } => {
                    let v = self.expr(block, env, init);
                    self.store_var(block, env, name, v, ty);
                }
                Stmt::Set { name, expr } => {
                    let v = self.expr(block, env, expr);
                    let ty = expr.ty.clone();
                    self.store_var(block, env, name, v, &ty);
                }
                Stmt::If { cond, then, els } => {
                    let c = self.expr(block, env, cond);
                    let then_region = self.region(env, then, &[]);
                    let else_region = self.region(env, els, &[]);
                    block.append_operation(scf::r#if(c, &[], then_region, else_region, self.loc));
                }
                Stmt::For { name, start, end, step, body } => {
                    if let Some(n) = self.scan {
                        if n >= 2
                            && n.is_power_of_two()
                            && matches!(start.kind, ExprKind::Int(0))
                            && matches!(step.kind, ExprKind::Int(1))
                        {
                            if let Some((acc, px, po)) = scan_reduction(body, name) {
                                self.scan_for(block, env, name, start, end, body, n, acc, px, po);
                                continue;
                            }
                        }
                    }
                    if matches!(step.kind, ExprKind::Int(1)) {
                        if let Some((bv, bi, ptr)) = argmax_reduction(body, name) {
                            self.argmax_for(block, env, name, start, end, body, bv, bi, ptr);
                            continue;
                        }
                    }
                    if let Some(n) = self.vectorize {
                        if matches!(start.kind, ExprKind::Int(0))
                            && matches!(step.kind, ExprKind::Int(1))
                        {
                            if let Some((acc, pa, pb)) = vector_reduction(body, name) {
                                self.vector_for(block, env, name, start, end, body, n, &acc, pa, pb);
                                continue;
                            }
                        }
                    }
                    let i64ty = Ty::int(64, true);
                    let s = self.expr(block, env, start);
                    let e = self.expr(block, env, end);
                    let st = self.expr(block, env, step);
                    let cast = |v: Value<'c, '_>| -> Value<'c, '_> {
                        // The loop bounds are i64; scf.for needs index.
                        let op = OperationBuilder::new("arith.index_cast", self.loc)
                            .add_operands(&[v])
                            .add_results(&[self.index_ty()])
                            .build()
                            .expect("index_cast");
                        block.append_operation(op).result(0).unwrap().into()
                    };
                    let s = cast(s);
                    let e = cast(e);
                    let st = cast(st);
                    let loop_block = Block::new(&[(self.index_ty(), self.loc)]);
                    {
                        let iv: Value<'c, '_> = loop_block.argument(0).unwrap().into();
                        let cast_op = OperationBuilder::new("arith.index_cast", self.loc)
                            .add_operands(&[iv])
                            .add_results(&[self.ty(&i64ty)])
                            .build()
                            .expect("index_cast");
                        let iv_i64: Value<'c, '_> = loop_block
                            .append_operation(cast_op)
                            .result(0)
                            .unwrap()
                            .into();
                        self.store_var(&loop_block, env, name, iv_i64, &i64ty);
                        self.stmts(&loop_block, env, body);
                        loop_block.append_operation(scf::r#yield(&[], self.loc));
                    }
                    let mut region = Region::new();
                    region.append_block(loop_block);
                    block.append_operation(scf::r#for(s, e, st, region, self.loc));
                }
                Stmt::While { cond, body } => {
                    // Lower a while loop to scf.while with no carried values.
                    let before = Block::new(&[]);
                    let after = Block::new(&[]);
                    {
                        let c = self.expr(&before, env, cond);
                        before.append_operation(scf::condition(c, &[], self.loc));
                    }
                    {
                        self.stmts(&after, env, body);
                        after.append_operation(scf::r#yield(&[], self.loc));
                    }
                    let mut before_region = Region::new();
                    before_region.append_block(before);
                    let mut after_region = Region::new();
                    after_region.append_block(after);
                    block.append_operation(scf::r#while(&[], &[], before_region, after_region, self.loc));
                }
                Stmt::Store { ptr, idx, value, len } => {
                    let elem = value.ty.clone();
                    if let Some(l) = len {
                        let lv = self.expr(block, env, l);
                        let iv = self.expr(block, env, idx);
                        let cond = arith::cmpi(
                            self.ctx,
                            arith::CmpiPredicate::Ult,
                            iv,
                            lv,
                            self.loc,
                        );
                        let cond = block.append_operation(cond).result(0).unwrap().into();
                        self.assert(block, cond, "krux: out of bounds store");
                    }
                    self.do_store(block, env, ptr, idx, value, &elem);
                }
                Stmt::Ret(v) => {
                    let vals: Vec<Value<'c, '_>> = match v {
                        Some(e) => vec![self.expr(block, env, e)],
                        None => Vec::new(),
                    };
                    block.append_operation(func::r#return(&vals, self.loc));
                }
                Stmt::Expr(e) => {
                    self.expr(block, env, e);
                }
            }
        }
    }

    fn region<'a>(
        &self,
        env: &HashMap<String, Value<'c, 'a>>,
        stmts: &[Stmt],
        args: &[(Type<'c>, Location<'c>)],
    ) -> Region<'c> {
        let block = Block::new(args);
        self.stmts(&block, env, stmts);
        block.append_operation(scf::r#yield(&[], self.loc));
        let mut region = Region::new();
        region.append_block(block);
        region
    }

    fn do_store<'a>(
        &self,
        block: &Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        ptr: &Expr,
        idx: &Expr,
        value: &Expr,
        elem: &Ty,
    ) {
        let addr = self.address(block, env, ptr, idx, elem);
        let v = self.expr(block, env, value);
        let opts = llvm::LoadStoreOptions::new().align(Some(IntegerAttribute::new(
            self.access_align(ptr, elem) as i64,
            IntegerType::new(self.ctx, 64).into(),
        )));
        block.append_operation(llvm::store(self.ctx, v, addr, self.loc, opts));
    }

    fn address<'x, 'a>(
        &self,
        block: &'x Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        ptr: &Expr,
        idx: &Expr,
        elem: &Ty,
    ) -> Value<'c, 'x> {
        let base = self.expr(block, env, ptr);
        let mut iv = self.expr(block, env, idx);
        let stride = match &ptr.ty {
            Ty::Ptr { inner, .. } => match &**inner {
                Ty::Array { stride, .. } => *stride,
                _ => elem.size(),
            },
            _ => elem.size(),
        };
        if stride != elem.size() {
            // SoA/explicit-stride arrays: address as bytes at index * stride.
            if idx.ty.size() * 8 < 64 {
                let name = if matches!(idx.ty, Ty::Int { signed: true, .. }) {
                    "arith.extsi"
                } else {
                    "arith.extui"
                };
                let op = OperationBuilder::new(name, self.loc)
                    .add_operands(&[iv])
                    .add_results(&[self.ty(&Ty::int(64, true))])
                    .build()
                    .expect("index extension");
                iv = block.append_operation(op).result(0).unwrap().into();
            }
            let scale = self.constant(block, &Ty::int(64, true), stride as i128);
            let byte_offset: Value<'c, '_> = block
                .append_operation(arith::muli(iv, scale, self.loc))
                .result(0)
                .unwrap()
                .into();
            let op = llvm::get_element_ptr_dynamic::<1>(
                self.ctx,
                base,
                &[byte_offset],
                IntegerType::new(self.ctx, 8).into(),
                llvm::r#type::opaque_pointer(self.ctx),
                self.loc,
            );
            block.append_operation(op).result(0).unwrap().into()
        } else {
            let op = llvm::get_element_ptr_dynamic::<1>(
                self.ctx,
                base,
                &[iv],
                self.ty(elem),
                llvm::r#type::opaque_pointer(self.ctx),
                self.loc,
            );
            block.append_operation(op).result(0).unwrap().into()
        }
    }

    fn address_value<'x>(
        &self,
        block: &'x Block<'c>,
        base: Value<'c, '_>,
        iv: Value<'c, '_>,
        elem: &Ty,
    ) -> Value<'c, 'x> {
        let op = llvm::get_element_ptr_dynamic::<1>(
            self.ctx,
            base,
            &[iv],
            self.ty(elem),
            llvm::r#type::opaque_pointer(self.ctx),
            self.loc,
        );
        block.append_operation(op).result(0).unwrap().into()
    }

    fn index_cast<'x>(&self, block: &'x Block<'c>, value: Value<'c, '_>, to_index: bool) -> Value<'c, 'x> {
        let target = if to_index { self.index_ty() } else { self.ty(&Ty::int(64, true)) };
        let op = OperationBuilder::new("arith.index_cast", self.loc)
            .add_operands(&[value])
            .add_results(&[target])
            .build()
            .expect("index_cast");
        block.append_operation(op).result(0).unwrap().into()
    }

    fn vector_for<'a>(
        &self,
        block: &Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        name: &str,
        start: &Expr,
        end: &Expr,
        body: &[Stmt],
        n: u32,
        acc: &str,
        pa: &Expr,
        pb: &Expr,
    ) {
        let i64t = Ty::int(64, true);
        let f32t = Ty::Float { bits: 32 };
        let s = self.expr(block, env, start);
        let e = self.expr(block, env, end);
        let nv = self.constant(block, &i64t, n as i128);
        let diff: Value<'c, '_> = block
            .append_operation(arith::subi(e, s, self.loc))
            .result(0).unwrap().into();
        let trip: Value<'c, '_> = block
            .append_operation(arith::divui(diff, nv, self.loc))
            .result(0).unwrap().into();
        let zero = self.constant(block, &i64t, 0);
        let one = self.constant(block, &i64t, 1);
        let zero_idx = self.index_cast(block, zero, true);
        let one_idx = self.index_cast(block, one, true);
        let trip_idx = self.index_cast(block, trip, true);

        let vec_ty = Type::parse(self.ctx, &format!("vector<{n}xf32>")).expect("vector type");
        let align = IntegerAttribute::new((4 * n) as i64, IntegerType::new(self.ctx, 64).into());
        let load_opts = llvm::LoadStoreOptions::new().align(Some(align));

        // Without fastmath the accumulator is the intrinsic's start value, so full
        // blocks sum left-to-right exactly like the scalar loop. With a declared
        // fastmath fact, independent vector lanes break the dependency chain.
        let fast = self.fast_math;
        let vac_init: Value<'c, '_> = if fast {
            let attr = Attribute::parse(self.ctx, &format!("dense<0.0> : vector<{n}xf32>"))
                .expect("dense zero vector");
            block
                .append_operation(arith::constant(self.ctx, attr, self.loc))
                .result(0).unwrap().into()
        } else {
            zero
        };
        let mut block_args = vec![(self.index_ty(), self.loc)];
        if fast {
            block_args.push((vec_ty, self.loc));
        }
        let vb = Block::new(&block_args);
        {
            let j: Value<'c, '_> = vb.argument(0).unwrap().into();
            let j64 = self.index_cast(&vb, j, false);
            let off: Value<'c, '_> = vb
                .append_operation(arith::muli(j64, nv, self.loc))
                .result(0).unwrap().into();
            let iv: Value<'c, '_> = vb
                .append_operation(arith::addi(s, off, self.loc))
                .result(0).unwrap().into();
            self.store_var(&vb, env, name, iv, &i64t);
            let ba = self.expr(&vb, env, pa);
            let bb = self.expr(&vb, env, pb);
            let aa = self.address_value(&vb, ba, iv, &f32t);
            let ab = self.address_value(&vb, bb, iv, &f32t);
            let va: Value<'c, '_> = vb
                .append_operation(llvm::load(self.ctx, aa, vec_ty, self.loc, load_opts))
                .result(0).unwrap().into();
            let vbv: Value<'c, '_> = vb
                .append_operation(llvm::load(self.ctx, ab, vec_ty, self.loc, load_opts))
                .result(0).unwrap().into();
            let prod: Value<'c, '_> = vb
                .append_operation(OperationBuilder::new("arith.mulf", self.loc)
                    .add_operands(&[va, vbv])
                    .add_results(&[vec_ty])
                    .build().expect("vector multiply"))
                .result(0).unwrap().into();
            if fast {
                let vacc: Value<'c, '_> = vb.argument(1).unwrap().into();
                let sum: Value<'c, '_> = vb
                    .append_operation(arith::addf(vacc, prod, self.loc))
                    .result(0).unwrap().into();
                vb.append_operation(scf::r#yield(&[sum], self.loc));
            } else {
                let accv = self.load_var(&vb, env, acc, &f32t);
                let sum: Value<'c, '_> = vb
                    .append_operation(OperationBuilder::new("llvm.intr.vector.reduce.fadd", self.loc)
                        .add_operands(&[accv, prod])
                        .add_results(&[self.ty(&f32t)])
                        .build().expect("ordered vector reduction"))
                    .result(0).unwrap().into();
                self.store_var(&vb, env, acc, sum, &f32t);
                vb.append_operation(scf::r#yield(&[], self.loc));
            }
        }
        let mut vregion = Region::new();
        vregion.append_block(vb);
        if fast {
            let op = OperationBuilder::new("scf.for", self.loc)
                .add_operands(&[zero_idx, trip_idx, one_idx, vac_init])
                .add_regions([vregion])
                .add_results(&[vec_ty])
                .build().expect("scf.for with vector accumulator");
            let vacc: Value<'c, '_> = block.append_operation(op).result(0).unwrap().into();
            let kind = Attribute::parse(self.ctx, "#vector.kind<add>").expect("vector kind");
            let red: Value<'c, '_> = block
                .append_operation(OperationBuilder::new("vector.reduction", self.loc)
                    .add_operands(&[vacc])
                    .add_results(&[self.ty(&f32t)])
                    .add_attributes(&[(melior::ir::Identifier::new(self.ctx, "kind"), kind.into())])
                    .build().expect("vector reduction"))
                .result(0).unwrap().into();
            let accv = self.load_var(block, env, acc, &f32t);
            let sum: Value<'c, '_> = block
                .append_operation(arith::addf(accv, red, self.loc))
                .result(0).unwrap().into();
            self.store_var(block, env, acc, sum, &f32t);
        } else {
            block.append_operation(scf::r#for(zero_idx, trip_idx, one_idx, vregion, self.loc));
        }

        let scaled: Value<'c, '_> = block
            .append_operation(arith::muli(trip, nv, self.loc))
            .result(0).unwrap().into();
        let rem_start: Value<'c, '_> = block
            .append_operation(arith::addi(s, scaled, self.loc))
            .result(0).unwrap().into();
        let rem_start_idx = self.index_cast(block, rem_start, true);
        let end_idx = self.index_cast(block, e, true);
        let rb = Block::new(&[(self.index_ty(), self.loc)]);
        {
            let iv = self.index_cast(&rb, rb.argument(0).unwrap().into(), false);
            self.store_var(&rb, env, name, iv, &i64t);
            self.stmts(&rb, env, body);
            rb.append_operation(scf::r#yield(&[], self.loc));
        }
        let mut rregion = Region::new();
        rregion.append_block(rb);
        block.append_operation(scf::r#for(rem_start_idx, end_idx, one_idx, rregion, self.loc));
    }

    // Shift lanes right by `s`, filling from zero. Built from extract/insert
    // elements: vector.shuffle's mask is an op property in MLIR 17, which
    // melior's builder cannot set; element ops take the index as an operand.
    fn vector_shift_right<'x>(
        &self,
        block: &'x Block<'c>,
        v: Value<'c, '_>,
        zero: Value<'c, 'x>,
        s: u32,
        n: u32,
        ty: Type<'c>,
    ) -> Value<'c, 'x> {
        let f32t = Type::parse(self.ctx, "f32").unwrap();
        let mut acc = zero;
        for i in s..n {
            let src = self.constant(block, &Ty::int(32, false), (i - s) as i128);
            let dst = self.constant(block, &Ty::int(32, false), i as i128);
            let elem: Value<'c, 'x> = block
                .append_operation(OperationBuilder::new("llvm.extractelement", self.loc)
                    .add_operands(&[v, src])
                    .add_results(&[f32t])
                    .build().expect("extractelement"))
                .result(0).unwrap().into();
            acc = block
                .append_operation(OperationBuilder::new("llvm.insertelement", self.loc)
                    .add_operands(&[acc, elem, dst])
                    .add_results(&[ty])
                    .build().expect("insertelement"))
                .result(0).unwrap().into();
        }
        acc
    }

    fn vector_add<'x>(
        &self,
        block: &'x Block<'c>,
        a: Value<'c, '_>,
        b: Value<'c, '_>,
        ty: Type<'c>,
    ) -> Value<'c, 'x> {
        let op = OperationBuilder::new("arith.addf", self.loc)
            .add_operands(&[a, b])
            .add_results(&[ty])
            .build()
            .expect("vector add");
        block.append_operation(op).result(0).unwrap().into()
    }

    fn scan_for<'a>(
        &self,
        block: &Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        name: &str,
        start: &Expr,
        end: &Expr,
        body: &[Stmt],
        n: u32,
        acc: &str,
        px: &Expr,
        po: &Expr,
    ) {
        let i64t = Ty::int(64, true);
        let f32t = Ty::Float { bits: 32 };
        let s = self.expr(block, env, start);
        let e = self.expr(block, env, end);
        let nv = self.constant(block, &i64t, n as i128);
        let diff: Value<'c, '_> = block
            .append_operation(arith::subi(e, s, self.loc))
            .result(0).unwrap().into();
        let trip: Value<'c, '_> = block
            .append_operation(arith::divui(diff, nv, self.loc))
            .result(0).unwrap().into();
        let zero = self.constant(block, &i64t, 0);
        let one = self.constant(block, &i64t, 1);
        let zero_idx = self.index_cast(block, zero, true);
        let one_idx = self.index_cast(block, one, true);
        let trip_idx = self.index_cast(block, trip, true);
        let vec_ty = Type::parse(self.ctx, &format!("vector<{n}xf32>")).expect("vector type");
        let align = IntegerAttribute::new((4 * n) as i64, IntegerType::new(self.ctx, 64).into());
        let opts = llvm::LoadStoreOptions::new().align(Some(align));
        let vb = Block::new(&[(self.index_ty(), self.loc)]);
        {
            let j: Value<'c, '_> = vb.argument(0).unwrap().into();
            let j64 = self.index_cast(&vb, j, false);
            let off: Value<'c, '_> = vb.append_operation(arith::muli(j64, nv, self.loc))
                .result(0).unwrap().into();
            let iv: Value<'c, '_> = vb.append_operation(arith::addi(s, off, self.loc))
                .result(0).unwrap().into();
            self.store_var(&vb, env, name, iv, &i64t);

            let ba = self.expr(&vb, env, px);
            let bo = self.expr(&vb, env, po);
            let aa = self.address_value(&vb, ba, iv, &f32t);
            let ao = self.address_value(&vb, bo, iv, &f32t);
            let va: Value<'c, '_> = vb
                .append_operation(llvm::load(self.ctx, aa, vec_ty, self.loc, opts))
                .result(0).unwrap().into();
            let zero_vec: Value<'c, '_> = {
                let attr = Attribute::parse(self.ctx, &format!("dense<0.0> : vector<{n}xf32>"))
                    .expect("dense zero vector");
                vb.append_operation(arith::constant(self.ctx, attr, self.loc))
                    .result(0).unwrap().into()
            };
            // Hillis-Steele inclusive scan within the vector, doubling the
            // shift each round; shifted-in lanes are initial zeros.
            let mut inc = va;
            let mut shift = 1u32;
            while shift < n {
                let sh = self.vector_shift_right(&vb, inc, zero_vec, shift, n, vec_ty);
                inc = self.vector_add(&vb, inc, sh, vec_ty);
                shift *= 2;
            }
            // Exclusive scan: shift the inclusive result right by one lane.
            let excl = self.vector_shift_right(&vb, inc, zero_vec, 1, n, vec_ty);
            let carry: Value<'c, '_> = self.load_var(&vb, env, acc, &f32t);
            let carryv: Value<'c, '_> = vb
                .append_operation(OperationBuilder::new("vector.broadcast", self.loc)
                    .add_operands(&[carry])
                    .add_results(&[vec_ty])
                    .build().expect("vector broadcast"))
                .result(0).unwrap().into();
            let outv = self.vector_add(&vb, excl, carryv, vec_ty);
            vb.append_operation(llvm::store(self.ctx, outv, ao, self.loc, opts));
            let last: Value<'c, '_> = {
                let idx = self.constant(&vb, &Ty::int(32, false), (n - 1) as i128);
                vb.append_operation(OperationBuilder::new("llvm.extractelement", self.loc)
                    .add_operands(&[inc, idx])
                    .add_results(&[self.ty(&f32t)])
                    .build().expect("last lane extract"))
                    .result(0).unwrap().into()
            };
            let newcarry: Value<'c, '_> = vb.append_operation(arith::addf(carry, last, self.loc))
                .result(0).unwrap().into();
            self.store_var(&vb, env, acc, newcarry, &f32t);
            vb.append_operation(scf::r#yield(&[], self.loc));
        }
        let mut vregion = Region::new();
        vregion.append_block(vb);
        block.append_operation(scf::r#for(zero_idx, trip_idx, one_idx, vregion, self.loc));

        let scaled: Value<'c, '_> = block.append_operation(arith::muli(trip, nv, self.loc))
            .result(0).unwrap().into();
        let rem_start: Value<'c, '_> = block.append_operation(arith::addi(s, scaled, self.loc))
            .result(0).unwrap().into();
        let rem_start_idx = self.index_cast(block, rem_start, true);
        let end_idx = self.index_cast(block, e, true);
        let rb = Block::new(&[(self.index_ty(), self.loc)]);
        {
            let iv = self.index_cast(&rb, rb.argument(0).unwrap().into(), false);
            self.store_var(&rb, env, name, iv, &i64t);
            self.stmts(&rb, env, body);
            rb.append_operation(scf::r#yield(&[], self.loc));
        }
        let mut rregion = Region::new();
        rregion.append_block(rb);
        block.append_operation(scf::r#for(rem_start_idx, end_idx, one_idx, rregion, self.loc));
    }

    // Block argmax: four elements at a time, block-local first maximum kept
    // with strict >, then merged into the running best with strict >. Blocks
    // ascend, so first-index tie-breaking matches the scalar loop exactly.
    fn argmax_for<'a>(
        &self,
        block: &Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        name: &str,
        start: &Expr,
        end: &Expr,
        body: &[Stmt],
        bv_name: &str,
        bi_name: &str,
        ptr: &Expr,
    ) {
        let i64t = Ty::int(64, true);
        let f32t = Ty::Float { bits: 32 };
        let s = self.expr(block, env, start);
        let e = self.expr(block, env, end);
        let four = self.constant(block, &i64t, 4);
        let diff: Value<'c, '_> = block.append_operation(arith::subi(e, s, self.loc))
            .result(0).unwrap().into();
        let trip: Value<'c, '_> = block.append_operation(arith::divui(diff, four, self.loc))
            .result(0).unwrap().into();
        let zero = self.constant(block, &i64t, 0);
        let one = self.constant(block, &i64t, 1);
        let zero_idx = self.index_cast(block, zero, true);
        let one_idx = self.index_cast(block, one, true);
        let trip_idx = self.index_cast(block, trip, true);
        let load_opts = llvm::LoadStoreOptions::new().align(Some(IntegerAttribute::new(
            4,
            IntegerType::new(self.ctx, 64).into(),
        )));
        let base = self.expr(block, env, ptr);
        let vb = Block::new(&[(self.index_ty(), self.loc)]);
        {
            let j: Value<'c, '_> = vb.argument(0).unwrap().into();
            let j64 = self.index_cast(&vb, j, false);
            let off: Value<'c, '_> = vb.append_operation(arith::muli(j64, four, self.loc))
                .result(0).unwrap().into();
            let b: Value<'c, '_> = vb.append_operation(arith::addi(s, off, self.loc))
                .result(0).unwrap().into();
            self.store_var(&vb, env, name, b, &i64t);
            let load_at = |idx: Value<'c, '_>| -> Value<'c, '_> {
                let addr = self.address_value(&vb, base, idx, &f32t);
                vb.append_operation(llvm::load(self.ctx, addr, self.ty(&f32t), self.loc, load_opts))
                    .result(0).unwrap().into()
            };
            let mut m = load_at(b);
            let mut mi = b;
            for t in 1..4i128 {
                let tc = self.constant(&vb, &i64t, t);
                let idx: Value<'c, '_> = vb.append_operation(arith::addi(b, tc, self.loc))
                    .result(0).unwrap().into();
                let v = load_at(idx);
                let c: Value<'c, '_> = vb
                    .append_operation(arith::cmpf(self.ctx, arith::CmpfPredicate::Ogt, v, m, self.loc))
                    .result(0).unwrap().into();
                m = vb.append_operation(arith::select(c, v, m, self.loc))
                    .result(0).unwrap().into();
                mi = vb.append_operation(arith::select(c, idx, mi, self.loc))
                    .result(0).unwrap().into();
            }
            let bv = self.load_var(&vb, env, bv_name, &f32t);
            let bi = self.load_var(&vb, env, bi_name, &i64t);
            let c: Value<'c, '_> = vb
                .append_operation(arith::cmpf(self.ctx, arith::CmpfPredicate::Ogt, m, bv, self.loc))
                .result(0).unwrap().into();
            let nbv = vb.append_operation(arith::select(c, m, bv, self.loc))
                .result(0).unwrap().into();
            let nbi = vb.append_operation(arith::select(c, mi, bi, self.loc))
                .result(0).unwrap().into();
            self.store_var(&vb, env, bv_name, nbv, &f32t);
            self.store_var(&vb, env, bi_name, nbi, &i64t);
            vb.append_operation(scf::r#yield(&[], self.loc));
        }
        let mut vregion = Region::new();
        vregion.append_block(vb);
        block.append_operation(scf::r#for(zero_idx, trip_idx, one_idx, vregion, self.loc));

        let scaled: Value<'c, '_> = block.append_operation(arith::muli(trip, four, self.loc))
            .result(0).unwrap().into();
        let rem_start: Value<'c, '_> = block.append_operation(arith::addi(s, scaled, self.loc))
            .result(0).unwrap().into();
        let rem_start_idx = self.index_cast(block, rem_start, true);
        let end_idx = self.index_cast(block, e, true);
        let rb = Block::new(&[(self.index_ty(), self.loc)]);
        {
            let iv = self.index_cast(&rb, rb.argument(0).unwrap().into(), false);
            self.store_var(&rb, env, name, iv, &i64t);
            self.stmts(&rb, env, body);
            rb.append_operation(scf::r#yield(&[], self.loc));
        }
        let mut rregion = Region::new();
        rregion.append_block(rb);
        block.append_operation(scf::r#for(rem_start_idx, end_idx, one_idx, rregion, self.loc));
    }

    fn expr<'a, 'b>(
        &self,
        block: &'b Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        e: &Expr,
    ) -> Value<'c, 'b> {
        match &e.kind {
            ExprKind::Int(v) => self.constant(block, &e.ty, *v),
            ExprKind::Float(v) => self.fconstant(block, &e.ty, *v),
            ExprKind::Bool(v) => self.constant(block, &Ty::Bool, *v as i128),
            ExprKind::Var(name) => self.load_var(block, env, name, &e.ty),
            ExprKind::Cast(ty, inner) => {
                let v = self.expr(block, env, inner);
                let t = self.ty(ty);
                let src = &inner.ty;
                let name = match (src, ty) {
                    (Ty::Int { bits: sb, .. }, Ty::Int { bits: db, .. }) => {
                        if db < sb { "arith.trunci" }
                        else if matches!(src, Ty::Int { signed: true, .. }) { "arith.extsi" }
                        else { "arith.extui" }
                    }
                    (Ty::Int { signed: true, .. }, Ty::Float { .. }) => "arith.sitofp",
                    (Ty::Int { .. }, Ty::Float { .. }) => "arith.uitofp",
                    (Ty::Float { .. }, Ty::Int { signed: true, .. }) => "arith.fptosi",
                    (Ty::Float { .. }, Ty::Int { .. }) => "arith.fptoui",
                    (Ty::Float { bits: 64 }, Ty::Float { bits: 32 }) => "arith.truncf",
                    (Ty::Float { bits: 32 }, Ty::Float { bits: 64 }) => "arith.extf",
                    _ => "arith.bitcast",
                };
                let op = OperationBuilder::new(name, self.loc)
                    .add_operands(&[v])
                    .add_results(&[t])
                    .build()
                    .expect("cast");
                block.append_operation(op).result(0).unwrap().into()
            }
            ExprKind::Cmp(pred, a, b) => {
                let lhs = self.expr(block, env, a);
                let rhs = self.expr(block, env, b);
                let p = if is_float_cmp(*pred) {
                    float_cmp_pred(*pred) as i64
                } else {
                    int_cmp_pred(*pred) as i64
                };
                let name = if is_float_cmp(*pred) { "arith.cmpf" } else { "arith.cmpi" };
                let op = OperationBuilder::new(name, self.loc)
                    .add_attributes(&[(
                        melior::ir::Identifier::new(self.ctx, "predicate"),
                        IntegerAttribute::new(p, IntegerType::new(self.ctx, 64).into()).into(),
                    )])
                    .add_operands(&[lhs, rhs])
                    .add_results(&[IntegerType::new(self.ctx, 1).into()])
                    .build()
                    .expect("cmp");
                block.append_operation(op).result(0).unwrap().into()
            }
            ExprKind::Bin(op, checked, a, b) => {
                self.bin(block, env, *op, *checked, a, b, &e.ty)
            }
            ExprKind::Load { elem, ptr, idx, len } => {
                if let Some(l) = len {
                    let iv = self.expr(block, env, idx);
                    let lv = self.expr(block, env, l);
                    let cond: Value<'c, '_> = block
                        .append_operation(arith::cmpi(
                            self.ctx,
                            arith::CmpiPredicate::Ult,
                            iv,
                            lv,
                            self.loc,
                        ))
                        .result(0)
                        .unwrap()
                        .into();
                    self.assert(block, cond, "krux: out of bounds load");
                }
                let addr = self.address(block, env, ptr, idx, elem);
                let opts = llvm::LoadStoreOptions::new().align(Some(IntegerAttribute::new(
                    self.access_align(ptr, elem) as i64,
                    IntegerType::new(self.ctx, 64).into(),
                )));
                block
                    .append_operation(llvm::load(self.ctx, addr, self.ty(elem), self.loc, opts))
                    .result(0)
                    .unwrap()
                    .into()
            }
            ExprKind::Call(name, args) => {
                let vals: Vec<Value<'c, '_>> = args.iter().map(|a| self.expr(block, env, a)).collect();
                let results = if e.ty == Ty::Unit {
                    Vec::new()
                } else {
                    vec![self.ty(&e.ty)]
                };
                let callee = FlatSymbolRefAttribute::new(self.ctx, name);
                let op = func::call(self.ctx, callee, &vals, &results, self.loc);
                let op = block.append_operation(op);
                if results.is_empty() {
                    self.constant(block, &Ty::int(64, true), 0)
                } else {
                    op.result(0).unwrap().into()
                }
            }
        }
    }

    fn bin<'a, 'b>(
        &self,
        block: &'b Block<'c>,
        env: &HashMap<String, Value<'c, 'a>>,
        op: BinOp,
        checked: bool,
        a: &Expr,
        b: &Expr,
        ty: &Ty,
    ) -> Value<'c, 'b> {
        let lhs = self.expr(block, env, a);
        let rhs = self.expr(block, env, b);
        let t = self.ty(ty);
        let signed = matches!(ty, Ty::Int { signed: true, .. });
        let int_op = |name: &str, op: Operation<'c>| -> Value<'c, 'b> {
            if !checked {
                let o = OperationBuilder::new(name, self.loc)
                    .add_operands(&[lhs, rhs])
                    .add_results(&[t])
                    .add_attributes(&[(
                        melior::ir::Identifier::new(self.ctx, "overflow"),
                        IntegerAttribute::new(3, IntegerType::new(self.ctx, 64).into()).into(),
                    )])
                    .build()
                    .expect("arith op");
                block.append_operation(o).result(0).unwrap().into()
            } else {
                block.append_operation(op).result(0).unwrap().into()
            }
        };
        let simple = |name: &str| -> Value<'c, 'b> {
            let o = OperationBuilder::new(name, self.loc)
                .add_operands(&[lhs, rhs])
                .add_results(&[t])
                .build()
                .expect("arith op");
            block.append_operation(o).result(0).unwrap().into()
        };
        match op {
            BinOp::FAdd => simple("arith.addf"),
            BinOp::FSub => simple("arith.subf"),
            BinOp::FMul => simple("arith.mulf"),
            BinOp::FDiv => simple("arith.divf"),
            BinOp::Add => {
                if checked {
                    self.extended(block, lhs, rhs, t, signed, true)
                } else {
                    int_op("arith.addi", arith::addi(lhs, rhs, self.loc))
                }
            }
            BinOp::Sub => {
                if checked {
                    let result: Value<'c, '_> = simple("arith.subi");
                    if signed {
                        // Signed overflow: (a^b) & (a^result) has its sign bit set.
                        let ab: Value<'c, '_> = self.binary_op(block, "arith.xori", lhs, rhs, t);
                        let ar: Value<'c, '_> = self.binary_op(block, "arith.xori", lhs, result, t);
                        let and: Value<'c, '_> = self.binary_op(block, "arith.andi", ab, ar, t);
                        let zero = self.constant(block, ty, 0);
                        let overflow: Value<'c, '_> = block
                            .append_operation(arith::cmpi(
                                self.ctx,
                                arith::CmpiPredicate::Slt,
                                and,
                                zero,
                                self.loc,
                            ))
                            .result(0)
                            .unwrap()
                            .into();
                        let ok: Value<'c, '_> = self.eq_zero(block, overflow);
                        self.assert(block, ok, "krux: integer overflow");
                    } else {
                        let ok: Value<'c, '_> = block
                            .append_operation(arith::cmpi(
                                self.ctx,
                                arith::CmpiPredicate::Ule,
                                rhs,
                                lhs,
                                self.loc,
                            ))
                            .result(0)
                            .unwrap()
                            .into();
                        self.assert(block, ok, "krux: integer overflow");
                    }
                    result
                } else {
                    int_op("arith.subi", arith::subi(lhs, rhs, self.loc))
                }
            }
            BinOp::Mul => {
                if checked {
                    self.extended(block, lhs, rhs, t, signed, false)
                } else {
                    int_op("arith.muli", arith::muli(lhs, rhs, self.loc))
                }
            }
            BinOp::Div => {
                if checked {
                    let zero = self.constant(block, ty, 0);
                    let pred = if signed {
                        arith::CmpiPredicate::Ne
                    } else {
                        arith::CmpiPredicate::Ne
                    };
                    let c: Value<'c, '_> = block
                        .append_operation(arith::cmpi(self.ctx, pred, rhs, zero, self.loc))
                        .result(0)
                        .unwrap()
                        .into();
                    self.assert(block, c, "krux: division by zero");
                }
                if signed {
                    simple("arith.divsi")
                } else {
                    simple("arith.divui")
                }
            }
            BinOp::Rem => {
                if checked {
                    let zero = self.constant(block, ty, 0);
                    let c: Value<'c, '_> = block
                        .append_operation(arith::cmpi(self.ctx, arith::CmpiPredicate::Ne, rhs, zero, self.loc))
                        .result(0)
                        .unwrap()
                        .into();
                    self.assert(block, c, "krux: remainder by zero");
                }
                if signed {
                    simple("arith.remsi")
                } else {
                    simple("arith.remui")
                }
            }
            BinOp::And => simple("arith.andi"),
            BinOp::Or => simple("arith.ori"),
            BinOp::Xor => simple("arith.xori"),
            BinOp::Shl => {
                if checked {
                    let bits = self.constant(block, ty, (ty.size() * 8) as i128);
                    let c: Value<'c, '_> = block
                        .append_operation(arith::cmpi(self.ctx, arith::CmpiPredicate::Ult, rhs, bits, self.loc))
                        .result(0)
                        .unwrap()
                        .into();
                    self.assert(block, c, "krux: shift too large");
                }
                simple("arith.shli")
            }
            BinOp::Shr => {
                if checked {
                    let bits = self.constant(block, ty, (ty.size() * 8) as i128);
                    let c: Value<'c, '_> = block
                        .append_operation(arith::cmpi(self.ctx, arith::CmpiPredicate::Ult, rhs, bits, self.loc))
                        .result(0)
                        .unwrap()
                        .into();
                    self.assert(block, c, "krux: shift too large");
                }
                if signed {
                    simple("arith.shrsi")
                } else {
                    simple("arith.shrui")
                }
            }
        }
    }

    fn binary_op<'x>(
        &self,
        block: &'x Block<'c>,
        name: &str,
        a: Value<'c, '_>,
        b: Value<'c, '_>,
        t: Type<'c>,
    ) -> Value<'c, 'x> {
        let op = OperationBuilder::new(name, self.loc)
            .add_operands(&[a, b])
            .add_results(&[t])
            .build()
            .expect("binary op");
        block.append_operation(op).result(0).unwrap().into()
    }

    fn eq_zero<'x>(&self, block: &'x Block<'c>, value: Value<'c, '_>) -> Value<'c, 'x> {
        let zero = self.constant(block, &Ty::Bool, 0);
        block
            .append_operation(arith::cmpi(
                self.ctx,
                arith::CmpiPredicate::Eq,
                value,
                zero,
                self.loc,
            ))
            .result(0)
            .unwrap()
            .into()
    }

    fn extended<'x>(
        &self,
        block: &'x Block<'c>,
        lhs: Value<'c, '_>,
        rhs: Value<'c, '_>,
        t: Type<'c>,
        signed: bool,
        add: bool,
    ) -> Value<'c, 'x> {
        let name = match (add, signed) {
            (true, true) => "arith.addsi_extended",
            (true, false) => "arith.addui_extended",
            (false, true) => "arith.mulsi_extended",
            (false, false) => "arith.mului_extended",
        };
        let op = OperationBuilder::new(name, self.loc)
            .add_operands(&[lhs, rhs])
            .add_results(&[t, IntegerType::new(self.ctx, 1).into()])
            .build()
            .expect("extended arithmetic");
        let result = block.append_operation(op);
        let value: Value<'c, 'x> = result.result(0).unwrap().into();
        let overflow: Value<'c, 'x> = result.result(1).unwrap().into();
        let ok = self.eq_zero(block, overflow);
        self.assert(block, ok, "krux: integer overflow");
        value
    }
}

fn argmax_reduction<'a>(body: &'a [Stmt], iv: &str) -> Option<(&'a str, &'a str, &'a Expr)> {
    if body.len() != 1 {
        return None;
    }
    let f32t = Ty::Float { bits: 32 };
    let Stmt::If { cond, then, els } = &body[0] else { return None };
    if !els.is_empty() || then.len() != 2 {
        return None;
    }
    let ExprKind::Cmp(CmpOp::FGt, lhs, rhs) = &cond.kind else { return None };
    let ExprKind::Load { elem, ptr, idx, len: None } = &lhs.kind else { return None };
    if *elem != f32t || !matches!(&idx.kind, ExprKind::Var(n) if n == iv) {
        return None;
    }
    let ExprKind::Var(bv) = &rhs.kind else { return None };
    let ExprKind::Var(ptr_name) = &ptr.kind else { return None };
    let mut bi: Option<&str> = None;
    let mut seen_bv = false;
    for stmt in then {
        let Stmt::Set { name, expr } = stmt else { return None };
        if name == bv && !seen_bv {
            let ExprKind::Load { elem: e2, ptr: p2, idx: i2, len: None } = &expr.kind else {
                return None;
            };
            if *e2 != f32t
                || !matches!(&p2.kind, ExprKind::Var(n) if n == ptr_name)
                || !matches!(&i2.kind, ExprKind::Var(n) if n == iv)
            {
                return None;
            }
            seen_bv = true;
        } else if bi.is_none() && name != bv {
            if !matches!(&expr.kind, ExprKind::Var(n) if n == iv) {
                return None;
            }
            bi = Some(name.as_str());
        } else {
            return None;
        }
    }
    if !seen_bv {
        return None;
    }
    Some((bv.as_str(), bi?, ptr.as_ref()))
}

fn scan_reduction<'a>(body: &'a [Stmt], iv: &str) -> Option<(&'a str, &'a Expr, &'a Expr)> {
    if body.len() != 3 {
        return None;
    }
    let f32t = Ty::Float { bits: 32 };
    let Stmt::Var { name: v, ty, init } = &body[0] else { return None };
    if *ty != f32t {
        return None;
    }
    let ExprKind::Load { elem, ptr: px, idx, len: None } = &init.kind else { return None };
    if *elem != f32t || !matches!(&idx.kind, ExprKind::Var(n) if n == iv) {
        return None;
    }
    let Stmt::Store { ptr: po, idx: oidx, value, len: None } = &body[1] else { return None };
    if !matches!(&oidx.kind, ExprKind::Var(n) if n == iv) {
        return None;
    }
    let ExprKind::Var(acc) = &value.kind else { return None };
    let Stmt::Set { name: set_acc, expr } = &body[2] else { return None };
    if set_acc != acc {
        return None;
    }
    let ExprKind::Bin(BinOp::FAdd, _, lhs, rhs) = &expr.kind else { return None };
    if !matches!(&lhs.kind, ExprKind::Var(n) if n == acc)
        || !matches!(&rhs.kind, ExprKind::Var(n) if n == v)
    {
        return None;
    }
    Some((acc.as_str(), px.as_ref(), po))
}

fn vector_reduction<'a>(body: &'a [Stmt], iv: &str) -> Option<(String, &'a Expr, &'a Expr)> {
    if body.len() != 1 {
        return None;
    }
    let Stmt::Set { name, expr } = &body[0] else { return None };
    let ExprKind::Bin(BinOp::FAdd, _, lhs, rhs) = &expr.kind else { return None };
    let ExprKind::Var(acc) = &lhs.kind else { return None };
    if acc != name {
        return None;
    }
    let ExprKind::Bin(BinOp::FMul, _, a, b) = &rhs.kind else { return None };
    let (
        ExprKind::Load { elem: ea, ptr: pa, idx: ia, .. },
        ExprKind::Load { elem: eb, ptr: pb, idx: ib, .. },
    ) = (&a.kind, &b.kind) else { return None };
    let f32t = Ty::Float { bits: 32 };
    if *ea != f32t || *eb != f32t {
        return None;
    }
    if !matches!(&ia.kind, ExprKind::Var(v) if v == iv)
        || !matches!(&ib.kind, ExprKind::Var(v) if v == iv)
    {
        return None;
    }
    Some((name.clone(), pa.as_ref(), pb.as_ref()))
}

fn collect_locals(stmts: &[Stmt], out: &mut Vec<(String, Ty)>, seen: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::Var { name, ty, .. } => {
                if seen.insert(name.clone()) {
                    out.push((name.clone(), ty.clone()));
                }
            }
            Stmt::If { then, els, .. } => {
                collect_locals(then, out, seen);
                collect_locals(els, out, seen);
            }
            Stmt::For { name, body, .. } => {
                if seen.insert(name.clone()) {
                    out.push((name.clone(), Ty::int(64, true)));
                }
                collect_locals(body, out, seen);
            }
            Stmt::While { body, .. } => collect_locals(body, out, seen),
            _ => {}
        }
    }
}

fn is_float_cmp(op: CmpOp) -> bool {
    matches!(op, CmpOp::FLt | CmpOp::FLe | CmpOp::FGt | CmpOp::FGe | CmpOp::FEq | CmpOp::FNe)
}

fn float_cmp_pred(op: CmpOp) -> arith::CmpfPredicate {
    match op {
        CmpOp::FLt => arith::CmpfPredicate::Olt,
        CmpOp::FLe => arith::CmpfPredicate::Ole,
        CmpOp::FGt => arith::CmpfPredicate::Ogt,
        CmpOp::FGe => arith::CmpfPredicate::Oge,
        CmpOp::FEq => arith::CmpfPredicate::Oeq,
        CmpOp::FNe => arith::CmpfPredicate::One,
        _ => arith::CmpfPredicate::Olt,
    }
}

fn int_cmp_pred(op: CmpOp) -> arith::CmpiPredicate {
    match op {
        CmpOp::Lt => arith::CmpiPredicate::Slt,
        CmpOp::Le => arith::CmpiPredicate::Sle,
        CmpOp::Gt => arith::CmpiPredicate::Sgt,
        CmpOp::Ge => arith::CmpiPredicate::Sge,
        CmpOp::Eq => arith::CmpiPredicate::Eq,
        CmpOp::Ne => arith::CmpiPredicate::Ne,
        CmpOp::FLt => arith::CmpiPredicate::Ult,
        CmpOp::FLe => arith::CmpiPredicate::Ule,
        CmpOp::FGt => arith::CmpiPredicate::Ugt,
        CmpOp::FGe => arith::CmpiPredicate::Uge,
        CmpOp::FEq => arith::CmpiPredicate::Eq,
        CmpOp::FNe => arith::CmpiPredicate::Ne,
    }
}
