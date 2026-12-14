#![allow(clippy::needless_range_loop)]

#[no_mangle]
pub extern "C" fn dot(a: *const f32, b: *const f32, n: i64) -> f32 {
    let mut s = 0.0f32;
    for i in 0..n as isize {
        unsafe { s += *a.offset(i) * *b.offset(i) };
    }
    s
}

#[no_mangle]
pub extern "C" fn matmul(a: *const f32, b: *const f32, c: *mut f32) {
    for i in 0..128isize {
        for j in 0..128isize {
            let mut s = 0.0f32;
            for k in 0..128isize {
                unsafe { s += *a.offset(k * 128 + i) * *b.offset(k * 128 + j) };
            }
            unsafe { *c.offset(i * 128 + j) = s };
        }
    }
}

#[no_mangle]
pub extern "C" fn prefix(x: *const f32, out: *mut f32, n: i64) {
    let mut s = 0.0f32;
    for i in 0..n as isize {
        unsafe {
            let v = *x.offset(i);
            *out.offset(i) = s;
            s += v;
        }
    }
}

#[no_mangle]
pub extern "C" fn stencil(x: *const f32, y: *mut f32, n: i64) {
    for i in 1..n as isize - 1 {
        unsafe {
            *y.offset(i) = 0.33333334 * (*x.offset(i - 1) + *x.offset(i) + *x.offset(i + 1));
        }
    }
}

#[no_mangle]
pub extern "C" fn conv(inp: *const f32, w: *const f32, out: *mut f32) {
    for y in 0..64isize {
        for x in 0..64isize {
            for oc in 0..64isize {
                let mut s = 0.0f32;
                for ky in 0..3isize {
                    for kx in 0..3isize {
                        for ic in 0..64isize {
                            unsafe {
                                s += *inp.offset((((y + ky) * 66 + (x + kx)) * 64) + ic)
                                    * *w.offset((((ky * 3 + kx) * 64 + ic) * 64) + oc);
                            }
                        }
                    }
                }
                unsafe { *out.offset(((y * 64 + x) * 64) + oc) = s };
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn argmax(a: *const f32, n: i64) -> i64 {
    let mut bi: i64 = 0;
    let mut bv = unsafe { *a };
    for i in 1..n {
        unsafe {
            let v = *a.offset(i as isize);
            if v > bv {
                bv = v;
                bi = i;
            }
        }
    }
    bi
}

#[no_mangle]
pub extern "C" fn histogram(data: *const u8, hist: *mut u32, n: i64) {
    for i in 0..n as isize {
        unsafe {
            let b = *data.offset(i) as usize;
            *hist.offset(b as isize) += 1;
        }
    }
}
