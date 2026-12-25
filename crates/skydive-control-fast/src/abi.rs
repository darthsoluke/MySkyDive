use std::{
    ffi::c_void,
    mem::{align_of, size_of},
};
pub const INVALID: i32 = 1;
pub const CAP: i32 = 2;
pub const NONFINITE: i32 = 3;
pub const FACTOR: i32 = 4;
pub const CONSTRAINT: i32 = 5;
pub type Result<T = ()> = std::result::Result<T, i32>;
pub fn guard(f: impl FnOnce() -> Result) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(code)) => code,
        Err(_) => 6,
    }
}
pub fn finite(x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(NONFINITE)
    }
}
pub fn check(xs: &[f64]) -> Result {
    if xs.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(NONFINITE)
    }
}
#[repr(C)]
pub struct Frame {
    pub n: usize,
    pub m: usize,
    pub v: [View; 32],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct View {
    pub ptr: *mut c_void,
    pub len: usize,
    pub stride_bytes: usize,
    pub kind: usize,
}
pub trait Element {
    const KIND: usize;
}
impl Element for f64 {
    const KIND: usize = 1;
}
impl Element for i32 {
    const KIND: usize = 2;
}
impl Element for u8 {
    const KIND: usize = 3;
}
impl View {
    fn valid<T: Element>(&self, n: usize) -> Result {
        if self.len < n || self.len > isize::MAX as usize / size_of::<T>() {
            return Err(CAP);
        }
        if self.kind != T::KIND || self.ptr.is_null() || self.ptr as usize % align_of::<T>() != 0 {
            return Err(INVALID);
        }
        Ok(())
    }
    // All pointer lifetimes are scoped to the FFI call by the entrypoint contract.
    pub fn get<T: Element>(&self, n: usize) -> Result<&[T]> {
        self.valid::<T>(n)?;
        Ok(unsafe { std::slice::from_raw_parts(self.ptr.cast(), n) })
    }
    pub fn put<T: Element>(&mut self, n: usize) -> Result<&mut [T]> {
        self.valid::<T>(n)?;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), n) })
    }
    pub fn rows<T: Element, const N: usize>(&self, n: usize) -> Result<Rows<'_, T, N>> {
        self.valid::<T>(n.checked_mul(N).ok_or(CAP)?)?;
        let s = self.stride_bytes;
        if n > 0
            && (s < size_of::<[T; N]>() || s % align_of::<T>() != 0 || s > isize::MAX as usize / n)
        {
            return Err(INVALID);
        }
        Ok(Rows(self, n, std::marker::PhantomData))
    }
}
pub struct Rows<'a, T, const N: usize>(&'a View, usize, std::marker::PhantomData<T>);
impl<T: Copy, const N: usize> Rows<'_, T, N> {
    pub fn at(&self, i: usize) -> [T; N] {
        assert!(i < self.1);
        unsafe {
            *self
                .0
                .ptr
                .byte_add(i * self.0.stride_bytes)
                .cast::<[T; N]>()
        }
    }
}
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn mv(r: &[f64], p: &[f64]) -> [f64; 3] {
    std::array::from_fn(|i| dot(&r[3 * i..3 * i + 3], p))
}
pub fn cross(a: &[f64], b: &[f64]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
