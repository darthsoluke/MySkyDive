//! Synchronous simulation kernels. No MuJoCo or Python ABI dependencies.
//! The caller owns all buffers for the duration of a call. Mutable ranges
//! must be disjoint and the context is exclusive to one physics thread.
mod abi;
mod collision;
mod contacts;
mod motion_bias;
mod tactile;
#[cfg(test)]
mod tests;
mod wbc;
use abi::*;

#[no_mangle]
pub extern "C" fn msd_control_abi_version() -> u32 {
    1
}

#[repr(C)]
pub struct ControlConfig {
    version: u32,
    geoms: u32,
    capacity: u32,
}
pub struct ControlContext {
    weights: [Vec<f64>; 2],
    scratch: Vec<tactile::Patch>,
    pairs: Vec<i32>,
    prev: [tactile::Hand; 2],
}
impl ControlContext {
    fn clear(&mut self) {
        self.prev = [tactile::Hand::default(); 2];
        self.pairs.clear();
    }
}
/// # Safety
/// Both pointers must refer to valid, disjoint, aligned storage.
#[no_mangle]
pub unsafe extern "C" fn msd_control_create(
    cfg: *const ControlConfig,
    out: *mut *mut ControlContext,
) -> i32 {
    guard(|| {
        let cfg = cfg.as_ref().ok_or(INVALID)?;
        let slot = out.as_mut().ok_or(INVALID)?;
        *slot = std::ptr::null_mut();
        if cfg.version != 1
            || !(1..=32768).contains(&cfg.geoms)
            || !(1..=65536).contains(&cfg.capacity)
        {
            return Err(INVALID);
        }
        *slot = Box::into_raw(Box::new(ControlContext {
            weights: std::array::from_fn(|_| vec![0.; cfg.geoms as usize + 1]),
            scratch: Vec::with_capacity(cfg.capacity as usize * 2),
            pairs: Vec::with_capacity(cfg.capacity as usize),
            prev: [Default::default(); 2],
        }));
        Ok(())
    })
}
/// # Safety
/// The caller exclusively owns a live context.
#[no_mangle]
pub unsafe extern "C" fn msd_control_reset(ctx: *mut ControlContext) -> i32 {
    guard(|| {
        ctx.as_mut().ok_or(INVALID)?.clear();
        Ok(())
    })
}
/// # Safety
/// Destroy a context once, after all calls have returned.
#[no_mangle]
pub unsafe extern "C" fn msd_control_destroy(ctx: *mut ControlContext) {
    if !ctx.is_null() {
        let _ = std::panic::catch_unwind(|| drop(Box::from_raw(ctx)));
    }
}
macro_rules! export {
    ($fn:ident,$module:ident) => {
        /// # Safety
        /// Context and frame descriptors must be live and exclusively owned.
        /// Each view must describe accessible storage of its specified type and
        /// length. Output buffers must not alias any inputs or one another.
        #[no_mangle]
        pub unsafe extern "C" fn $fn(
            ctx: *mut ControlContext,
            input: *const Frame,
            out: *mut Frame,
        ) -> i32 {
            guard(|| {
                $module::step(
                    ctx.as_mut().ok_or(INVALID)?,
                    input.as_ref().ok_or(INVALID)?,
                    out.as_mut().ok_or(INVALID)?,
                )
            })
        }
    };
}
export!(msd_contacts_step, contacts);
export!(msd_motion_bias, motion_bias);
export!(msd_wbc_step, wbc);
export!(msd_collision_prepare, collision);
