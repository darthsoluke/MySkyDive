use super::*;
use std::ptr::null_mut;
#[test]
fn context_lifecycle() {
    unsafe {
        let mut ctx = null_mut();
        let mut cfg = ControlConfig {
            version: 2,
            geoms: 20,
            capacity: 4,
        };
        assert_eq!(msd_control_create(&cfg, &mut ctx), INVALID);
        cfg.version = msd_control_abi_version();
        assert_eq!(msd_control_create(&cfg, &mut ctx), 0);
        (*ctx).prev[0].key = 7;
        assert_eq!(msd_control_reset(ctx), 0);
        assert_eq!((*ctx).prev[0].key, 0);
        assert_eq!(msd_contacts_step(ctx, null_mut(), null_mut()), INVALID);
        msd_control_destroy(ctx);
        msd_control_destroy(null_mut());
    }
}
#[test]
fn strided_scalar() {
    let mut a = [1i32, -1, 3, 0];
    let mut v = View {
        ptr: a.as_mut_ptr().cast(),
        len: 2,
        stride_bytes: 8,
        kind: 2,
    };
    assert_eq!(v.rows::<i32, 1>(2).unwrap().at(1), [3]);
    assert!(v.rows::<i32, 1>(3).is_err());
    v.stride_bytes = 1;
    assert!(v.rows::<i32, 1>(2).is_err());
    assert!(v.get::<f64>(1).is_err());
}
#[test]
fn solve_and_reject() {
    let mut g = [[0.; 6]; 6];
    let mut rhs = [[1.; 6]; 2];
    assert_eq!(wbc::solve(&mut g, &mut rhs), Err(FACTOR));
    for (j, row) in g.iter_mut().enumerate() {
        row[j] = 4.;
    }
    wbc::solve(&mut g, &mut rhs).unwrap();
    assert_eq!(rhs, [[0.25; 6]; 2]);
    assert_eq!(check(&[f64::NAN]), Err(NONFINITE));
}
#[test]
fn angular_quarter_turn() {
    let a = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    let b = [0., -1., 0., 1., 0., 0., 0., 0., 1.];
    assert_eq!(wbc::angular(&a, &a), [0.; 3]);
    assert!((wbc::angular(&b, &a)[2] - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
}
#[test]
fn panic_boundary() {
    assert_eq!(guard(|| panic!("boundary test")), 6);
}
