//! v4 unit tests: predictor physics, solver contract, safety gates. Run: cargo test --features std
use controller_in_rust_v4::aero::Atmosphere;
use controller_in_rust_v4::config::*;
use controller_in_rust_v4::predictor::{predict_apogee, solve_u_star, CoastState, SolveStatus};
use controller_in_rust_v4::{lut, ControllerV4, Strategy};
use controller_in_rust_v4::{Phase, SensorInput};

const P_PAD: f32 = 91_300.0; // ~870 m MSL

fn atm() -> Atmosphere {
    Atmosphere::from_pad_pressure(P_PAD).unwrap()
}
fn st(h: f32, vz: f32, tilt_deg: f32) -> CoastState {
    CoastState::new(h, vz, tilt_deg.to_radians())
}

/// f64 RK4 of the same point-mass equations, the reference the closed-form bins must match.
fn rk4_reference(h: f64, vz: f64, tilt_deg: f64, u: f32, s: f32) -> f64 {
    let a = atm();
    let k = |h: f64, v: f64| a.k_drag(h as f32, v as f32, u, s) as f64;
    let g = G_LOCAL as f64;
    let f = |y: [f64; 3]| {
        let v = (y[1] * y[1] + y[2] * y[2]).sqrt();
        let kk = k(y[0], v);
        [y[1], -g - kk * v * y[1], -kk * v * y[2]]
    };
    let mut y = [h, vz, vz * tilt_deg.to_radians().tan()];
    let dt = 0.002;
    loop {
        let k1 = f(y);
        let y2 = core::array::from_fn(|i| y[i] + 0.5 * dt * k1[i]);
        let k2 = f(y2);
        let y3 = core::array::from_fn(|i| y[i] + 0.5 * dt * k2[i]);
        let k3 = f(y3);
        let y4 = core::array::from_fn(|i| y[i] + dt * k3[i]);
        let k4 = f(y4);
        let yn: [f64; 3] = core::array::from_fn(|i| y[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        if yn[1] <= 0.0 {
            let acc = (yn[1] - y[1]) / dt;
            return y[0] + y[1] * y[1] / (-2.0 * acc);
        }
        y = yn;
    }
}

#[test]
fn closed_form_bins_match_rk4() {
    let mut worst = 0.0f64;
    for &(h, v, tilt) in &[(800.0, 260.0, 9.0), (1500.0, 200.0, 12.0), (2300.0, 120.0, 20.0), (2900.0, 50.0, 40.0)] {
        for &u in &[0.0f32, 0.5, 1.0] {
            for &s in &[0.7f32, 1.0, 1.4] {
                let p = predict_apogee(&atm(), &st(h, v, tilt), u, s) as f64;
                let r = rk4_reference(h as f64, v as f64, tilt as f64, u, s);
                worst = worst.max((p - r).abs());
            }
        }
    }
    assert!(worst < 1.5, "worst |closed-form − RK4| = {worst} m");
}

#[test]
fn drag_free_limit_is_ballistic() {
    let p = predict_apogee(&atm(), &st(1000.0, 200.0, 0.0), 0.0, 1e-9);
    let exact = 1000.0 + 200.0 * 200.0 / (2.0 * G_LOCAL);
    assert!((p - exact).abs() < 0.5, "{p} vs {exact}");
}

#[test]
fn apogee_decreases_with_u_and_s() {
    let s0 = st(900.0, 250.0, 9.0);
    let mut prev = f32::INFINITY;
    for i in 0..=20 {
        let a = predict_apogee(&atm(), &s0, i as f32 / 20.0, 1.0);
        assert!(a < prev);
        prev = a;
    }
    assert!(predict_apogee(&atm(), &s0, 0.5, 1.2) < predict_apogee(&atm(), &s0, 0.5, 1.0));
}

#[test]
fn solver_contract() {
    let a = atm();
    // interior: residual within tolerance, ≤ 6 predictions
    for &(h, v) in &[(800.0, 255.0), (1200.0, 225.0), (1600.0, 195.0)] {
        let sol = solve_u_star(&a, &st(h, v, 9.0), 1.0, TARGET_APOGEE_M, SOLVER_MAX_PREDICTIONS);
        if sol.status == SolveStatus::Interior {
            assert!(sol.predictions <= SOLVER_MAX_PREDICTIONS);
            assert!((sol.apogee - TARGET_APOGEE_M).abs() < 2.0, "{:?}", sol);
        }
    }
    let low = solve_u_star(&a, &st(500.0, 150.0, 9.0), 1.0, TARGET_APOGEE_M, 6);
    assert_eq!((low.status, low.u), (SolveStatus::Undershoot, 0.0));
    let high = solve_u_star(&a, &st(2500.0, 250.0, 9.0), 1.0, TARGET_APOGEE_M, 6);
    assert_eq!((high.status, high.u), (SolveStatus::Infeasible, 1.0));
    let bad = solve_u_star(&a, &st(f32::NAN, 200.0, 9.0), 1.0, TARGET_APOGEE_M, 6);
    assert_eq!(bad.status, SolveStatus::Fault);
}

#[test]
fn lut_is_populated_and_monotone_in_s() {
    // higher s (more drag than modeled) ⇒ need less flap
    let a = lut::lookup(1200.0, 220.0, 0.8);
    let b = lut::lookup(1200.0, 220.0, 1.2);
    assert!(a > b, "{a} {b}");
    assert!((0.0..=1.0).contains(&a));
}

fn inp(t: f32, alt: f32, az: f32, phase: Phase) -> SensorInput {
    SensorInput {
        time: t, altitude: alt, vel_d: 0.0, reference_pressure: P_PAD,
        gyro_x: 0.0, gyro_y: 0.0, gyro_z: 0.0, accel_x: 0.0, accel_y: 0.0, accel_z: az, phase,
    }
}

fn fly_to_coast(c: &mut ControllerV4) -> f32 {
    let mut t = 0.0;
    for _ in 0..40 { c.execute(&inp(t, 0.0, G0, Phase::Pad)); t += 0.05; }
    // boost: 4 g specific force for 6 s
    let (mut h, mut v) = (0.0f32, 0.0f32);
    for _ in 0..120 {
        let a = 4.0 * G0 - G_LOCAL;
        h += v * 0.05 + 0.5 * a * 0.0025; v += a * 0.05;
        let o = c.execute(&inp(t, h, 4.0 * G0, Phase::Boost));
        assert_eq!(o.deployment, 0.0, "deployed in boost");
        t += 0.05;
    }
    t
}

#[test]
fn no_deploy_on_pad_boost_or_before_burnout_confirmed() {
    let mut c = ControllerV4::new(Strategy::Predictor);
    let t = fly_to_coast(&mut c);
    // FSW says Coast but the accelerometer still shows thrust → must stay retracted
    let o = c.execute(&inp(t, 900.0, 30.0, Phase::Coast));
    assert_eq!(o.deployment, 0.0);
}

#[test]
fn stale_clock_latches_fault_and_retracts() {
    let mut c = ControllerV4::new(Strategy::Predictor);
    let t = fly_to_coast(&mut c);
    for _ in 0..10 {
        let o = c.execute(&inp(t, 900.0, -20.0, Phase::Coast)); // time never advances (GPS 1 Hz bug)
        assert_eq!(o.deployment, 0.0);
    }
    assert_eq!(format!("{:?}", c.dbg.fault), "StaleTime");
}

#[test]
fn accel_glitch_does_not_diverge_velocity() {
    let mut c = ControllerV4::new(Strategy::Predictor);
    let t0 = fly_to_coast(&mut c);
    let v_before = c.dbg.v_est;
    c.execute(&inp(t0, 1060.0, -8465.0, Phase::Coast)); // one impossible sample
    assert!((c.dbg.v_est - v_before).abs() < 5.0, "{v_before} → {}", c.dbg.v_est);
}
