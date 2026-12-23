//! Apogee must never increase with flap opening u over the flight grid. This is what guarantees
//! the solver's bracket and a unique inversion of the Delta-A table. Run: cargo test --features std
use controller_in_rust_v4::aero::Atmosphere;
use controller_in_rust_v4::predictor::{predict_apogee, CoastState};

#[test]
fn apogee_non_increasing_in_u_over_flight_grid() {
    let atm = Atmosphere::from_pad_pressure(91_300.0).unwrap();
    let (mut increases, mut n) = (0u64, 0u64);
    for hi in 0..=30 {            // h 0..3000 m every 100
        for vi in 1..=29 {        // v_z 10..290 m/s every 10
            for ti in 0..=6 {     // tilt 0..45 deg every 7.5
                for si in 0..=10 {// s 0.6..1.6 every 0.1
                    let st = CoastState::new(hi as f32 * 100.0, vi as f32 * 10.0, (ti as f32 * 7.5).to_radians());
                    let s = 0.6 + 0.1 * si as f32;
                    let mut prev = f32::INFINITY;
                    for ui in 0..=10 {
                        let a = predict_apogee(&atm, &st, ui as f32 / 10.0, s);
                        n += 1;
                        if a > prev { increases += 1; }
                        prev = a;
                    }
                }
            }
        }
    }
    assert_eq!(n, 761_453);
    assert_eq!(increases, 0, "apogee increased with u in {increases} of {n} evaluations");
}
