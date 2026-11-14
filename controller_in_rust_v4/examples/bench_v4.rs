//! Host timing of the step-4/5 candidates (relative cost only — measure on the Pico 2 with
//! the DWT cycle counter before quoting absolute numbers). cargo run --release --features std --example bench_v4
use controller_in_rust_v3::apogee as old;
use controller_in_rust_v4::aero::Atmosphere;
use controller_in_rust_v4::config::*;
use controller_in_rust_v4::lut;
use controller_in_rust_v4::predictor::{predict_apogee, solve_u_star, CoastState};
use std::hint::black_box;
use std::time::Instant;

fn time<F: FnMut() -> f32>(name: &str, n: u32, mut f: F) -> f64 {
    let t = Instant::now();
    let mut acc = 0.0;
    for _ in 0..n { acc += black_box(f()); }
    let ns = t.elapsed().as_nanos() as f64 / n as f64;
    println!("{name:48} {:>10.2} µs   (chk {acc:.0})", ns / 1000.0);
    ns
}

fn main() {
    let atm = Atmosphere::from_pad_pressure(91_300.0).unwrap();
    let st = CoastState::new(800.0, 255.0, 9f32.to_radians()); // coast start = worst case
    let n = 20_000;
    let p = time("v4 predict_apogee (closed-form bins)", n, || predict_apogee(&atm, black_box(&st), 0.5, 1.0));
    let s = time("v4 solve_u_star (≤ 6 predictions)", n, || solve_u_star(&atm, black_box(&st), 1.0, TARGET_APOGEE_M, SOLVER_MAX_PREDICTIONS).u);
    let e = time("old apogee.rs predict_apogee (Euler dt = 0.01 s)", 2_000, || old::predict_apogee(black_box(800.0), 255.0, 9.0, 0.5, 91_300.0));
    let l = time("v4 lut::lookup (trilinear)", 1_000_000, || lut::lookup(black_box(1200.0), 220.0, 1.0));
    println!("\nsolve / one Euler prediction = {:.2}   predict / Euler = {:.3}   lut / solve = {:.4}", s / e, p / e, l / s);
    println!("LUT flash: {} bytes", lut::TABLE_BYTES);
}
