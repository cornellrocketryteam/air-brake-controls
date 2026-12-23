//! Delta-A table study: rebuilds the FDR analysis that justified the flight table.
//!
//! Questions answered, all against the live predictor/solver in this crate:
//!   1. Fold:  can altitude (and mass) leave the table if density is folded into s?
//!   2. Tilt:  must tilt be a table axis, or is a cos(theta) correction folded into s enough?
//!
//! Method. A nominal coast (placeholder vehicle, from 800 m / 255 m/s / 9 deg, flown at the
//! nominal u*) gives h_nom(v_z) and theta_nom(v_z). Tables store Delta-A = apogee - h, computed
//! with `predict_apogee` at h_nom(v_z), quantised to 0.1 m (u16). Onboard emulation: multilinear
//! interpolation at each stored u, then piecewise-linear inversion for Delta-A* = target - h.
//! Random true states: v_z in [40, 280] m/s, h = h_nom(v_z) +/- 120 m, s in [0.7, 1.4],
//! tan(theta) = k tan(theta_nom(v_z)) with k in [0.5, 2.5]. Only states where the live solver
//! finds an interior solution (target reachable) are scored. Score = |apogee(u_table) - target|,
//! apogee evaluated by the live predictor at the true state.
//!
//! Run from controller_in_rust_v4/:  cargo run --release --example deltaA_study --features std

use controller_in_rust_v4::aero::Atmosphere;
use controller_in_rust_v4::config::*;
use controller_in_rust_v4::predictor::{predict_apogee, solve_u_star, CoastState, SolveStatus};

const P_PAD: f32 = 91_300.0;
const N_STATES: usize = 20_000;
const Q: f32 = 0.1; // u16 quantisation step for Delta-A, m

/// Deterministic xorshift so results are reproducible.
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, a: f32, b: f32) -> f32 { a + (b - a) * self.f() }
}

/// Nominal coast: f64 RK4 of the predictor's own point-mass model, recording (v_z, h, tan theta).
fn nominal(atm: &Atmosphere, u: f32) -> Vec<(f32, f32, f32)> {
    let g = G_LOCAL as f64;
    let f = |y: [f64; 3]| {
        let v = (y[1] * y[1] + y[2] * y[2]).sqrt();
        let k = atm.k_drag(y[0] as f32, v as f32, u, 1.0) as f64;
        [y[1], -g - k * v * y[1], -k * v * y[2]]
    };
    let mut y = [800.0f64, 255.0, 255.0 * 9f64.to_radians().tan()];
    let dt = 0.002;
    let mut out = vec![];
    while y[1] > 1.0 {
        out.push((y[1] as f32, y[0] as f32, (y[2] / y[1]) as f32));
        let k1 = f(y);
        let k2 = f(core::array::from_fn(|i| y[i] + 0.5 * dt * k1[i]));
        let k3 = f(core::array::from_fn(|i| y[i] + 0.5 * dt * k2[i]));
        let k4 = f(core::array::from_fn(|i| y[i] + dt * k3[i]));
        y = core::array::from_fn(|i| y[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
    }
    out.reverse(); // ascending v_z
    out
}

fn nom_at(nom: &[(f32, f32, f32)], vz: f32) -> (f32, f32) {
    let i = nom.partition_point(|p| p.0 < vz).clamp(1, nom.len() - 1);
    let (a, b) = (nom[i - 1], nom[i]);
    let t = ((vz - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
    (a.1 + t * (b.1 - a.1), a.2 + t * (b.2 - a.2))
}

struct Axis { lo: f32, step: f32, n: usize }
impl Axis {
    fn new(lo: f32, hi: f32, step: f32) -> Self { Axis { lo, step, n: ((hi - lo) / step).round() as usize + 1 } }
    fn at(&self, i: usize) -> f32 { self.lo + self.step * i as f32 }
    /// (index, weight) of the lower corner, clamped to the grid.
    fn locate(&self, x: f32) -> (usize, f32) {
        if self.n == 1 { return (0, 0.0); }
        let r = ((x - self.lo) / self.step).clamp(0.0, (self.n - 1) as f32);
        let i = (r.floor() as usize).min(self.n - 2);
        (i, r - i as f32)
    }
}

/// Delta-A(v_z, theta, u, s). A table without a tilt axis uses a 1-point theta axis and is
/// generated at theta_nom(v_z).
struct Table { vz: Axis, th: Axis, u: Axis, s: Axis, d: Vec<u16> }
impl Table {
    fn build(atm: &Atmosphere, nom: &[(f32, f32, f32)], vz: Axis, th: Option<Axis>, u: Axis, s: Axis) -> Self {
        let tilt_axis = th.is_some();
        let th = th.unwrap_or(Axis { lo: 0.0, step: 1.0, n: 1 });
        let mut d = Vec::with_capacity(vz.n * th.n * u.n * s.n);
        for i in 0..vz.n {
            let v = vz.at(i);
            let (h0, tan0) = nom_at(nom, v);
            for j in 0..th.n {
                let theta = if tilt_axis { th.at(j).to_radians() } else { tan0.atan() };
                for l in 0..s.n {
                    for k in 0..u.n {
                        let da = predict_apogee(atm, &CoastState::new(h0, v, theta), u.at(k), s.at(l)) - h0;
                        d.push((da / Q).round().clamp(0.0, u16::MAX as f32) as u16);
                    }
                }
            }
        }
        Table { vz, th, u, s, d }
    }
    fn bytes(&self) -> usize { 2 * self.d.len() }
    fn cell(&self, i: usize, j: usize, l: usize, k: usize) -> f32 {
        self.d[((i * self.th.n + j) * self.s.n + l) * self.u.n + k] as f32 * Q
    }
    /// Interpolated Delta-A at every stored u, then invert for Delta-A*. Returns u in [0, 1].
    fn u_for(&self, vz: f32, theta_deg: f32, s: f32, da_star: f32) -> f32 {
        let (i, wi) = self.vz.locate(vz);
        let (j, wj) = self.th.locate(theta_deg);
        let (l, wl) = self.s.locate(s);
        let j1 = if self.th.n > 1 { j + 1 } else { j };
        let mut curve = vec![0.0f32; self.u.n];
        for k in 0..self.u.n {
            let mut acc = 0.0;
            for (ii, a) in [(i, 1.0 - wi), (i + 1, wi)] {
                for (jj, b) in [(j, 1.0 - wj), (j1, wj)] {
                    for (ll, c) in [(l, 1.0 - wl), (l + 1, wl)] {
                        acc += a * b * c * self.cell(ii, jj, ll, k);
                    }
                }
            }
            curve[k] = acc;
        }
        if da_star >= curve[0] { return 0.0; }            // undershoot: retract
        if da_star <= curve[self.u.n - 1] { return 1.0; } // infeasible: fully open
        for k in 0..self.u.n - 1 {
            if curve[k] >= da_star && da_star >= curve[k + 1] {
                let t = (curve[k] - da_star) / (curve[k] - curve[k + 1]).max(1e-6);
                return self.u.at(k) + t * self.u.step;
            }
        }
        1.0
    }
}

fn pct(v: &mut Vec<f32>, p: f32) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f32 * p).round() as usize]
}

fn main() {
    let atm = Atmosphere::from_pad_pressure(P_PAD).unwrap();
    let u_nom = solve_u_star(&atm, &CoastState::new(800.0, 255.0, 9f32.to_radians()), 1.0,
                             TARGET_APOGEE_M, SOLVER_MAX_PREDICTIONS).u;
    let nom = nominal(&atm, u_nom);
    println!("nominal coast flown at u = {u_nom:.3}; {} samples", nom.len());

    let flight = |th: bool| (Axis::new(10.0, 290.0, 10.0),
        if th { Some(Axis::new(0.0, 45.0, 7.5)) } else { None },
        Axis::new(0.0, 1.0, 0.1), Axis::new(0.6, 1.6, 0.2));
    let (a, b, c, d) = flight(false);
    let t_notilt = Table::build(&atm, &nom, a, b, c, d);
    let (a, b, c, d) = flight(true);
    let t_tilt = Table::build(&atm, &nom, a, b, c, d);
    let t_fine = Table::build(&atm, &nom, Axis::new(10.0, 290.0, 5.0), Some(Axis::new(0.0, 45.0, 2.5)),
                              Axis::new(0.0, 1.0, 0.05), Axis::new(0.6, 1.6, 0.05));

    // ---- random true states, shared by every method ----
    let mut rng = Rng(0x9E3779B97F4A7C15);
    struct St { h: f32, vz: f32, th: f32, s: f32, h0: f32, th0: f32 }
    let mut states = vec![];
    let mut tried = 0;
    while states.len() < N_STATES {
        tried += 1;
        let vz = rng.range(40.0, 280.0);
        let (h0, tan0) = nom_at(&nom, vz);
        let h = h0 + rng.range(-120.0, 120.0);
        let s = rng.range(0.7, 1.4);
        let th = (rng.range(0.5, 2.5) * tan0).atan().min(45f32.to_radians());
        let sol = solve_u_star(&atm, &CoastState::new(h, vz, th), s, TARGET_APOGEE_M, SOLVER_MAX_PREDICTIONS);
        if sol.status == SolveStatus::Interior {
            states.push(St { h, vz, th, s, h0, th0: tan0.atan() });
        }
    }
    println!("{} reachable states scored ({} drawn)\n", states.len(), tried);

    let score = |name: &str, bytes: usize, f: &dyn Fn(&St) -> f32| {
        let mut e: Vec<f32> = states.iter().map(|st| {
            let u = f(st);
            (predict_apogee(&atm, &CoastState::new(st.h, st.vz, st.th), u, st.s) - TARGET_APOGEE_M).abs()
        }).collect();
        let (p50, p95, mx) = (pct(&mut e, 0.5), pct(&mut e, 0.95), pct(&mut e, 1.0));
        println!("{name:<46} {:>7.1} kB  p50 {p50:>5.1} m  p95 {p95:>5.1} m  max {mx:>5.1} m",
                 bytes as f32 / 1000.0);
    };
    let rho = |h: f32| atm.density(h);
    let fold = |st: &St| st.s * rho(st.h) / rho(st.h0);

    println!("Q1  fold (true tilt used; the fine grid isolates fold error from interpolation error)");
    score("    tilt axis, no density fold", t_tilt.bytes(),
          &|st| t_tilt.u_for(st.vz, st.th.to_degrees(), st.s, TARGET_APOGEE_M - st.h));
    score("    tilt axis, density folded into s", t_tilt.bytes(),
          &|st| t_tilt.u_for(st.vz, st.th.to_degrees(), fold(st), TARGET_APOGEE_M - st.h));
    score("    fine grid, no density fold", t_fine.bytes(),
          &|st| t_fine.u_for(st.vz, st.th.to_degrees(), st.s, TARGET_APOGEE_M - st.h));
    score("    fine grid, density folded into s", t_fine.bytes(),
          &|st| t_fine.u_for(st.vz, st.th.to_degrees(), fold(st), TARGET_APOGEE_M - st.h));

    println!("\nQ2  tilt (density fold on in every row)");
    score("    nominal tilt baked in", t_notilt.bytes(),
          &|st| t_notilt.u_for(st.vz, 0.0, fold(st), TARGET_APOGEE_M - st.h));
    score("    + cos(theta_nom)/cos(theta) folded into s", t_notilt.bytes(),
          &|st| t_notilt.u_for(st.vz, 0.0, fold(st) * st.th0.cos() / st.th.cos(), TARGET_APOGEE_M - st.h));
    score("    tilt as a 4th axis (flight grid)", t_tilt.bytes(),
          &|st| t_tilt.u_for(st.vz, st.th.to_degrees(), fold(st), TARGET_APOGEE_M - st.h));
    for (name, vstep, tstep, sstep) in [("    4th axis, s every 0.1", 10.0, 7.5, 0.1),
                                        ("    4th axis, theta every 5 deg, s every 0.1", 10.0, 5.0, 0.1)] {
        let t = Table::build(&atm, &nom, Axis::new(10.0, 290.0, vstep), Some(Axis::new(0.0, 45.0, tstep)),
                             Axis::new(0.0, 1.0, 0.1), Axis::new(0.6, 1.6, sstep));
        score(name, t.bytes(), &|st| t.u_for(st.vz, st.th.to_degrees(), fold(st), TARGET_APOGEE_M - st.h));
    }
    score("    tilt as a 4th axis (fine grid)", t_fine.bytes(),
          &|st| t_fine.u_for(st.vz, st.th.to_degrees(), fold(st), TARGET_APOGEE_M - st.h));
}
