//! Step 4 (predict apogee, u held fixed) and step 5 (solve for u*).
//!
//! # Why this is closed-form per bin
//! Point-mass coast, drag along the airspeed vector V (tilt θ from vertical, v_z = V·cosθ):
//!
//!   dv_z/dt = −g − K·V·v_z,     K = s·ρ·C_D·A / (2m)
//!
//! Change variable from t to h (dh = v_z dt) and write w = v_z²:
//!
//!   dw/dh = −2g − 2·K_eff·w,    K_eff = K·V/v_z
//!
//! That is a FIRST-ORDER LINEAR ODE in w. With K_eff constant it integrates exactly:
//!
//!   Δh = ln[(w₁ + g/K_eff) / (w₂ + g/K_eff)] / (2·K_eff)
//!
//! ρ(h), C_D(Mach) and V/v_z all vary, so we cut the coast into velocity bins (BIN_DV wide),
//! hold K_eff at each bin's midpoint (ρ re-evaluated at mid-bin height with one corrector
//! pass) and sum the exact per-bin heights. Horizontal airspeed decays analytically too:
//! dv_x/dh = −K_eff·v_x ⇒ v_x ← v_x·exp(−K_eff·Δh).
//!
//! Checked against RK4 of the same equations: < 1 m difference, ~25 bins at coast start.

use crate::aero::Atmosphere;
use crate::config::*;

#[derive(Debug, Clone, Copy)]
pub struct CoastState {
    pub h_agl: f32,
    /// vertical speed, m/s, up positive
    pub vz: f32,
    /// angle of the airspeed vector (≈ body axis) from vertical, rad
    pub tilt_rad: f32,
    /// Tilt from vertical at which the safety gate will retract the flaps (gravity turn keeps
    /// growing tilt). Bins past it are flown at u = 0. f32::INFINITY = no gate.
    pub retract_tilt_rad: f32,
}

impl CoastState {
    pub fn new(h_agl: f32, vz: f32, tilt_rad: f32) -> Self {
        Self { h_agl, vz, tilt_rad, retract_tilt_rad: f32::INFINITY }
    }
}

#[inline]
fn bin_height(k_eff: f32, v_hi: f32, v_lo: f32) -> f32 {
    let dw = v_hi * v_hi - v_lo * v_lo;
    if k_eff < 1e-9 {
        return dw / (2.0 * G_LOCAL); // drag-free limit
    }
    let denom = v_lo * v_lo + G_LOCAL / k_eff;
    libm::log1pf(dw / denom) / (2.0 * k_eff)
}

/// Predicted apogee (m AGL) if the flaps are held at `u` for the rest of coast.
/// Returns NaN on non-finite input; returns h if already descending.
pub fn predict_apogee(atm: &Atmosphere, st: &CoastState, u: f32, s: f32) -> f32 {
    if !(st.h_agl.is_finite() && st.vz.is_finite() && st.tilt_rad.is_finite() && u.is_finite() && s.is_finite()) {
        return f32::NAN;
    }
    if st.vz <= 0.0 {
        return st.h_agl;
    }
    let tilt = st.tilt_rad.clamp(0.0, PREDICTOR_MAX_TILT_DEG.to_radians());
    let mut vx = st.vz * libm::tanf(tilt);
    let mut h = st.h_agl;
    let mut v_hi = st.vz;

    for _ in 0..MAX_BINS {
        if v_hi <= 0.0 {
            break;
        }
        let v_lo = (v_hi - BIN_DV).max(0.0);
        let v_mid = 0.5 * (v_hi + v_lo);
        let v_air = libm::sqrtf(v_mid * v_mid + vx * vx);
        let ratio = v_air / v_mid;
        let u = if libm::atan2f(vx, v_mid) > st.retract_tilt_rad { 0.0 } else { u };
        // predictor: ρ at bin entry; corrector: ρ at mid-bin height
        let dh0 = bin_height(atm.k_drag(h, v_air, u, s) * ratio, v_hi, v_lo);
        let k_eff = atm.k_drag(h + 0.5 * dh0, v_air, u, s) * ratio;
        let dh = bin_height(k_eff, v_hi, v_lo);
        h += dh;
        vx *= libm::expf(-k_eff * dh);
        v_hi = v_lo;
    }
    if v_hi > 0.0 {
        // Only reachable above MAX_BINS·BIN_DV (480 m/s): finish drag-free (overestimates →
        // commands more brake, the safe direction for the target).
        h += v_hi * v_hi / (2.0 * G_LOCAL);
    }
    h
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveStatus {
    /// u* inside (0, 1)
    Interior,
    /// even fully retracted we fall short → u* = 0
    Undershoot,
    /// even fully open we overshoot → u* = 1 (log as INFEASIBLE)
    Infeasible,
    /// predictor returned non-finite
    Fault,
}

#[derive(Debug, Clone, Copy)]
pub struct Solution {
    pub u: f32,
    /// predicted apogee at the returned u
    pub apogee: f32,
    pub predictions: u8,
    pub status: SolveStatus,
    /// apogee(u=0) − apogee(u=1) when both were evaluated, else NaN
    pub authority: f32,
}

/// Find u ∈ [0,1] with predict_apogee(u) = target.
///
/// Apogee is strictly decreasing in u (more C_D ⇒ larger K_eff in every bin ⇒ smaller Δh), so
/// [0,1] always brackets the root when it exists. Illinois (bracketed false position) keeps the
/// bracket, so it cannot diverge; it uses at most `max_predictions` predictor calls.
pub fn solve_u_star(atm: &Atmosphere, st: &CoastState, s: f32, target: f32, max_predictions: u8) -> Solution {
    let f = |u: f32| predict_apogee(atm, st, u, s) - target;
    let fault = |n| Solution { u: 0.0, apogee: f32::NAN, predictions: n, status: SolveStatus::Fault, authority: f32::NAN };

    let (mut a, mut fa) = (0.0f32, f(0.0));
    if !fa.is_finite() {
        return fault(1);
    }
    if fa <= 0.0 {
        return Solution { u: 0.0, apogee: fa + target, predictions: 1, status: SolveStatus::Undershoot, authority: f32::NAN };
    }
    let (mut b, mut fb) = (1.0f32, f(1.0));
    if !fb.is_finite() {
        return fault(2);
    }
    if fb >= 0.0 {
        return Solution { u: 1.0, apogee: fb + target, predictions: 2, status: SolveStatus::Infeasible, authority: fa - fb };
    }
    let authority = fa - fb;
    let mut n: u8 = 2;
    let mut side: i8 = 0;
    let (mut best_u, mut best_f) = if fa < -fb { (a, fa) } else { (b, fb) };
    while n < max_predictions {
        let c = ((a * fb - b * fa) / (fb - fa)).clamp(a.min(b), a.max(b));
        let fc = f(c);
        n += 1;
        if !fc.is_finite() {
            return fault(n);
        }
        if libm::fabsf(fc) < libm::fabsf(best_f) {
            best_u = c;
            best_f = fc;
        }
        if libm::fabsf(fc) < SOLVER_TOL_M {
            break;
        }
        if fc > 0.0 {
            // same sign as f(a): move a
            a = c;
            fa = fc;
            if side == 1 {
                fb *= 0.5;
            }
            side = 1;
        } else {
            b = c;
            fb = fc;
            if side == -1 {
                fa *= 0.5;
            }
            side = -1;
        }
    }
    Solution { u: best_u, apogee: best_f + target, predictions: n, status: SolveStatus::Interior, authority }
}
