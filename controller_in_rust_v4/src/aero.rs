//! Drag table and pad-referenced atmosphere.

use crate::config::*;

/// C_D(M, u) = C_D0(M) + k(M)·u^n, linear interpolation in Mach, clamped at the table ends.
pub fn cd(mach: f32, u: f32) -> f32 {
    let x = (mach / MACH_STEP).clamp(0.0, (CD_ROWS - 1) as f32);
    let i = (x as usize).min(CD_ROWS - 2);
    let f = x - i as f32;
    let cd0 = CD0_ROWS[i] + f * (CD0_ROWS[i + 1] - CD0_ROWS[i]);
    let k = K_ROWS[i] + f * (K_ROWS[i + 1] - K_ROWS[i]);
    let u = u.clamp(0.0, 1.0);
    let un = if N_EXP == 1.0 { u } else { libm::powf(u, N_EXP) };
    cd0 + k * un
}

/// Troposphere (constant lapse rate) anchored to the measured pad pressure and, if known,
/// the launch-day pad air temperature. Without a pad temperature it falls back to the ISA
/// temperature at the pad's pressure altitude; then all heights are *indicated* (what a
/// standard-atmosphere altimeter reads), which on a hot day are ~ΔT/T smaller than real ones.
#[derive(Debug, Clone, Copy)]
pub struct Atmosphere {
    p0: f32,
    t0: f32,
    rho0: f32,
}

/// FSW's baro altitude (bmp390.rs: NOAA formula vs 101325 Pa) and its inverse.
pub fn noaa_altitude(p: f32) -> f32 {
    44_330.0 * (1.0 - libm::powf(p / 101_325.0, 0.190_295))
}
pub fn noaa_pressure(h: f32) -> f32 {
    101_325.0 * libm::powf((1.0 - h / 44_330.0).max(1e-3), 1.0 / 0.190_295)
}

const RHO_EXP: f32 = G0 / (R_AIR * LAPSE_K_PER_M) - 1.0;

impl Atmosphere {
    pub fn from_pad_pressure(p_pad: f32) -> Option<Self> {
        Self::from_pad(p_pad, None)
    }

    pub fn from_pad(p_pad: f32, t_pad_k: Option<f32>) -> Option<Self> {
        if !p_pad.is_finite() || !(30_000.0..=110_000.0).contains(&p_pad) {
            return None;
        }
        let t0 = match t_pad_k {
            Some(t) if t.is_finite() && (230.0..=330.0).contains(&t) => t,
            _ => 288.15 * libm::powf(p_pad / 101_325.0, R_AIR * LAPSE_K_PER_M / G0),
        };
        Some(Self { p0: p_pad, t0, rho0: p_pad / (R_AIR * t0) })
    }

    /// Height above the pad of pressure level p in this atmosphere.
    pub fn height_of_pressure(&self, p: f32) -> f32 {
        (self.t0 / LAPSE_K_PER_M) * (1.0 - libm::powf(p / self.p0, R_AIR * LAPSE_K_PER_M / G0))
    }

    #[inline]
    pub fn temperature(&self, h_agl: f32) -> f32 {
        (self.t0 - LAPSE_K_PER_M * h_agl).max(150.0)
    }

    #[inline]
    pub fn density(&self, h_agl: f32) -> f32 {
        self.rho0 * libm::powf(self.temperature(h_agl) / self.t0, RHO_EXP)
    }

    #[inline]
    pub fn speed_of_sound(&self, h_agl: f32) -> f32 {
        libm::sqrtf(GAMMA_AIR * R_AIR * self.temperature(h_agl))
    }

    /// Drag deceleration per unit airspeed² at (h, V, u), scaled by s: a_drag = K·V².
    #[inline]
    pub fn k_drag(&self, h_agl: f32, v_air: f32, u: f32, s: f32) -> f32 {
        let mach = v_air / self.speed_of_sound(h_agl);
        s * self.density(h_agl) * cd(mach, u) * REF_AREA_M2 / (2.0 * MASS_KG)
    }
}
