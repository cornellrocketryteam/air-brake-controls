//! Step 1 — estimate h, v_z (baro + accel Kalman filter) and attitude (gyro integration).

use crate::config::*;

/// 2-state [h, v_z] Kalman filter. Process input: vertical specific force − g (from the IMU
/// rotated by the attitude estimate). Measurement: baro altitude AGL.
/// Replaces the 5-point slope (σ_v ≈ 6.3·σ_h at 20 Hz) — accel carries the dynamics, baro
/// only has to correct drift.
#[derive(Debug, Clone, Copy)]
pub struct VerticalKf {
    pub h: f32,
    pub v: f32,
    p11: f32,
    p12: f32,
    p22: f32,
    init: bool,
    rejects: u8,
}

impl VerticalKf {
    pub const fn new() -> Self {
        Self { h: 0.0, v: 0.0, p11: 1.0, p12: 0.0, p22: 1.0, init: false, rejects: 0 }
    }

    pub fn predict(&mut self, a_up: f32, dt: f32) {
        if !self.init || dt <= 0.0 || !a_up.is_finite() {
            return;
        }
        self.h += self.v * dt + 0.5 * a_up * dt * dt;
        self.v += a_up * dt;
        let q = KF_SIGMA_ACCEL * KF_SIGMA_ACCEL;
        let (dt2, dt3, dt4) = (dt * dt, dt * dt * dt, dt * dt * dt * dt);
        let p11 = self.p11 + 2.0 * dt * self.p12 + dt2 * self.p22 + 0.25 * q * dt4;
        let p12 = self.p12 + dt * self.p22 + 0.5 * q * dt3;
        let p22 = self.p22 + q * dt2;
        self.p11 = p11;
        self.p12 = p12;
        self.p22 = p22;
    }

    /// Returns false if the sample was rejected (non-finite or failed the innovation gate).
    pub fn update_baro(&mut self, z: f32) -> bool {
        if !z.is_finite() {
            return false;
        }
        if !self.init {
            *self = Self { h: z, v: 0.0, p11: KF_SIGMA_BARO * KF_SIGMA_BARO, p12: 0.0, p22: 1.0, init: true, rejects: 0 };
            return true;
        }
        let r = KF_SIGMA_BARO * KF_SIGMA_BARO;
        let y = z - self.h;
        let s = self.p11 + r;
        if y * y > KF_GATE_SIGMA * KF_GATE_SIGMA * s {
            self.rejects = self.rejects.saturating_add(1);
            if self.rejects >= KF_MAX_CONSECUTIVE_REJECTS {
                // re-anchor: trust baro for h, open up velocity uncertainty so baro can pull v back
                self.h = z;
                self.p11 = KF_SIGMA_BARO * KF_SIGMA_BARO;
                self.p12 = 0.0;
                self.p22 = 400.0; // σ_v = 20 m/s
                self.rejects = 0;
            }
            return false;
        }
        self.rejects = 0;
        let (k1, k2) = (self.p11 / s, self.p12 / s);
        self.h += k1 * y;
        self.v += k2 * y;
        let (p11, p12, p22) = (self.p11, self.p12, self.p22);
        self.p11 = (1.0 - k1) * p11;
        self.p12 = (1.0 - k1) * p12;
        self.p22 = p22 - k2 * p12;
        true
    }

    pub fn is_init(&self) -> bool {
        self.init
    }
}

/// Gyro-integrated attitude, aligned on the pad.
/// Body frame = CRT LV frame (+Z out the nose). World frame: +z up.
///
/// NOTE: integrating at the 20 Hz control rate is only valid with low roll rate. With real
/// roll (hundreds of °/s) this must run at the IMU FIFO rate in FSW, or FSW must hand us
/// the attitude. Tilt is roll-invariant but naive 20 Hz integration under roll is not.
#[derive(Debug, Clone, Copy)]
pub struct Attitude {
    q: [f32; 4], // w, x, y, z  (body → world)
    acc_mean: [f32; 3],
    gyro_mean: [f32; 3],
    pad_samples: u32,
    pad_axis: [f32; 3],
    aligned: bool,
}

impl Attitude {
    pub const fn new() -> Self {
        Self {
            q: [1.0, 0.0, 0.0, 0.0],
            acc_mean: [0.0; 3],
            gyro_mean: [0.0; 3],
            pad_samples: 0,
            pad_axis: [0.0, 0.0, 1.0],
            aligned: false,
        }
    }

    /// Pad phase: average accel (gravity direction) and gyro (bias).
    pub fn pad_sample(&mut self, acc: [f32; 3], gyro_dps: [f32; 3]) {
        if !(acc.iter().chain(gyro_dps.iter()).all(|x| x.is_finite())) {
            return;
        }
        self.pad_samples = self.pad_samples.saturating_add(1);
        let a = if self.pad_samples == 1 { 1.0 } else { 0.05f32.max(1.0 / self.pad_samples as f32) };
        for i in 0..3 {
            self.acc_mean[i] += a * (acc[i] - self.acc_mean[i]);
            self.gyro_mean[i] += a * (gyro_dps[i] - self.gyro_mean[i]);
        }
        self.aligned = false;
    }

    /// Called once on leaving the pad. Needs ≥ 10 pad samples of ~1 g.
    pub fn align(&mut self) -> bool {
        let [ax, ay, az] = self.acc_mean;
        let n = libm::sqrtf(ax * ax + ay * ay + az * az);
        if self.pad_samples < 10 || !(0.8 * G0..=1.2 * G0).contains(&n) {
            return false;
        }
        let (ux, uy, uz) = (ax / n, ay / n, az / n); // "up" in body frame
        // quaternion rotating u → ẑ: normalize(1 + u·ẑ, u × ẑ)
        let mut q = [1.0 + uz, uy, -ux, 0.0];
        let qn = libm::sqrtf(q.iter().map(|x| x * x).sum());
        if qn < 1e-6 {
            return false; // upside down on the pad
        }
        q.iter_mut().for_each(|x| *x /= qn);
        self.q = q;
        self.pad_axis = self.body_z_world();
        self.aligned = true;
        true
    }

    pub fn propagate(&mut self, gyro_dps: [f32; 3], dt: f32) {
        if !self.aligned || dt <= 0.0 || !gyro_dps.iter().all(|x| x.is_finite()) {
            return;
        }
        let w: [f32; 3] = core::array::from_fn(|i| (gyro_dps[i] - self.gyro_mean[i]).to_radians());
        let wn = libm::sqrtf(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        let half = 0.5 * wn * dt;
        let (c, s) = (libm::cosf(half), if wn > 1e-9 { libm::sinf(half) / wn } else { 0.5 * dt });
        let d = [c, s * w[0], s * w[1], s * w[2]];
        let q = self.q;
        let mut r = [
            q[0] * d[0] - q[1] * d[1] - q[2] * d[2] - q[3] * d[3],
            q[0] * d[1] + q[1] * d[0] + q[2] * d[3] - q[3] * d[2],
            q[0] * d[2] - q[1] * d[3] + q[2] * d[0] + q[3] * d[1],
            q[0] * d[3] + q[1] * d[2] - q[2] * d[1] + q[3] * d[0],
        ];
        let n = libm::sqrtf(r.iter().map(|x| x * x).sum());
        r.iter_mut().for_each(|x| *x /= n);
        self.q = r;
    }

    fn body_z_world(&self) -> [f32; 3] {
        let [w, x, y, z] = self.q;
        [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)]
    }

    /// Vertical (world-up) component of a body-frame vector.
    pub fn up_component(&self, f: [f32; 3]) -> f32 {
        let [w, x, y, z] = self.q;
        2.0 * (x * z - w * y) * f[0] + 2.0 * (y * z + w * x) * f[1] + (1.0 - 2.0 * (x * x + y * y)) * f[2]
    }

    pub fn tilt_from_vertical_rad(&self) -> f32 {
        libm::acosf(self.body_z_world()[2].clamp(-1.0, 1.0))
    }

    pub fn tilt_from_launch_rad(&self) -> f32 {
        let b = self.body_z_world();
        let p = self.pad_axis;
        libm::acosf((b[0] * p[0] + b[1] * p[1] + b[2] * p[2]).clamp(-1.0, 1.0))
    }

    pub fn is_aligned(&self) -> bool {
        self.aligned
    }
}

/// Step 3 — measured-vs-model drag scale s (exponentially weighted least squares for one
/// scale factor: s = Σ λᵏ a_meas·a_model / Σ λᵏ a_model²). Absorbs C_D, density and mass
/// errors together, because they all multiply the same drag deceleration.
#[derive(Debug, Clone, Copy)]
pub struct DragCheck {
    num: f32,
    den: f32,
    pub s: f32,
    pub samples: u32,
}

impl DragCheck {
    pub const fn new() -> Self {
        let w = S_PRIOR_SAMPLES * 100.0; // prior: S_PRIOR_SAMPLES samples at 10 m/s², s = 1
        Self { num: w, den: w, s: 1.0, samples: 0 }
    }

    pub fn update(&mut self, a_meas: f32, a_model: f32) -> f32 {
        if !(a_meas.is_finite() && a_model.is_finite()) || a_model < S_GATE_DECEL {
            return self.s;
        }
        // per-sample ratio clamp: one glitch sample cannot drag s outside its bounds
        let a_meas = a_meas.clamp(S_MIN * a_model, S_MAX * a_model);
        self.num = S_FORGET * self.num + a_meas * a_model;
        self.den = S_FORGET * self.den + a_model * a_model;
        self.s = (self.num / self.den).clamp(S_MIN, S_MAX);
        self.samples += 1;
        self.s
    }
}
