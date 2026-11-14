//! CDR controller logic, steps 1–7, with step 4/5 swappable for the answer-table approach.
//! Same `SensorInput` / `AirbrakeOutput` contract as `AirbrakeSystem`, so FSW swaps one type.

use crate::aero::{noaa_altitude, noaa_pressure, Atmosphere};
use crate::config::*;
use crate::estimator::{Attitude, DragCheck, VerticalKf};
use crate::lut;
use crate::predictor::{predict_apogee, solve_u_star, CoastState, SolveStatus};
use crate::types::{AirbrakeOutput, Phase, SensorInput};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    /// Approach 1 (CDR): drag table + onboard predictor + solver, re-solved every cycle.
    Predictor,
    /// Approach 2: offline answer table u*(h, v_z, s), with the measured-drag dimension.
    Lut3d,
    /// Approach 2 without correction: u*(h, v_z) at s = 1 (fully frozen table).
    Lut2d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    None,
    StaleTime,
    BadPadPressure,
    PredictorNonFinite,
}

#[derive(Debug, Clone, Copy)]
pub struct Debug {
    pub v_est: f32,
    pub h_est: f32,
    pub tilt_deg: f32,
    pub tilt_from_launch_deg: f32,
    pub s: f32,
    pub u_star: f32,
    pub u_model: f32,
    pub predictions: u8,
    pub status: Option<SolveStatus>,
    pub burnout_confirmed: bool,
    pub armed: bool,
    pub fault: Fault,
}

pub struct ControllerV4 {
    strategy: Strategy,
    kf: VerticalKf,
    att: Attitude,
    drag: DragCheck,
    atm: Option<Atmosphere>,
    last_time: Option<f32>,
    stale: u8,
    left_pad: bool,
    burnout_count: u8,
    burnout_time: Option<f32>,
    u_cmd: f32,
    u_model: f32,
    fault: Fault,
    last_good_acc: [f32; 3],
    pad_temp_k: Option<f32>,
    target_h: f32,
    /// retract when the body axis is more than this far from the pad axis (CDR: 30°)
    pub tilt_limit_deg: f32,
    pub dbg: Debug,
}

impl ControllerV4 {
    pub fn new(strategy: Strategy) -> Self {
        Self {
            strategy,
            kf: VerticalKf::new(),
            att: Attitude::new(),
            drag: DragCheck::new(),
            atm: None,
            last_time: None,
            stale: 0,
            left_pad: false,
            burnout_count: 0,
            burnout_time: None,
            u_cmd: 0.0,
            u_model: 0.0,
            fault: Fault::None,
            last_good_acc: [0.0, 0.0, G0],
            pad_temp_k: None,
            target_h: TARGET_APOGEE_M,
            tilt_limit_deg: MAX_TILT_FROM_LAUNCH_DEG,
            dbg: Debug {
                v_est: 0.0,
                h_est: 0.0,
                tilt_deg: 0.0,
                tilt_from_launch_deg: 0.0,
                s: 1.0,
                u_star: 0.0,
                u_model: 0.0,
                predictions: 0,
                status: None,
                burnout_confirmed: false,
                armed: false,
                fault: Fault::None,
            },
        }
    }

    /// Launch-day pad air temperature (K), set on the pad (ground station / config). With it,
    /// baro altitude is converted to true height and the target to the pressure level the
    /// scoring altimeter calls 10,000 ft, so the physics and the score agree on a hot day.
    /// Ignored by the LUT strategies (their table is frozen at the generation atmosphere).
    pub fn set_pad_temperature(&mut self, t_k: Option<f32>) {
        self.pad_temp_k = t_k;
        self.atm = None;
    }

    pub fn execute(&mut self, i: &SensorInput) -> AirbrakeOutput {
        // ---- time base: must be monotonic and advancing (catches the GPS-clock bug) ----------
        let dt = match self.last_time {
            None => 0.0,
            Some(t0) => {
                let d = i.time - t0;
                if !d.is_finite() || d <= 0.0 {
                    self.stale = self.stale.saturating_add(1);
                    if self.stale >= MAX_STALE_TIME_CYCLES {
                        self.fault = Fault::StaleTime;
                    }
                    0.0
                } else {
                    self.stale = 0;
                    d.min(MAX_DT_S)
                }
            }
        };
        if dt > 0.0 || self.last_time.is_none() {
            self.last_time = Some(i.time);
        }

        let t_pad = if self.strategy == Strategy::Predictor { self.pad_temp_k } else { None };
        if self.atm.is_none() || i.phase == Phase::Pad {
            self.atm = Atmosphere::from_pad(i.reference_pressure, t_pad);
        }
        // FSW altitude → pressure → height in our atmosphere (identity when t_pad is None),
        // and the target as the pressure level a standard-atmosphere altimeter calls TARGET.
        let h_pad_noaa = noaa_altitude(i.reference_pressure);
        let (baro_h, target_h) = match self.atm {
            Some(a) => (
                a.height_of_pressure(noaa_pressure(i.altitude + h_pad_noaa)),
                a.height_of_pressure(noaa_pressure(TARGET_APOGEE_M + h_pad_noaa)),
            ),
            None => (i.altitude, TARGET_APOGEE_M),
        };
        self.target_h = target_h;
        let raw = [i.accel_x, i.accel_y, i.accel_z];
        let acc_ok = raw.iter().all(|a| a.is_finite() && libm::fabsf(*a) <= ACCEL_MAX_M_S2);
        if acc_ok {
            self.last_good_acc = raw;
        }
        let acc = self.last_good_acc; // hold last plausible sample through a glitch
        let gyro = [i.gyro_x, i.gyro_y, i.gyro_z];

        // ---- 1 · estimate --------------------------------------------------------------------
        if i.phase == Phase::Pad {
            if acc_ok {
                self.att.pad_sample(raw, gyro);
            }
        } else {
            if !self.left_pad {
                self.left_pad = true;
                self.att.align();
            }
            self.att.propagate(gyro, dt);
        }
        let f_up = if self.att.is_aligned() { self.att.up_component(acc) } else { acc[2] };
        self.kf.predict(f_up - G_LOCAL, dt);
        self.kf.update_baro(baro_h);
        let tilt = if self.att.is_aligned() { self.att.tilt_from_vertical_rad() } else { 0.0 };
        let tilt_launch = if self.att.is_aligned() { self.att.tilt_from_launch_rad() } else { 0.0 };
        let (h, vz) = (self.kf.h, self.kf.v);

        // burnout seen in the accelerometer, independent of FSW's MAV timer (DTEG 7.4.1)
        if i.phase == Phase::Coast && self.burnout_time.is_none() {
            if acc_ok && raw[2] < BURNOUT_ACCEL_M_S2 {
                self.burnout_count = self.burnout_count.saturating_add(1);
                if self.burnout_count >= BURNOUT_CONFIRM_CYCLES {
                    self.burnout_time = Some(i.time);
                }
            } else {
                self.burnout_count = 0;
            }
        }

        // ---- 2 · actuator model (where the flaps actually are, one cycle behind) ------------
        let step = MECH_RATE_PER_S * dt;
        self.u_model += (self.u_cmd - self.u_model).clamp(-step, step);

        // ---- 3 · drag check ------------------------------------------------------------------
        let Some(atm) = self.atm else {
            self.fault = Fault::BadPadPressure;
            return self.finish(0.0, dt, h, vz, tilt, tilt_launch, f32::NAN);
        };
        let settled = self.burnout_time.map_or(false, |t| i.time - t >= S_SETTLE_S);
        if settled && acc_ok && vz > 0.0 {
            let v_air = vz / libm::cosf(tilt.min(PREDICTOR_MAX_TILT_DEG.to_radians()));
            let a_model = atm.k_drag(h, v_air, self.u_model, 1.0) * v_air * v_air;
            self.drag.update(-raw[2], a_model);
        }
        let s = self.drag.s;

        // ---- 7 (gate, evaluated first so we skip work when retracting) -----------------------
        let armed = i.phase == Phase::Coast
            && self.burnout_time.is_some()
            && vz > 0.0
            && self.fault == Fault::None
            && i.altitude.is_finite()
            && tilt_launch.to_degrees() <= self.tilt_limit_deg;
        self.dbg.armed = armed;
        if !armed {
            return self.finish(0.0, dt, h, vz, tilt, tilt_launch, f32::NAN);
        }

        // ---- 4 + 5 · predict and solve, or look up ------------------------------------------
        // where (in tilt-from-vertical terms) the gate below will fire, assuming the gravity turn
        // continues in the current plane
        let retract_tilt_rad = if self.att.is_aligned() {
            tilt + (self.tilt_limit_deg.to_radians() - tilt_launch)
        } else {
            f32::INFINITY
        };
        let st = CoastState { h_agl: h, vz, tilt_rad: tilt, retract_tilt_rad };
        let (u_star, predicted) = match self.strategy {
            Strategy::Predictor => {
                let sol = solve_u_star(&atm, &st, s, target_h, SOLVER_MAX_PREDICTIONS);
                self.dbg.predictions = sol.predictions;
                self.dbg.status = Some(sol.status);
                if sol.status == SolveStatus::Fault {
                    self.fault = Fault::PredictorNonFinite;
                    return self.finish(0.0, dt, h, vz, tilt, tilt_launch, f32::NAN);
                }
                let u = if sol.status == SolveStatus::Interior && sol.authority < HOLD_BELOW_AUTHORITY_M {
                    self.u_cmd // too little authority left for u* to mean anything: hold
                } else {
                    sol.u
                };
                // telemetry: apogee if we just hold where the flaps are now
                (u, predict_apogee(&atm, &st, self.u_model, s))
            }
            Strategy::Lut3d => (lut::lookup(h, vz, s), f32::NAN),
            Strategy::Lut2d => (lut::lookup(h, vz, 1.0), f32::NAN),
        };
        self.finish(u_star, dt, h, vz, tilt, tilt_launch, predicted)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(&mut self, target: f32, dt: f32, h: f32, vz: f32, tilt: f32, tilt_launch: f32, predicted: f32) -> AirbrakeOutput {
        // ---- 6 · rate limit ------------------------------------------------------------------
        let step = MAX_RATE_PER_S * dt;
        let target = if target.is_finite() { target.clamp(0.0, 1.0) } else { 0.0 };
        self.u_cmd = (self.u_cmd + (target - self.u_cmd).clamp(-step, step)).clamp(0.0, 1.0);

        self.dbg.v_est = vz;
        self.dbg.h_est = h;
        self.dbg.tilt_deg = tilt.to_degrees();
        self.dbg.tilt_from_launch_deg = tilt_launch.to_degrees();
        self.dbg.s = self.drag.s;
        self.dbg.u_star = target;
        self.dbg.u_model = self.u_model;
        self.dbg.burnout_confirmed = self.burnout_time.is_some();
        self.dbg.fault = self.fault;

        let predicted_apogee = if predicted.is_finite() { predicted } else { -1.0 };
        AirbrakeOutput {
            deployment: self.u_cmd,
            predicted_apogee,
            error: if predicted.is_finite() { predicted - self.target_h } else { 0.0 },
            velocity_used: vz,
            tilt_used: tilt.to_degrees(),
        }
    }
}
