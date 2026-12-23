//! PyO3 shim: exposes the unmodified flight crate to Python for SITL and LUT generation.
use controller_in_rust_v4::{aero::Atmosphere, predictor, ControllerV4, Strategy};
use controller_in_rust_v3::AirbrakeSystem;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

// v3 and v4 each define their own (identical) SensorInput and Phase, and Rust treats
// them as different types, so this builds whichever crate's struct is named by $k.
macro_rules! sensor_input {
    ($k:ident, $time:expr, $altitude:expr, $vel_d:expr, $p:expr, $g:expr, $a:expr, $phase:expr) => {{
        let phase = match $phase { 0 => $k::Phase::Pad, 1 => $k::Phase::Boost, _ => $k::Phase::Coast };
        $k::SensorInput { time: $time, altitude: $altitude, vel_d: $vel_d, reference_pressure: $p,
                          gyro_x: $g.0, gyro_y: $g.1, gyro_z: $g.2,
                          accel_x: $a.0, accel_y: $a.1, accel_z: $a.2, phase }
    }};
}

/// mode: "old" (AirbrakeSystem on main), "predictor", "lut3d", "lut2d"
#[pyclass(unsendable)]
struct Controller { old: Option<AirbrakeSystem>, v4: Option<ControllerV4> }

#[pymethods]
impl Controller {
    #[new]
    fn new(mode: &str) -> PyResult<Self> {
        let s = match mode {
            "old" => return Ok(Self { old: Some(AirbrakeSystem::new()), v4: None }),
            "predictor" => Strategy::Predictor, "lut3d" => Strategy::Lut3d, "lut2d" => Strategy::Lut2d,
            _ => return Err(PyValueError::new_err("mode")),
        };
        Ok(Self { old: None, v4: Some(ControllerV4::new(s)) })
    }
    /// accel m/s² (body, CRT LV frame), gyro deg/s. Returns (deployment, predicted_apogee, v_used, tilt_used).
    #[allow(clippy::too_many_arguments)]
    fn execute(&mut self, time: f32, altitude: f32, vel_d: f32, p_ref: f32, gyro: (f32, f32, f32),
               accel: (f32, f32, f32), phase: u8) -> (f32, f32, f32, f32) {
        if let Some(c) = self.old.as_mut() {
            let o = c.execute(&sensor_input!(controller_in_rust_v3, time, altitude, vel_d, p_ref, gyro, accel, phase));
            (o.deployment, o.predicted_apogee, o.velocity_used, o.tilt_used)
        } else {
            let o = self.v4.as_mut().unwrap()
                .execute(&sensor_input!(controller_in_rust_v4, time, altitude, vel_d, p_ref, gyro, accel, phase));
            (o.deployment, o.predicted_apogee, o.velocity_used, o.tilt_used)
        }
    }
    #[pyo3(signature = (t_k=None))]
    fn set_pad_temperature(&mut self, t_k: Option<f32>) { if let Some(c) = self.v4.as_mut() { c.set_pad_temperature(t_k) } }
    fn set_tilt_limit(&mut self, deg: f32) { if let Some(c) = self.v4.as_mut() { c.tilt_limit_deg = deg } }
    /// (h_est, v_est, tilt_deg, tilt_launch_deg, s, u_star, u_model, predictions, armed, burnout, fault)
    fn debug(&self) -> (f32, f32, f32, f32, f32, f32, f32, u8, bool, bool, String) {
        match &self.v4 {
            None => (0., 0., 0., 0., 1., 0., 0., 0, false, false, String::new()),
            Some(c) => { let d = c.dbg;
                (d.h_est, d.v_est, d.tilt_deg, d.tilt_from_launch_deg, d.s, d.u_star, d.u_model, d.predictions,
                 d.armed, d.burnout_confirmed, format!("{:?}", d.fault)) }
        }
    }
}

#[pyfunction]
#[pyo3(signature = (p_pad, h, vz, tilt_deg, u, s, retract_tilt_deg=f32::INFINITY))]
fn predict_apogee(p_pad: f32, h: f32, vz: f32, tilt_deg: f32, u: f32, s: f32, retract_tilt_deg: f32) -> f32 {
    let atm = Atmosphere::from_pad_pressure(p_pad).unwrap();
    let mut st = predictor::CoastState::new(h, vz, tilt_deg.to_radians());
    st.retract_tilt_rad = retract_tilt_deg.to_radians();
    predictor::predict_apogee(&atm, &st, u, s)
}

/// returns (u, apogee_at_u, predictions, status)
#[pyfunction]
#[pyo3(signature = (p_pad, h, vz, tilt_deg, s, target, max_pred, retract_tilt_deg=f32::INFINITY))]
fn solve_u_star(p_pad: f32, h: f32, vz: f32, tilt_deg: f32, s: f32, target: f32, max_pred: u8, retract_tilt_deg: f32) -> (f32, f32, u8, String) {
    let atm = Atmosphere::from_pad_pressure(p_pad).unwrap();
    let mut st = predictor::CoastState::new(h, vz, tilt_deg.to_radians());
    st.retract_tilt_rad = retract_tilt_deg.to_radians();
    let r = predictor::solve_u_star(&atm, &st, s, target, max_pred);
    (r.u, r.apogee, r.predictions, format!("{:?}", r.status))
}

#[pymodule]
fn abpy(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Controller>()?;
    m.add_function(wrap_pyfunction!(predict_apogee, m)?)?;
    m.add_function(wrap_pyfunction!(solve_u_star, m)?)?;
    Ok(())
}
