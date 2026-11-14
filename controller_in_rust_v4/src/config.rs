//! Every number the v4 controller depends on, in one place.
//! Values marked PLACEHOLDER must be replaced before flight.

use core::f32::consts::PI;

// ---- Mission -------------------------------------------------------------------------------
pub const TARGET_APOGEE_M: f32 = 3048.0; // 10,000 ft AGL

// ---- Vehicle (coast) -----------------------------------------------------------------------
pub const MASS_KG: f32 = 52.62; // PLACEHOLDER — final weigh-in mass after burnout
pub const REF_DIAMETER_M: f32 = 0.1524; // 6 in body; C_D table is on this reference area
pub const REF_AREA_M2: f32 = PI * 0.25 * REF_DIAMETER_M * REF_DIAMETER_M;

// ---- Physics -------------------------------------------------------------------------------
/// Local gravity for the dynamics. Midland TX (31.9° N) at ~1.5–4 km MSL ≈ 9.786–9.792.
pub const G_LOCAL: f32 = 9.789;
/// ISA constants (G0 only appears in the barometric exponent, by definition of geopotential).
pub const G0: f32 = 9.80665;
pub const R_AIR: f32 = 287.05;
pub const LAPSE_K_PER_M: f32 = 0.0065;
pub const GAMMA_AIR: f32 = 1.4;

// ---- Drag table: C_D(M, u) = C_D0(M) + k(M)·u^n, on REF_AREA_M2 ---------------------------
// PLACEHOLDER — CDR slide values (rows 0, .05, .60, .65, .90); rows between are linear fill.
// Replace with Charlie's CFD fit. Row i is Mach = i·MACH_STEP.
pub const MACH_STEP: f32 = 0.05;
pub const CD_ROWS: usize = 20;
pub const CD0_ROWS: [f32; CD_ROWS] = [
    0.5000, 0.5000, 0.5018, 0.5036, 0.5055, 0.5073, 0.5091, 0.5109, 0.5127, 0.5145, //
    0.5164, 0.5182, 0.5200, 0.5400, 0.5720, 0.6040, 0.6360, 0.6680, 0.7000, 0.7000,
];
pub const K_ROWS: [f32; CD_ROWS] = [
    0.9000, 0.9000, 0.9027, 0.9055, 0.9082, 0.9109, 0.9136, 0.9164, 0.9191, 0.9218, //
    0.9245, 0.9273, 0.9300, 0.9500, 0.9700, 0.9900, 1.0100, 1.0300, 1.0500, 1.0500,
];
pub const N_EXP: f32 = 1.0;

// ---- Predictor / solver --------------------------------------------------------------------
/// Width of one velocity bin. 10 m/s and 25 m/s agree to < 1 m (see FDR notes).
pub const BIN_DV: f32 = 10.0;
/// Hard bound on bins → bounded runtime. 48 × 10 m/s = 480 m/s, above any coast speed.
pub const MAX_BINS: usize = 48;
/// Tilt is clamped here inside the predictor (v_x = v_z·tan(tilt) blows up near 90°).
pub const PREDICTOR_MAX_TILT_DEG: f32 = 70.0;
pub const SOLVER_MAX_PREDICTIONS: u8 = 6;
pub const SOLVER_TOL_M: f32 = 0.5;
/// When the remaining authority (apogee at u=0 minus apogee at u=1) drops below this, the
/// inversion is ill-conditioned (∂apogee/∂u → 0 near apogee) and u* chatters on noise:
/// hold the current command instead.
pub const HOLD_BELOW_AUTHORITY_M: f32 = 5.0;

// ---- Actuation -----------------------------------------------------------------------------
pub const MAX_RATE_PER_S: f32 = 2.0; // command slew limit (CDR)
/// Model of the real mechanism (what moteus actually achieves). PLACEHOLDER — measure on bench.
pub const MECH_RATE_PER_S: f32 = 2.0;

// ---- Drag check (measured-vs-model scale s) ------------------------------------------------
pub const S_MIN: f32 = 0.5;
pub const S_MAX: f32 = 2.0;
/// Per-sample forgetting factor; 0.99 at 20 Hz ≈ 5 s memory.
pub const S_FORGET: f32 = 0.99;
/// Prior weight, in samples of a 10 m/s² model deceleration, pulling s toward 1 early on.
pub const S_PRIOR_SAMPLES: f32 = 5.0;
/// Only learn s when the model drag decel exceeds this (signal ≫ IMU bias).
pub const S_GATE_DECEL: f32 = 2.0;
/// Ignore this long after burnout is confirmed (tail-off, MAV close transient).
pub const S_SETTLE_S: f32 = 0.3;

// ---- Safety --------------------------------------------------------------------------------
/// CDR: retract if > 30° from launch elevation. Measured from the pad body axis.
pub const MAX_TILT_FROM_LAUNCH_DEG: f32 = 30.0;
/// Burnout must be seen in the accelerometer (axial specific force below this) for this many
/// consecutive cycles before any deployment, independent of FSW's phase timer.
pub const BURNOUT_ACCEL_M_S2: f32 = -1.0;
pub const BURNOUT_CONFIRM_CYCLES: u8 = 3;
/// Time base must advance; this many non-advancing cycles in a row latches a fault.
pub const MAX_STALE_TIME_CYCLES: u8 = 3;
pub const MAX_DT_S: f32 = 0.5;

// ---- Vertical Kalman filter ----------------------------------------------------------------
pub const KF_SIGMA_ACCEL: f32 = 1.0; // m/s², covers attitude error + accel bias
pub const KF_SIGMA_BARO: f32 = 0.5; // m
pub const KF_GATE_SIGMA: f32 = 5.0; // reject baro samples with |innovation| > 5σ
/// After this many consecutive rejected baro samples, re-anchor h to baro and inflate P
/// (prevents permanent lock-out after one bad IMU sample diverges the state).
pub const KF_MAX_CONSECUTIVE_REJECTS: u8 = 10;
/// LSM6DSOX full scale is ±16 g; anything beyond is a glitch, not physics.
pub const ACCEL_MAX_M_S2: f32 = 16.0 * 9.80665;
