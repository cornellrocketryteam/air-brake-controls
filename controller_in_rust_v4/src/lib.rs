//! v4 airbrakes controller (FDR). CDR architecture: estimate → drag check → predict →
//! solve u* → rate limit → safety gate, re-solved every cycle. Same SensorInput /
//! AirbrakeOutput contract as controller_in_rust_v3, so FSW swaps one crate.
#![cfg_attr(not(feature = "std"), no_std)]

pub mod aero;
pub mod config;
pub mod controller;
pub mod estimator;
pub mod lut;
pub mod predictor;
pub mod types;

pub use controller::{ControllerV4, Strategy};
pub use types::{AirbrakeOutput, Phase, SensorInput};
