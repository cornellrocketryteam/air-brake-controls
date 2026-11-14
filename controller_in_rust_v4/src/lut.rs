//! Approach 2 — "answer table": u*(h, v_z, s), generated OFFLINE, trilinear lookup onboard.
//!
//! The table is produced by `sitl/gen_lut.py`, which runs the same coast physics as the
//! onboard predictor (with a nominal tilt-vs-v_z profile baked in, since tilt is not a table
//! dimension) and solves for u* at every grid point. Stored as u16 (u·65535), little-endian,
//! index = (ih·NV + iv)·NS + is.
//!
//! Anything that is not a dimension (target, mass, tilt, site atmosphere, C_D table) is frozen
//! at generation time; changing it means regenerating and reflashing.

pub const H_MIN: f32 = 0.0;
pub const H_STEP: f32 = 50.0;
pub const NH: usize = 64; // 0 … 3150 m AGL
pub const V_MIN: f32 = 0.0;
pub const V_STEP: f32 = 5.0;
pub const NV: usize = 66; // 0 … 325 m/s
pub const S_MIN: f32 = 0.5;
pub const S_STEP: f32 = 0.1;
pub const NS: usize = 16; // 0.5 … 2.0
pub const N_CELLS: usize = NH * NV * NS;

const TABLE: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/lut/ustar_h_v_s.bin"));
const _: () = assert!(TABLE.len() == N_CELLS * 2, "LUT size does not match grid — regenerate");

pub const TABLE_BYTES: usize = TABLE.len();

#[inline]
fn at(ih: usize, iv: usize, is: usize) -> f32 {
    let i = 2 * ((ih * NV + iv) * NS + is);
    u16::from_le_bytes([TABLE[i], TABLE[i + 1]]) as f32 * (1.0 / 65535.0)
}

#[inline]
fn axis(x: f32, min: f32, step: f32, n: usize) -> (usize, f32) {
    let t = ((x - min) / step).clamp(0.0, (n - 1) as f32);
    let i = (t as usize).min(n - 2);
    (i, t - i as f32)
}

/// u* for state (h AGL, v_z, s). Inputs outside the grid are clamped to its edge.
pub fn lookup(h: f32, vz: f32, s: f32) -> f32 {
    if !(h.is_finite() && vz.is_finite() && s.is_finite()) {
        return 0.0;
    }
    let (ih, fh) = axis(h, H_MIN, H_STEP, NH);
    let (iv, fv) = axis(vz, V_MIN, V_STEP, NV);
    let (is, fs) = axis(s, S_MIN, S_STEP, NS);
    let mut acc = 0.0;
    for (dh, wh) in [(0, 1.0 - fh), (1, fh)] {
        for (dv, wv) in [(0, 1.0 - fv), (1, fv)] {
            for (ds, ws) in [(0, 1.0 - fs), (1, fs)] {
                acc += wh * wv * ws * at(ih + dh, iv + dv, is + ds);
            }
        }
    }
    acc
}
