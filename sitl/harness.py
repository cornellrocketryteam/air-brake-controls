"""SITL: RocketPy 6-DOF = plant · controller_in_rust_v3 (via abpy) = flight code · FswEmu = everything between.

FswEmu reproduces what Core 0 hands Core 1: baro altitude (NOAA vs 101325 Pa, minus pad altitude),
IMU specific force + gyro in the body (CRT LV) frame with noise/bias, a monotonic ms clock,
the 6.0 s MAV-timer phase, a 1-cycle Core1→Core0 latency and a slew-limited mechanism.
"""
import math, numpy as np
from collections import deque
from dataclasses import dataclass, field, asdict
from rocketpy import Flight, Environment
from rocketpy.sensors import Barometer, Accelerometer, Gyroscope
from rocketpy.mathutils.vector_matrix import Matrix, Vector
import abpy
from vehicle import make_motor, make_rocket, kflap, N_EXP, DRY_MASS, LAT, LON, ELEV, BURN

TARGET = 3048.0
FS = 20                     # control rate, Hz (MAIN_LOOP_DELAY_MS = 50)
MAV_TIMER_S = 6.0           # FSW phase: Coast after MAV_OPEN_DURATION_MS

@dataclass
class Disp:
    thrust_scale: float = 1.0
    burn: float = BURN
    mass: float = DRY_MASS
    body_cd_scale: float = 1.0
    flap_k_scale: float = 1.0
    wind_speed: float = 0.0
    wind_dir_deg: float = 0.0
    inclination: float = 84.0
    dT: float = 0.0               # launch-day temperature offset from ISA, K
    baro_sigma: float = 0.3
    acc_sigma: float = 0.05
    acc_bias: tuple = (0.0, 0.0, 0.0)
    gyro_sigma: float = 0.05
    gyro_bias: tuple = (0.0, 0.0, 0.0)
    mech_rate: float = 2.0        # true mechanism slew, 1/s
    latency_cycles: int = 1
    clock: str = "ms"             # "ms" = ms_since_boot (fixed) · "gps" = 1 Hz GPS seconds (FSW today)
    pad_temp_known: bool = False  # ground crew sets launch-day pad temperature (predictor only)
    pad_temp_err: float = 0.0     # K, error in that setting
    tilt_limit: float = 30.0
    seed: int = 0

def sample(rng, i):
    return Disp(thrust_scale=rng.normal(1, 0.02), burn=rng.normal(BURN, 0.1), mass=rng.normal(DRY_MASS, 0.5),
                body_cd_scale=rng.normal(1, 0.07), flap_k_scale=rng.normal(1, 0.15),
                wind_speed=rng.uniform(0, 10), wind_dir_deg=rng.uniform(0, 360),
                inclination=float(np.clip(rng.normal(84, 1), 80, 88)), dT=rng.uniform(10, 28),  # Midland in June runs ~+20 K over ISA
                acc_bias=tuple(rng.normal(0, 0.2, 3)), gyro_bias=tuple(rng.normal(0, 0.3, 3)),
                mech_rate=rng.uniform(1.5, 2.5), pad_temp_err=rng.normal(0, 2), seed=i)

def make_environment(d):
    env = Environment(latitude=LAT, longitude=LON, elevation=ELEV)
    T0, P0, Lr, g0, R = 288.15 + d.dT, 101325.0, 0.0065, 9.80665, 287.05
    T = lambda h: T0 - Lr * h
    P = lambda h: P0 * (T(h) / T0) ** (g0 / (R * Lr))
    wu = d.wind_speed * math.sin(math.radians(d.wind_dir_deg)); wv = d.wind_speed * math.cos(math.radians(d.wind_dir_deg))
    env.set_atmospheric_model(type="custom_atmosphere", pressure=P, temperature=T, wind_u=wu, wind_v=wv)
    return env

def d_burn(d): return d.burn + 0.1

def noaa_alt(p): return 44330.0 * (1.0 - (p / 101325.0) ** 0.190295)   # bmp390.rs:85

class FswEmu:
    def __init__(self, mode, d, env):
        self.fixed = float(mode[5:]) if mode.startswith("fixed") else None   # "fixed0"/"fixed1": bounds
        self.c = abpy.Controller("predictor" if (mode == "predictor_T" or self.fixed is not None) else mode); self.d = d; self.env = env; self.ab = None
        self.c.set_tilt_limit(d.tilt_limit)
        if d.pad_temp_known or mode == "predictor_T":
            self.c.set_pad_temperature(float(env.temperature(ELEV)) + d.pad_temp_err)
        self.rng = np.random.default_rng(10_000 + d.seed)
        self.p_pad = env.pressure(ELEV); self.alt_pad = noaa_alt(self.p_pad)
        self.queue = deque([0.0] * (d.latency_cycles + 1), maxlen=d.latency_cycles + 1)
        self.u_act = 0.0; self.log = []; self.started = False

    def imu(self, state, acc_kin, gyro_rad, env):
        R_bi = Matrix.transformation(state[6:10])
        g_b = R_bi.transpose @ Vector([0, 0, env.gravity.get_value_opt(state[2])])
        f = [acc_kin[i] + g_b[i] + self.d.acc_bias[i] + self.rng.normal(0, self.d.acc_sigma) for i in range(3)]
        w = [math.degrees(gyro_rad[i]) + self.d.gyro_bias[i] + self.rng.normal(0, self.d.gyro_sigma) for i in range(3)]
        return tuple(f), tuple(w), R_bi

    def __call__(self, t, fs, state, hist, obs, ab, sensors, env):
        baro, acc, gyr = sensors
        f, w, R_bi = self.imu(state, acc.measurement, gyr.measurement, env)
        if not self.started:                       # 2 s of pad samples on the rail before ignition
            self.started = True
            for k in range(40):
                fp = tuple(R_bi.transpose @ Vector([0, 0, env.gravity.get_value_opt(state[2])]))
                fp = tuple(fp[i] + self.d.acc_bias[i] + self.rng.normal(0, self.d.acc_sigma) for i in range(3))
                wp = tuple(self.d.gyro_bias[i] + self.rng.normal(0, self.d.gyro_sigma) for i in range(3))
                self.c.execute(-2.0 + k / FS, self.rng.normal(0, self.d.baro_sigma), 0.0, self.p_pad, wp, fp, 0)
        alt = noaa_alt(baro.measurement) - self.alt_pad + self.rng.normal(0, self.d.baro_sigma)
        tstamp = t if self.d.clock == "ms" else math.floor(t)
        phase = 1 if t < MAV_TIMER_S else 2
        u_cmd, pred, v_used, tilt_used = self.c.execute(tstamp, alt, -state[5], self.p_pad, w, f, phase)
        if self.fixed is not None:
            u_cmd = self.fixed if t >= d_burn(self.d) else 0.0
        self.queue.append(u_cmd); u_tgt = self.queue[0]
        step = self.d.mech_rate / fs
        self.u_act += max(-step, min(step, u_tgt - self.u_act))
        ab.deployment_level = self.u_act
        bz = (R_bi @ Vector([0, 0, 1])).z
        dbg = self.c.debug()
        self.log.append((t, state[2] - ELEV, state[5], dbg[1], math.degrees(math.acos(max(-1, min(1, bz)))), dbg[2],
                         dbg[4], u_cmd, self.u_act, pred, dbg[7], dbg[8]))

LOG_COLS = ["t", "h_true", "vz_true", "vz_est", "tilt_true", "tilt_est", "s", "u_cmd", "u_act", "pred", "npred", "armed"]

def run(mode, d: Disp):
    env = make_environment(d)
    motor = make_motor(thrust=3200.0 * d.thrust_scale, burn=d.burn)
    rocket = make_rocket(motor, cd_scale=d.body_cd_scale, mass=d.mass)
    sensors = [Barometer(sampling_rate=FS), Accelerometer(sampling_rate=FS, consider_gravity=False), Gyroscope(sampling_rate=FS)]
    for s in sensors:
        rocket.add_sensor(s, position=(0, 0, 2.2))
    emu = FswEmu(mode, d, env)
    rocket.add_air_brakes(drag_coefficient_curve=lambda u, M: d.flap_k_scale * kflap(M) * u ** N_EXP,
                          controller_function=lambda t, fs, st, h, o, ab, se, en: emu(t, fs, st, h, o, ab, se, en),
                          sampling_rate=FS, clamp=True, override_rocket_drag=False)
    fl = Flight(rocket=rocket, environment=env, rail_length=15, inclination=d.inclination, heading=0,
                terminate_on_apogee=True, time_overshoot=False)
    L = np.array(emu.log)
    # Indicated apogee = what a standard-atmosphere baro altimeter zeroed on the pad reports (R&R 2.5).
    ind = noaa_alt(env.pressure(fl.apogee)) - noaa_alt(env.pressure(ELEV))
    return dict(mode=mode, apogee=fl.apogee - ELEV, err_geo=fl.apogee - ELEV - TARGET, err=ind - TARGET,
                travel=float(np.abs(np.diff(L[:, 8])).sum()), u_max=float(L[:, 8].max()),
                s_final=float(L[-1, 6]), deployed_before_burnout=bool(((L[:, 0] < d.burn) & (L[:, 8] > 0)).any()),
                max_pred=int(L[:, 10].max()), **{k: v for k, v in asdict(d).items() if not isinstance(v, tuple)}), L
