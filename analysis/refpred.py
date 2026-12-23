"""Python reference implementations of candidate apogee predictors (vertical point mass unless noted)."""
import math, numpy as np
from vehicle import cd0, kflap, N_EXP, AREA

R, L, G0, GAM = 287.05, 0.0065, 9.80665, 1.4
class Atmo:
    """Pad-referenced ISA: everything from the pad pressure (FSW reference_pressure)."""
    def __init__(self, p_pad, g=9.7921):
        self.p0 = p_pad; self.g = g
        self.T0 = 288.15 * (p_pad / 101325.0) ** (R * L / G0)
    def T(self, h): return self.T0 - L * h
    def rho(self, h):
        T = self.T(h); return self.p0 * (T / self.T0) ** (G0 / (R * L)) / (R * T)
    def a(self, h): return math.sqrt(GAM * R * self.T(h))

def CD(M, u): return cd0(M) + kflap(M) * u ** N_EXP

def Kfun(atm, m, h, V, u, s): return s * atm.rho(h) * CD(V / atm.a(h), u) * AREA / (2 * m)

def closed_form(atm, m, h, v, u, s=1.0):
    K = Kfun(atm, m, h, v, u, s); g = atm.g
    return h + math.log1p(K * v * v / g) / (2 * K)

def semi_analytic(atm, m, h, v, u, s=1.0, dv=10.0, corrector=True):
    g = atm.g; H = h; vh = v; nbins = 0
    while vh > 0:
        vl = max(vh - dv, 0.0); vm = 0.5 * (vh + vl)
        K = Kfun(atm, m, H, vm, u, s)
        dh = math.log((vh*vh + g/K) / (vl*vl + g/K)) / (2 * K)
        if corrector:
            K = Kfun(atm, m, H + 0.5 * dh, vm, u, s)
            dh = math.log((vh*vh + g/K) / (vl*vl + g/K)) / (2 * K)
        H += dh; vh = vl; nbins += 1
    return H

def rk4_vertical(atm, m, h, v, u, s=1.0, dt=0.01):
    g = atm.g
    f = lambda y: (y[1], -g - Kfun(atm, m, y[0], abs(y[1]), u, s) * y[1] * abs(y[1]))
    y = (h, v)
    while y[1] > 0:
        k1 = f(y); k2 = f((y[0]+.5*dt*k1[0], y[1]+.5*dt*k1[1]))
        k3 = f((y[0]+.5*dt*k2[0], y[1]+.5*dt*k2[1])); k4 = f((y[0]+dt*k3[0], y[1]+dt*k3[1]))
        yn = (y[0] + dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), y[1] + dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]))
        if yn[1] <= 0:   # cubic-ish: apogee ≈ h + v²/(2·|a|) inside last step
            a = (yn[1]-y[1])/dt; return y[0] + y[1]**2 / (-2*a)
        y = yn
    return y[0]

def rk4_2d(atm, m, h, vz, vx, u, s=1.0, dt=0.01):
    """Point mass with flight-path angle (gravity turn). Uses ground speed (no wind knowledge)."""
    g = atm.g
    def f(y):
        V = math.hypot(y[1], y[2]); K = Kfun(atm, m, y[0], V, u, s)
        return (y[1], -g - K*V*y[1], -K*V*y[2])
    y = (h, vz, vx)
    while y[1] > 0:
        k1 = f(y); y2 = tuple(y[i]+.5*dt*k1[i] for i in range(3)); k2 = f(y2)
        y3 = tuple(y[i]+.5*dt*k2[i] for i in range(3)); k3 = f(y3)
        y4 = tuple(y[i]+dt*k3[i] for i in range(3)); k4 = f(y4)
        yn = tuple(y[i] + dt/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]) for i in range(3))
        if yn[1] <= 0:
            a = (yn[1]-y[1])/dt; return y[0] + y[1]**2 / (-2*a)
        y = yn
    return y[0]

def semi_analytic_2d(atm, m, h, vz, vx, u, s=1.0, dv=10.0):
    """Same velocity bins; per bin the vertical drag is K·V·v_z = K_eff·v_z² with K_eff = K·V/v_z held
    at the bin midpoint, so the bin is still exact-closed-form.  Horizontal speed decays analytically:
    dv_x/dh = −K_eff·v_x  →  v_x ← v_x·exp(−K_eff·Δh)."""
    g = atm.g; H = h; vh = vz; X = vx
    while vh > 0:
        vl = max(vh - dv, 0.0); vm = 0.5 * (vh + vl)
        Vm = math.hypot(vm, X)
        K = Kfun(atm, m, H, Vm, u, s) * Vm / vm
        dh = math.log((vh*vh + g/K) / (vl*vl + g/K)) / (2 * K)
        K = Kfun(atm, m, H + 0.5*dh, Vm, u, s) * Vm / vm
        dh = math.log((vh*vh + g/K) / (vl*vl + g/K)) / (2 * K)
        H += dh; X *= math.exp(-K * dh); vh = vl
    return H
