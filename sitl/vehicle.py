"""PLACEHOLDER vehicle + the CDR drag table. Swap for the team's RocketPy model and Charlie's CFD."""
import numpy as np
from rocketpy import Environment, Rocket, GenericMotor

# CDR slide 'Look Up Table Specifics' — only rows 0, .05, .60, .65, .90 are given; rows between are
# linear interpolation of those (placeholder until CFD).  C_D on body reference area.
MACH_ROWS = np.round(np.arange(0.0, 0.951, 0.05), 2)
_given_M = [0.00, 0.05, 0.60, 0.65, 0.90]
CD0_ROWS = np.interp(MACH_ROWS, _given_M, [0.50, 0.50, 0.52, 0.54, 0.70])
K_ROWS   = np.interp(MACH_ROWS, _given_M, [0.90, 0.90, 0.93, 0.95, 1.05])
N_EXP = 1.0

def cd0(M):  return np.interp(M, MACH_ROWS, CD0_ROWS)
def kflap(M): return np.interp(M, MACH_ROWS, K_ROWS)

RADIUS = 0.0762
AREA = np.pi * RADIUS**2
DRY_MASS = 52.62            # coast mass, kg (constants.rs MASS_KG)
LAT, LON, ELEV = 31.94, -102.19, 870.0   # Midland, TX
BURN = 6.0                  # s  (MAV_OPEN_DURATION_MS)

def make_env(elevation=ELEV):
    return Environment(latitude=LAT, longitude=LON, elevation=elevation)

def make_motor(thrust=3800.0, burn=BURN, prop_mass=9.0):
    return GenericMotor(
        thrust_source=lambda t: thrust if t < burn else 0.0,
        burn_time=burn, chamber_radius=0.07, chamber_height=1.2, chamber_position=0.0,
        propellant_initial_mass=prop_mass, nozzle_radius=0.05, dry_mass=0.0,
        center_of_dry_mass_position=0.0, dry_inertia=(0, 0, 0),
        coordinate_system_orientation="nozzle_to_combustion_chamber")

def make_rocket(motor, cd_scale=1.0, mass=DRY_MASS):
    pts = [(float(M), float(c * cd_scale)) for M, c in zip(MACH_ROWS, CD0_ROWS)]
    r = Rocket(radius=RADIUS, mass=mass, inertia=(60.0, 60.0, 0.25),
               power_off_drag=pts, power_on_drag=pts,
               center_of_mass_without_motor=2.2, coordinate_system_orientation="tail_to_nose")
    r.add_motor(motor, position=0.0)
    r.add_nose(length=0.8, kind="von karman", position=4.5)
    r.add_trapezoidal_fins(n=4, root_chord=0.30, tip_chord=0.12, span=0.15, position=0.35)
    r.set_rail_buttons(upper_button_position=2.0, lower_button_position=0.6)
    return r
