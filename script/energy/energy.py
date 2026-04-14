import numpy as np
import pandas as pd

# Constants
ebike_limiting_rate = 1
mechanical_efficiency = 0.95
g = 9.81
m_r = 0.95
Cd = 1.2
A = 0.616
rho = 1.226
v_w = 0.0

# Constants that can be modified
default_Cr = 0.008
default_m_p = 74.4
default_m_b = 16
default_slope = 0.005

acceleration_var_name = 'acceleration'
speed_var_name = 'speed'
slope_var_name = 'gradient'
Cr = None
m_p = None
m_b = None
ebike_motor = None

def bike_energy(trip,
                acceleration_var_name = 'acceleration',
                speed_var_name = 'speed',
                slope_var_name = 'gradient',
                Cr = None, m_p = None, m_b = None, ebike_motor = None,
                detailed=False):

    if Cr is None:
        Cr = default_Cr

    if m_p is None:
        m_p = default_m_p

    if m_b is None:
        m_b = default_m_b

    m = m_p + m_b

    # Movement data
    u = trip[acceleration_var_name]
    v = trip[speed_var_name]

    if slope_var_name is None:
        s = default_slope
    else:
        s = trip[slope_var_name].fillna(default_slope)

    # OUTPUT bike power
    power_wind_resistance = v * 0.5 * Cd * A * rho * (v + v_w)**2
    power_road_resistance = v * m * g * Cr
    power_gravity = v * m * g * s
    power_acceleration = v * m * u * (1. + (m_r / m))
    power_out = power_wind_resistance + power_road_resistance + power_gravity + power_acceleration

    # Input power
    power_in = power_out / mechanical_efficiency

    # INPUT motor power
    if ebike_motor is not None:

        # Power at maximum speed (7 m/s) under constant acceleration
        power_in_7mps = ((7. * 0.5 * Cd * A * rho * (7. + v_w)**2) + (7. * m * g * Cr) + (7. * m * g * s)) / mechanical_efficiency

        # Gradual power reduction above legal limit
        ebike_motor_reduction = np.where(v >= 7., np.maximum(power_in - power_in_7mps, 0), 0)

        # Motor power output
        power_motor = np.maximum(0, np.minimum(power_in - 40., 250. - ebike_limiting_rate * ebike_motor_reduction))
    else:
        power_motor = 0.

    # INPUT human power
    power_human = np.maximum(0.,power_in - power_motor)

    # Intensity in marginal metabolic equivalent task (mMET)
    oxygen_liters_per_min = 0.01141 * power_human + 0.435
    kcal_per_min = oxygen_liters_per_min * 5
    met = kcal_per_min * 60 / m_p
    mmet = np.maximum(0.,met - 1)

    if detailed:
        return pd.DataFrame({'power_wind': power_wind_resistance,
                         'power_road': power_road_resistance,
                         'power_gravity': power_gravity,
                         'power_acceleration': power_acceleration,
                         'power_out': power_out,
                         'power_in': power_in,
                         'power_motor': power_motor,
                         'power_human': power_human,
                         'met': met,
                         'mmet': mmet})
    else:
        return mmet

def walk_energy(trip,
                speed_var_name = 'speed',
                slope_var_name = 'gradient'):

    speed = trip[speed_var_name]
    if slope_var_name is None:
        slope = default_slope
    else:
        slope = trip[slope_var_name].fillna(default_slope)

    return (6.*speed + 108.*speed*slope)/3.5