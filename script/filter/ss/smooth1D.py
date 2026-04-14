import numpy as np
import pandas as pd
from numpy.linalg import LinAlgError


from bayesian_filters.kalman import rts_smoother, KalmanFilter
from bayesian_filters.common import Q_continuous_white_noise

from script.filter.utils import bicycle_state_constraints


# This script implements an extended kalman filter to
# smooth trajectory waypoint data using measurements of
# position (x/y), accuracy, and speed.

# Speed variance
def default_speed_variance(trip):

    # Speed variance for NA values. Use square of maximum speed (if available) or 100.
    if trip['speed'].isna().all():
        max_speed2 = 100.
    else:
        max_speed2 = max(10,np.nanmax(trip['speed']))**2

    # Check (redundant — can be removed)
    if np.isnan(max_speed2) or max_speed2 < 100.:
        raise Exception("Code problem! Max speed is too low: " + str(max_speed2))

    # Use 1 otherwise
    return np.where(np.isnan(trip['speed']), max_speed2, 1.)


# Position variance
def default_position_variance(trip):
    return np.maximum(trip['accuracy'],trip['err']).to_numpy()**2

# Transition matrix
def transition_matrix(dt):
    return np.array([[1.,dt,(dt**2)/2],
                     [0.,1.,dt],
                     [0.,0.,1.]])

def smooth_along_line(trip,
                      position_variance_fn=default_position_variance,
                      speed_variance_fn=default_speed_variance,
                      spectral_density=1,
                      fixed_dt=True,
                      smooth=True,
                      output_minimal=False):

    # Get start time then update index to the 't' variable (time from start)
    start_time = trip.index[0]
    trip.set_index('t',inplace=True)

    # Position and speed variance
    trip['pos_var'] = position_variance_fn(trip)
    trip['speed_var'] = speed_variance_fn(trip)

    # If fixed time requested, reindex the dataframe to 1s intervals
    if fixed_dt:
        trip = trip.reindex(range(0, trip.index[-1] + 1))
        trip['dt'] = 1

    # Vector to check if record has measurement
    trip['has_measurement'] = trip['position'].notna()

    # Measurement data
    n = len(trip)
    measurements = trip[['position','speed']].to_numpy()
    variances = trip[['pos_var','speed_var']].to_numpy()

    # Starting values
    initial_position = measurements[0][0]
    initial_speed = np.nan_to_num(measurements[0][1])
    initial_acceleration = 0

    # Setup kalman filter
    wp_filter = KalmanFilter(dim_x=3, dim_z=2)
    wp_filter.x = np.array([initial_position,
                            initial_speed,
                            initial_acceleration])
    wp_filter.P = np.diag([variances[0][0],
                           variances[0][1],
                           0])
    wp_filter.H = np.array([[1,0,0],
                            [0,1,0]])

    # F and Q matrices
    if fixed_dt:
        Fs = [transition_matrix(dt=1)] * (n-1)
        Qs = [Q_continuous_white_noise(dim=3, dt=1, spectral_density=spectral_density)] * (n-1)
    else:
        deltas = trip['dt'].to_numpy()[1:]
        Fs = [transition_matrix(dt=dt) for dt in deltas]
        Qs = [Q_continuous_white_noise(dim=3, dt=dt, spectral_density=spectral_density) for dt in deltas]

    # Mean and covariance at each step
    means = np.zeros((n,3))
    covariances = np.zeros((n, 3, 3))

    ##### Run Kalman Filter #####
    i = 0
    while True:

        # Store mean and covariance
        means[i,:] = wp_filter.x
        covariances[i,:,:] = wp_filter.P

        # After n-1 iterations, the filter is finished
        if i == n-1:
            break

        # Predict
        wp_filter.predict(F=Fs[i],Q=Qs[i])

        # Increment i
        i += 1

        # Measurement and its covariance
        if trip['has_measurement'].iloc[i] and not trip['bad_measurement'].iloc[i]:
            next_z = np.array(measurements[i,:])
            next_R = np.diag(variances[i])
            if np.isnan(next_z[1]):
                next_z[1] = wp_filter.x[1]
        else:
            next_z = None
            next_R = None

        # Update
        try:
            wp_filter.update(z = next_z,R = next_R)
        except LinAlgError as e:
            raise Exception("Update fails at Index " + str(i) + ": " + str(e))

        # Constraints
        # Position constraint
        if wp_filter.x[0] < 0:
            wp_filter.x[0] = 0

        # Speed constraint
        if wp_filter.x[1] < 0:
            wp_filter.x[1] = 0

        # Acceleration constraints
        if wp_filter.x[2] > 1.2:
            wp_filter.x[2] = 1.2

        if wp_filter.x[2] < -2.6:
            wp_filter.x[2] = -2.6

    ##### Use RTS Smoother to smooth results #####
    if smooth:
        (result, P, K, pP) = rts_smoother(means, covariances, Fs=Fs, Qs=Qs)
    else:
        (result, P) = (means, covariances)

    ### Either return just the result, or create a detailed geodataframe
    if output_minimal:
        return result
    else:
        dates = pd.Timestamp(start_time) + pd.to_timedelta(trip.index, unit = "s")
        trajectory = (trip.rename(columns={
            'has_measurement': 'measurement',
            'bad_measurement': 'ignore',
            'speed': 'speed_raw',
            'position': 'position_raw',
        }).assign(
            date = dates,
            time = dates.strftime("%H:%M:%S"),
            position = result[:,0],
            speed = result[:,1],
            acceleration = result[:,2]
        ))

        ## Return trajectory
        return trajectory
