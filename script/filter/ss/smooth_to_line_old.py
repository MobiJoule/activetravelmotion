import numpy as np
import pandas as pd
import geopandas as gpd
from numpy.linalg import LinAlgError
from shapely.geometry import LineString

from script.matching.snap_points import find_minima
from bayesian_filters.kalman import rts_smoother, KalmanFilter
from bayesian_filters.common import Q_continuous_white_noise

# This script implements an extended kalman filter to
# smooth trajectory waypoint data using measurements of
# position (x/y), accuracy, and speed.
# Points are assigned to the to line based on the nearest match,
# or sometimes two matches when it's ambiguous (e.g., near right-turns)

# Measurement variance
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
def default_position_variance(trip, max_err):
    return np.column_stack([
        (np.maximum(trip['accuracy'],trip['err1']).to_numpy())**2,
        ((np.maximum(trip['accuracy'], np.where(trip['err2'].isna(), max_err, trip['err2']))).to_numpy()) ** 2
    ])


# Transition matrix
def transition_matrix(dt):
    return np.array([[1.,dt,(dt**2)/2],
                     [0.,1.,dt],
                     [0.,0.,1.]])


def get_matches(trajectory):
    trip_points = trajectory.loc[trajectory['measurement'], ['x', 'y']]
    smoothed_matches = [
        LineString([(x, y), traj_geom])
        for (x, y), traj_geom
        in zip(trip_points.values, trajectory.loc[trip_points.index, 'geometry'])
    ]
    return gpd.GeoDataFrame(trajectory.loc[trajectory['measurement'], ['date', 'time']],geometry=smoothed_matches, crs=32632)

def smooth_to_line(trip,
                   trip_path_geom,
                   position_variance_fn=default_position_variance,
                   speed_variance_fn=default_speed_variance,
                   spectral_density=1,
                   fixed_dt=True,
                   smooth=True,
                   output_minimal=False):

    # Check for required columns and filter to only include them
    required_columns = ['x', 'y','t','dt', 'accuracy', 'speed', 'bad_measurement']
    missing_columns = [col for col in required_columns if col not in trip.columns]
    if missing_columns:
        raise ValueError(f"Trip dataframe missing required columns: {missing_columns}")
    trip = trip[required_columns]

    # Get total path length
    path_length = trip_path_geom.length

    # Get start time then update index to the 't' variable (time from start)
    start_time = trip.index[0]
    trip.set_index('t',inplace=True)

    # Identify 2 most plausible points along the path
    (z_min, d_min) = find_minima(trip[['x','y']].to_numpy(), trip_path_geom, minima=2)

    # Get maximum error of best matches (good measurements only)
    max_first_col = np.max(d_min[~trip['bad_measurement'].values, 0])

    # For second-best matches, ignore results higher than this maximum error
    idx_to_ignore = d_min[:, 1] > max_first_col
    z_min[idx_to_ignore, 1] = np.nan
    d_min[idx_to_ignore, 1] = np.nan

    # Assign to trip
    trip[['pos1','pos2']] = z_min
    trip[['err1','err2']] = d_min

    # Check for NaNs in first position
    if any(np.isnan(trip['pos1'])):
        raise Exception("NaNs in first position!")

    # Position and speed variance
    trip[['pos1_var','pos2_var']] = position_variance_fn(trip, max_first_col)
    trip['speed_var'] = speed_variance_fn(trip)

    # If fixed time requested, reindex the dataframe to 1s intervals
    if fixed_dt:
        trip = trip.reindex(range(0, trip.index[-1] + 1))
        trip['dt'] = 1

    # Vector to check if record has measurement
    trip['has_measurement'] = trip['pos1'].notna()

    # Measurement & variance data
    n = len(trip)
    measurements = trip[['pos1','pos2','speed']].to_numpy()
    variances = trip[['pos1_var','pos2_var','speed_var']].to_numpy()

    # Starting values
    initial_position_idx = np.nanargmin(measurements[0, :2])
    initial_position = measurements[0,initial_position_idx]
    initial_speed = np.nan_to_num(measurements[0,2])
    initial_acceleration = 0

    # Setup kalman filter
    wp_filter = KalmanFilter(dim_x=3, dim_z=3)
    wp_filter.x = np.array([initial_position,
                            initial_speed,
                            initial_acceleration])
    wp_filter.P = np.diag([variances[0,initial_position_idx],
                           variances[0][2],
                           0])
    wp_filter.H = np.array([[1,0,0],
                            [1,0,0],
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
            next_z = measurements[i,:]
            next_R = np.diag(variances[i])
            if np.isnan(next_z[1]):
                next_z[1] = next_z[0]
            if np.isnan(next_z[2]):
                next_z[2] = wp_filter.x[1]
        else:
            next_z = None
            next_R = None

        # Update
        try:
            wp_filter.update(z = next_z,R = next_R)
        except LinAlgError as e:
            raise Exception("Update fails at Index " + str(i) + ": " + str(e))

        # Position constraint
        if wp_filter.x[0] < 0:
            wp_filter.x[0] = 0

        if wp_filter.x[0] > path_length:
            wp_filter.x[0] = path_length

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
        dates = pd.Timestamp(start_time) + pd.to_timedelta(trip.index, unit = "s") # Previously trip.index. Still need to diagnose
        position = np.clip(result[:,0], a_min=0., a_max=path_length)
        trajectory = gpd.GeoDataFrame(
            trip.rename(columns={
                'has_measurement': 'measurement',
                'bad_measurement': 'ignore',
                'speed': 'speed_raw'
            }).assign(
                date=dates,
                time=dates.strftime("%H:%M:%S"),
                s=result[:,0],
                position=position,
                speed=result[:,1],
                acceleration=result[:,2]
            ),
            geometry=trip_path_geom.interpolate(position),
            crs=32632
        )

        ## Return trajectory
        return trajectory