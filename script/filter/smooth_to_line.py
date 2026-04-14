import numpy as np
import pandas as pd
import geopandas as gpd
from numpy.linalg import LinAlgError
from shapely.geometry import LineString
from shapely import get_coordinates

from script.filter.utils import add_intermediate_intervals, shorten_turns, restore_shortened_turns, find_minima
from bayesian_filters.kalman import rts_smoother, KalmanFilter
from bayesian_filters.common import Q_continuous_white_noise

# This script implements an extended kalman filter to
# smooth trajectory waypoint data using measurements of
# position (x/y), accuracy, and speed.
# Points are assigned to the to line based on the nearest match,
# or sometimes two matches when it's ambiguous (e.g., around turns and u-turns)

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
        (np.maximum(trip['accuracy'],trip['c1_dist']).to_numpy())**2,
        ((np.maximum(trip['accuracy'], np.where(trip['c2_dist'].isna(), max_err, trip['c2_dist']))).to_numpy()) ** 2
    ])

# Acceleration and variance:
def default_acceleration(trip):
    return np.where(~trip['has_measurement'],0.,np.nan)

def default_acceleration_variance(trip):
    return np.where(~trip['has_measurement'],2.,10.)


# Transition matrix
def transition_matrix(dt):
    return np.array([[1.,dt,(dt**2)/2],
                     [0.,1.,dt],
                     [0.,0.,1.]])


def create_matches(trajectory, match_path = None, match_positions = None):

    if match_path is None:
        valid_records = trajectory['measurement']
        start = trajectory.loc[valid_records, ['x', 'y']]
        end = trajectory.loc[valid_records, 'geometry']
    else:
        valid_records = trajectory['measurement'] & ~(trajectory[match_positions].isna())
        start = trajectory.loc[valid_records, ['x', 'y']]
        end = match_path.interpolate(trajectory.loc[valid_records, match_positions])

    # Create match lines
    smoothed_matches = [LineString([(x, y), traj_geom]) for (x, y), traj_geom in zip(start.values, end)]
    return gpd.GeoDataFrame(trajectory.loc[valid_records],geometry=smoothed_matches, crs=32632)

# Input trip dataframe must be indexed by t value (time from start)
def smooth_to_line(trip,
                   trip_path_geom,
                   acceleration_fn=default_acceleration,
                   position_variance_fn=default_position_variance,
                   speed_variance_fn=default_speed_variance,
                   acceleration_variance_fn=default_acceleration_variance,
                   spectral_density=1,
                   min_dt=1,
                   shorten_right_turns=True,
                   smooth=True):

    # Check for date column, and if it's there extract the start time
    if 'date' in trip.columns:
        start_time = trip['date'].iloc[0]
    else:
        start_time = None

    # Check for required columns and filter to only include these
    required_columns = ['x', 'y', 'accuracy', 'speed', 'bad_measurement']
    missing_columns = [col for col in required_columns if col not in trip.columns]
    if missing_columns:
        raise ValueError(f"Trip dataframe missing required columns: {missing_columns}")

    # Record count & total path length
    trip = trip[required_columns].copy()
    record_count = len(trip)
    path_length = trip_path_geom.length

    # Identify the two most plausible positions along the path for each point
    coords = trip[['x','y']].to_numpy()
    (z_min, d_min) = find_minima(coords, trip_path_geom, minima=2)

    # Get maximum error of best candidates (good measurements only)
    max_first_col = np.max(d_min[~trip['bad_measurement'].values, 0])

    # For second-best candidates, ignore results higher than this maximum error
    idx_to_ignore = d_min[:, 1] > max_first_col
    z_min[idx_to_ignore, 1] = np.nan
    d_min[idx_to_ignore, 1] = np.nan

    # Candidate positions & distances
    trip.loc[:,['c1_pos','c2_pos']] = z_min
    trip.loc[:,['c1_dist','c2_dist']] = d_min

    # Shorten right turns if requested
    if shorten_right_turns:
        z_min0 = trip_path_geom.interpolate(z_min[:, 0])
        z_min0_coords = get_coordinates(z_min0)
        trip['dist_traj'] = np.sqrt((trip['x'].diff(-1))**2 +
                                    (trip['y'].diff(-1))**2)
        trip['dist_net'] = -1 * trip['c1_pos'].diff(-1)
        trip['angle1'] = np.arctan2(z_min0_coords[:,1] - coords[:,1],
                                    z_min0_coords[:,0] - coords[:,0])
        trip['offset'] = np.minimum(15.,trip['c1_dist']) + np.minimum(15.,trip['c1_dist'].shift(-1))
        trip['diff_angle1'] = (trip['angle1'].diff(-1)) % (2 * np.pi)
        trip['rt_angle'] = trip['diff_angle1'].where((trip['diff_angle1'] < np.pi)
                                                     & (trip['dist_net'] > 0)
                                                     & (~trip['bad_measurement']))
        trip['dist_rm'] = np.clip(trip['offset'] * np.tan(trip['rt_angle'] / 2),
                                  a_min=0, a_max=np.maximum(0, trip['dist_net'] - trip['dist_traj']))
        trip['dist_net_short'] = np.where(trip['rt_angle'].isna(), trip['dist_net'], trip['dist_net'] - trip['dist_rm'])
        trip['shortening_factor'] = np.where(trip['dist_net'] > 0,trip['dist_net_short'] / trip['dist_net'],1.)

        trip['s'] = trip['dist_net'].cumsum().cummax()
        trip['s_short'] = trip['dist_net_short'].cumsum().cummax()

        # Update positions
        trip['pos1'] = shorten_turns(trip['c1_pos'], trip)
        trip['pos2'] = shorten_turns(trip.loc[~idx_to_ignore, 'c2_pos'], trip)
    else:
        trip['pos1'] = trip['c1_pos']
        trip['pos2'] = trip['c2_pos']

    # Check for NaNs in first position
    if any(np.isnan(trip['pos1'])):
        print("ERROR: NaNs in first position! Returning partial results for debugging...")
        return trip

    # Position and speed variance
    trip.loc[:,['pos1_var','pos2_var']] = position_variance_fn(trip, max_first_col)
    trip.loc[:,['speed_var']] = speed_variance_fn(trip)

    # Create 'dt' variable
    trip['dt'] = trip.index.to_series().diff()

    # If min_dt requested, reindex the dataframe so that time intervals are no greater than min_dt
    if min_dt is not None:
        needs_interpolation = trip['dt'] > min_dt
        if needs_interpolation.any():
            trip = add_intermediate_intervals(trip, min_dt)
            trip['dt'] = trip.index.to_series().diff()

    # Vector to check if record has measurement
    trip['has_measurement'] = trip['pos1'].notna()

    # Check all indices made it back
    if not trip['has_measurement'].sum() == record_count:
        print("ERROR: Not all trip measurements appear after reindexing! Returning partial results for debugging...")
        return trip

    # Fill in variance for position/speed
    trip.fillna({'pos1_var': np.nanmax(trip['pos1_var']),
                 'pos2_var': np.nanmax(trip['pos2_var']),
                 'speed_var': np.nanmax(trip['speed_var'])}, inplace=True)

    # Record 0 acceleration whenever there are missing observations
    trip['acceleration'] = acceleration_fn(trip)
    trip['acceleration_var'] = acceleration_variance_fn(trip)

    # Measurement and variance data
    n = len(trip)
    measurements = trip[['pos1', 'pos2', 'speed', 'acceleration']].to_numpy()
    variances = trip[['pos1_var','pos2_var','speed_var','acceleration_var']].to_numpy()

    # Starting values
    initial_position_idx = np.nanargmin(measurements[0, :2])
    initial_position = measurements[0,initial_position_idx]
    initial_speed = np.nan_to_num(measurements[0,2])
    initial_acceleration = 0

    # Setup kalman filter
    wp_filter = KalmanFilter(dim_x=3, dim_z=4)
    wp_filter.x = np.array([initial_position,
                            initial_speed,
                            initial_acceleration])
    wp_filter.P = np.diag([variances[0,initial_position_idx],
                           variances[0][2],
                           0])
    wp_filter.H = np.array([[1,0,0],
                            [1,0,0],
                            [0,1,0],
                            [0,0,1]])

    # F and Q matrices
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

        if not np.isnan(measurements[i, :]).all():
            next_z = measurements[i, :]
            next_R = np.diag(variances[i])
            if np.isnan(next_z[0]):
                next_z[0] = wp_filter.x[0]
            if np.isnan(next_z[1]) :
                next_z[1] = next_z[0]
            if np.isnan(next_z[2]):
                next_z[2] = wp_filter.x[1]
            if np.isnan(next_z[3]):
                next_z[3] = wp_filter.x[2]
        else:
            print("Warn! no measurements at index " + str(i))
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

    ### Create detailed output dataframe
    if shorten_right_turns:
        position = np.clip(restore_shortened_turns(result[:,0], trip.loc[trip['has_measurement']]),
                           a_min=0., a_max=path_length)
        compression_ratio = restore_shortened_turns(result[:,0], trip.loc[trip['has_measurement']], ratio_only=True)
    else:
        position = np.clip(result[:,0], a_min=0., a_max=path_length)
        compression_ratio = 1.

    # Date and time
    if start_time is not None:
        dates = start_time + pd.to_timedelta(trip.index, unit="s")
        trip['date'] = dates
        trip['time'] = dates.strftime("%H:%M:%S")

    # Interpolate points, and nearby point before and after
    points = trip_path_geom.interpolate(position)
    points_before = trip_path_geom.interpolate(np.maximum(0, position - 0.1))
    points_after = trip_path_geom.interpolate(np.minimum(path_length, position + 0.1))

    # Use before/after to compute direction on normalised unit vector
    dx = np.array([after.x - before.x for before, after in zip(points_before, points_after)])
    dy = np.array([after.y - before.y for before, after in zip(points_before, points_after)])
    length = np.sqrt(dx ** 2 + dy ** 2)
    dx_unit = np.divide(dx, length, out = np.zeros_like(dx), where = length > 0)
    dy_unit = np.divide(dy, length, out = np.zeros_like(dy), where = length > 0)

    trajectory = gpd.GeoDataFrame(
        trip.rename(columns={
            'has_measurement': 'measurement',
            'bad_measurement': 'ignore',
            'speed': 'speed_raw',
            'acceleration': 'acceleration_raw'
        }).assign(
            position_output=result[:,0],
            compression_ratio=compression_ratio,
            position=position,
            speed=result[:,1],
            acceleration=result[:,2],
            position_variance=P[:,0,0],
            speed_variance=P[:,1,1],
            dx_unit = dx_unit,
            dy_unit = dy_unit,
        ),
        geometry=points,
        crs=32632
    )


    ## Return trajectory
    return trajectory