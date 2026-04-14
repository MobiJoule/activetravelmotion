import numpy as np
import pandas as pd
from numpy.linalg import LinAlgError

from script.maps import *
from math import sqrt
from bayesian_filters.kalman import rts_smoother
from bayesian_filters.common import Q_continuous_white_noise
from script.filter.EKF2 import ExtendedKalmanFilter2
from shapely.affinity import scale

# This script implements an extended kalman filter to
# smooth trajectory waypoint data using measurements of
# position (x/y), accuracy, and speed.

# Measurement variance
def default_pos_variance(trip):
    return (trip['accuracy'].to_numpy())**2

def default_speed_variance(trip):

    # Speed variance for NA values. Use square of maximum speed (if available) or 100.
    if trip['speed'].isna().all():
        max_speed2 = 100.
    else:
        max_speed2 = max(10,np.nanmax(trip['speed']))**2

    # Check (redundant — can be removed)
    if np.isnan(max_speed2) or max_speed2 < 100.:
        raise Exception("Code problem! Max speed is too low: " + str(max_speed2))

    # Use 1 otherwise todo: this should vary with position accuracy
    return np.where(
        trip['has_measurement'],
        np.where(np.isnan(trip['speed']), max_speed2, 1.),
        np.nan
    )

# Transition matrix
def transition_matrix(dt):
    return np.array([[1.,dt,0.,0.],
                     [0.,1.,0.,0.],
                     [0.,0.,1.,dt],
                     [0.,0.,0.,1.]])

# Measurement matrix and Jacobian
def hx(x):
    return np.array([x[0],x[2],sqrt(x[1]**2 + x[3]**2)])

def HJacobian_at(x):
    if (x[1] > 0.0) | (x[3] > 0.0):
        denom = sqrt(x[1] ** 2 + x[3] ** 2)
        ddx = x[1]/denom
        ddy = x[3]/denom
    else:
        ddx = 0.0
        ddy = 0.0
    return np.array([[1.,0.,0.,0.],
                     [0.,0.,1.,0.],
                     [0.,ddx,0.,ddy]])

def write_smoothed_trip(trajectory):
    ## Print smoothed trajectory to QGis
    print("Writing smoothed trajectory points as GeoPackage...")
    cleaned = gpd.GeoDataFrame(trajectory, geometry=gpd.points_from_xy(trajectory['x'], trajectory['y'], crs=32632))
    cleaned.to_file('result/sample_trip/waypoint_smoothed.gpkg', layer='points', driver='GPKG')

    # Ellipses to visualise certainty in each measurement
    def create_ellipse(row):
        # Create a circle with radius 1, then scale it by the standard deviation
        # Use sqrt of variance to get the radius in meters
        # We multiply by a factor (e.g. 1.0 or 2.0) depending on the desired confidence interval
        sigma_x = sqrt(row['x_covar'])
        sigma_y = sqrt(row['y_covar'])

        # Buffer(1) creates a unit circle. scale() stretches it into an ellipse.
        point = row['geometry']
        circle = point.buffer(1)
        return scale(circle, xfact=sigma_x, yfact=sigma_y)

    # Create GeoDataFrame for ellipses
    ellipses_geom = cleaned.apply(create_ellipse, axis=1)
    cleaned['geometry'] = ellipses_geom
    cleaned.to_file('result/sample_trip/waypoint_smoothed.gpkg', layer='stdev', driver='GPKG')

def get_smoothed_linestring(trip_id, storyline=None, waypoints=None, fixed_interval=True):
    try:
        smoothed_trip = smooth_trip(trip_id, storyline, waypoints, fixed_dt=fixed_interval, output_minimal=True)
    except Exception as e:
        raise Exception(f'Error processing trip {trip_id}! {e}')
    else:
        return LineString(smoothed_trip[:, [0, 2]])


# Get waypoints for specific trip
def smooth_trip(trip_id,
                storyline=None,
                waypoints=None,
                position_variance_fn=default_pos_variance,
                speed_variance_fn=default_speed_variance,
                spectral_density=1,
                fixed_dt=True,
                smooth=True,
                write_smoothed_points=True,
                output_minimal=False):

    # Prepare waypoint data
    trip = clean_trip(trip_id,storyline,waypoints)

    # Get start time then update index to the 't' variable (time from start)
    start_time = trip.index[0]
    trip.set_index('t',inplace=True)

    # Decompose initial speed into XY components
    initial_speed_measurement = trip['speed'].iloc[0]
    dx = trip['dx'].iloc[1]
    dy = trip['dy'].iloc[1]
    if not (np.isnan(initial_speed_measurement) or (dx == 0 and dy == 0)):
        initial_speed_components = initial_speed_measurement * np.array([dx,dy]) / sqrt(dx**2 + dy**2)
    else:
        initial_speed_components = np.array([0,0])

    # # Print (for debugging)
    # print("Initial speed: ", initial_speed_measurement, " (components: ", initial_speed_components, ")")
    # test = sqrt(initial_speed_components[0]**2 + initial_speed_components[1]**2)
    # print("Initial components norm: ", test)

    # If fixed time requested, reindex the dataframe to 1s intervals
    if fixed_dt:
        trip = trip.reindex(range(0, trip.index[-1] + 1))
        trip['dt'] = 1

    # Vector to check if record has measurement
    trip['has_measurement'] = trip['x'].notna()

    # Measurement data
    n = len(trip)
    measurements = trip[['x', 'y', 'speed']].to_numpy()

    # Assumed measurement error for R matrix (based on accuracy)
    pos_variance = position_variance_fn(trip)
    speed_variance = speed_variance_fn(trip)

    # Setup kalman filter
    wp_filter = ExtendedKalmanFilter2(dim_x=4, dim_z=3)
    wp_filter.x = np.array([measurements[0][0], initial_speed_components[0],
                             measurements[0][1], initial_speed_components[1]])
    wp_filter.P = np.diag([pos_variance[0], speed_variance[0], pos_variance[0], speed_variance[0]])

    # F and Q matrices
    if fixed_dt:
        Fs = [transition_matrix(dt=1)] * (n-1)
        Qs = [Q_continuous_white_noise(dim=2, dt=1, spectral_density=spectral_density, block_size=2)] * (n-1)
    else:
        deltas = trip['dt'].to_numpy()[1:]
        Fs = [transition_matrix(dt=dt) for dt in deltas]
        Qs = [Q_continuous_white_noise(dim=2, dt=dt, spectral_density=spectral_density, block_size=2) for dt in deltas]

    # Mean and covariance at each step
    means = np.zeros((n,4))
    covariances = np.zeros((n, 4, 4))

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
            next_R = np.diag([pos_variance[i],pos_variance[i],speed_variance[i]])
            if np.isnan(next_z[2]):
                next_z[2] = hx(wp_filter.x)[2]
        else:
            next_z = None
            next_R = None

        # Update
        try:
            wp_filter.update(z = next_z,HJacobian = HJacobian_at,Hx = hx,R = next_R)
        except LinAlgError as e:
            raise Exception("Update fails at Index " + str(i) + ": " + str(e))
        else:
            continue

    ##### Use RTS Smoother to smooth results #####
    if smooth:
        (result, P, K, pP) = rts_smoother(means, covariances, Fs=Fs, Qs=Qs)
    else:
        (result, P) = (means, covariances)

    ### Either return just the result, or create a detailed geodataframe
    if output_minimal:
        return result
    else:
        dates = start_time + pd.to_timedelta(trip.index, unit = "s")
        trajectory = pd.DataFrame({
            "date": dates,
            "time": dates.strftime("%H:%M:%S"),
            "dt": trip['dt'],
            "x": result[:,0],
            "y": result[:,2],
            "x_covar": P[:,0,0],
            "y_covar": P[:,2,2],
            "max_covar": np.maximum(P[:,0,0],P[:,2,2]),
            "v_x": result[:,1],
            "v_y": result[:,3],
            "v": np.sqrt(result[:,1]**2 + result[:,3]**2),
            "measurement": trip['has_measurement'],
            "ignore": trip['bad_measurement'],
            "accuracy": trip['accuracy'],
            "var_pos": pos_variance,
            "speed": trip['speed'],
            "var_speed": speed_variance
        })

        trajectory['dpos'] = np.sqrt((trajectory['x'].shift(1) - trajectory['x'])**2 + (trajectory['y'].shift(1) - trajectory['y'])**2)
        trajectory['dpos_dt'] = trajectory['dpos'] / trajectory['dt']

        if write_smoothed_points:
            write_smoothed_trip(trajectory)

        ## Return trajectory
        return trajectory