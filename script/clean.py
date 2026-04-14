import numpy as np
import geopandas as gpd
from shapely.geometry import LineString
from script.database.database import get_waypoints

# Global cache for trip lookups
_storyline_lookup=None

# Use min periods = 16 as default (i.e., min avg 7.5 seconds between measurements)
def identify_outliers(df,attribute, window='120s', min_periods=16, iqr_threshold=1.5):

    q1 = df[attribute].rolling(window=window, center=True, min_periods=min_periods).quantile(0.25)
    q3 = df[attribute].rolling(window=window, center=True, min_periods=min_periods).quantile(0.75)

    df[attribute+'_q3'] = q3
    df[attribute+'_upper'] = q3 + iqr_threshold * (q3 - q1)
    df[attribute+'_outlier'] = df[attribute] > df[attribute+'_upper']

def get_cleaned_linestring(trip_id, storyline=None, waypoints=None):

    trip = clean_trip(trip_id, storyline, waypoints)
    trip = trip[~trip['bad_measurement']]
    if len(trip) < 2:
        return None
    return LineString(gpd.points_from_xy(trip['x'], trip['y'], crs=32632))

# Pre-process waypoint data
def clean_trip(trip_id, storyline=None, waypoints=None,debug=False):

    # Get trip waypoints
    trip = get_waypoints(trip_id,storyline,waypoints)

    # Average points collected at the same time
    trip = trip.groupby('timestamp').agg(
        {'x':'mean',
         'y':'mean',
         'accuracy':'max',
         'speed':'mean'}).reset_index().set_index('timestamp')

    # Start time and elapsed time
    start_time = trip.index[0]
    elapsed = (trip.index - start_time).total_seconds()
    if not (elapsed % 1 == 0).all():
        raise ValueError('Found time differences that are not multiples of one second!')
    trip['t'] = elapsed.astype(int)

    ###### CODE TO IDENTIFY ERRONEOUS MEASUREMENTS #####
    trip['t_lag'] = trip['t'].shift(1)
    trip['dt'] = trip['t'].diff()
    trip['x_lag'] = trip['x'].shift(1)
    trip['y_lag'] = trip['y'].shift(1)
    trip['dx'] = trip['x'].diff()
    trip['dy'] = trip['y'].diff()
    trip['d_angle'] = np.arctan2(trip['dy'], trip['dx'])
    trip['ds'] = np.sqrt(trip['dx']**2 + trip['dy']**2)
    trip['s'] = trip['ds'].fillna(0).cumsum()
    trip['s_lag'] = trip['s'].shift(1)
    trip['v'] = trip['ds'] / trip['dt']

    # Identify outliers in the 'v' attribute
    identify_outliers(trip,'v',iqr_threshold=1.5)

    # Identify candidate pairs of outliers to remove. Must have angle > pi/8
    # Todo: make sure this can deal with bad measurements at the beginning/end
    outliers = trip[trip['v_outlier']].copy()
    outliers['t_start'] = outliers['t'].shift(1,fill_value=0)
    outliers['t_end'] = outliers['t']
    outliers['time_diff'] = outliers['t'].diff()
    outliers['time_cum'] = outliers['t'] - outliers['t_lag'].shift(1,fill_value=0)
    outliers['angle_diff'] = outliers['d_angle'].diff()
    outliers['angle_diff'] = (outliers['angle_diff'] + np.pi) % (2 * np.pi) - np.pi
    outliers['dist_cum'] = outliers['s'] - outliers['s_lag'].shift(1)
    outliers['dist_direct'] = np.sqrt((outliers['x'] - outliers['x_lag'].shift(1))**2 +
                                      (outliers['y'] - outliers['y_lag'].shift(1))**2)
    outliers['dist_diff'] = outliers['dist_cum'] - outliers['dist_direct']
    outliers['dist_ratio'] = outliers['dist_cum'] / outliers['dist_direct']

    # Criteria: must have angle at least 7pi/8, No more than 60s, and cumulative/direct distance should be at least 1.5
    outliers['candidate_pair_provisional'] = (np.abs(outliers['angle_diff']) > (7 * np.pi / 8)) & (outliers['time_diff'] < 60) & (outliers['dist_ratio'] > 1.5)

    # For candidates in more than two pairs, use the option that eliminates greatest cumulative versus direct distance
    outliers['candidate_pair'] = (outliers['candidate_pair_provisional'] &
                                  ~(outliers['candidate_pair_provisional'].shift(1) &
                                    (outliers['dist_diff'].shift(1) > outliers['dist_diff'])) &
                                  ~(outliers['candidate_pair_provisional'].shift(-1) &
                                    (outliers['dist_diff'].shift(-1) > outliers['dist_diff'])))

    # Create attribute identifying bad measurements
    ranges = outliers[outliers['candidate_pair']][['t_start','t_end','dist_direct','time_cum']]
    if not ranges.empty:
        # Set bad measurement value
        in_range = (trip['t'].values[:, None] >= ranges['t_start'].values) & \
                   (trip['t'].values[:, None] < ranges['t_end'].values)
        trip['bad_measurement'] = in_range.any(axis=1)

        # Set ds_clean and dt_clean values
        trip['ds_clean'] = trip['ds'].mask(trip['bad_measurement'])
        trip['dt_clean'] = trip['dt'].mask(trip['bad_measurement'])

        # For the value immediately after the range (if available)
        after_range = trip['t'].values[:, None] >= ranges['t_end'].values
        following_indices = after_range.argmax(axis=0)
        has_points_after = after_range.any(axis=0)

        if has_points_after.any():
            following_indices = following_indices[has_points_after]
            valid_range_indices = np.where(has_points_after)[0]
            trip.iloc[following_indices,trip.columns.get_loc('dt_clean')] = ranges['time_cum'].to_numpy()[valid_range_indices]
            trip.iloc[following_indices,trip.columns.get_loc('ds_clean')] = ranges['dist_direct'].to_numpy()[valid_range_indices]
    else:
        trip['bad_measurement'] = False
        trip['ds_clean'] = trip['ds']
        trip['dt_clean'] = trip['dt']

    # Return trip
    if debug:
        return trip, outliers
    else:
        return trip