### FUNCTIONS TO WRITE STORYLINE/WAYPOINT DATA TO LOAD IN QGIS ###
import copy
from shapely.geometry import LineString
import geopandas as gpd
import os

from script.database import database
from script.clean import clean_trip
from script.utils import convert_to_datetime

# todo: make the CRS an environment variable

##### WRITING SCRIPTS #####
# Convert timedelta features to seconds (otherwise they will not be readable in QGIS)
def convert_timedelta_to_seconds(df):
    # Find all columns with timedelta dtype
    timedelta_cols = df.select_dtypes(include=['timedelta64[ns]']).columns

    # Convert each timedelta column to seconds
    df2 = copy.deepcopy(df)
    for col in timedelta_cols:
        df2[col] = df2[col].dt.total_seconds()

    return df2

def write_storyline(storyline, new_geometry=None, filename=None):

    if filename is None:
        raise Exception('No filename specified!')

    # Ensure destination directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    # Convert any timedelta objects to seconds
    storyline2 = convert_timedelta_to_seconds(storyline)

    # Update geometry if necessary
    if new_geometry is not None:
        storyline2['geometry'] = new_geometry

    # Check CRS
    if storyline2.crs is None:
        raise Exception('No CRS set the file!')

    # Write
    print("Writing " + str(len(storyline2)) + " storyline items with EPSG Code " + str(storyline2.crs.to_string()) + " to " + filename + "...")
    storyline2.to_file(filename, layer='storyline', driver='GPKG')


def join_waypoints(waypoint_sample,row,time_from,time_to):
    sample_time_from = max(time_from,row['start'])
    sample_time_to = min(time_to,row['end'])
    sample = waypoint_sample.loc[(row['user_id'],slice(sample_time_from,sample_time_to)),:]
    return LineString(sample.geometry.tolist())

def write_raw_waypoints(user, time_from, time_to, storyline=None, waypoint=None):

    # Input database
    if storyline is None:
        storyline = database.get_storylines()
    if waypoint is None:
        waypoint = database.get_waypoints()

    # Waypoint sample
    waypoint_sample = waypoint.loc[(user,slice(time_from,time_to)),:]
    waypoint_sample = convert_timedelta_to_seconds(waypoint_sample)
    waypoint_sample['time'] = waypoint_sample.index.get_level_values('timestamp').strftime("%H:%M:%S")

    # Create waypoints buffer
    buffer = waypoint_sample.buffer(distance=waypoint_sample['accuracy'])
    waypoint_buffer = waypoint_sample.copy()
    waypoint_buffer.set_geometry(buffer, inplace=True)

    # Join waypoints to line
    waypoint_joined = storyline[(storyline['user_id'] == user) & (storyline['end'] > time_from) & (storyline['start'] < time_to)]
    waypoint_joined = convert_timedelta_to_seconds(waypoint_joined)
    waypoint_joined['geometry'] = waypoint_joined.apply(lambda row: join_waypoints(waypoint_sample,row,time_from,time_to),axis=1)

    # Write to file
    print(f'Writing data for {len(waypoint_sample)} raw waypoints...')
    waypoint_sample.to_file('result/sample_trip/waypoint_raw.gpkg', layer='points', driver='GPKG')
    waypoint_joined.to_file('result/sample_trip/waypoint_raw.gpkg', layer='joined', driver='GPKG')
    waypoint_buffer.to_file('result/sample_trip/waypoint_raw.gpkg', layer='accuracy', driver='GPKG')

def write_cleaned_trip(trip_id, storyline=None, waypoints=None):

    # Waypoints sample
    waypoint_sample = clean_trip(trip_id, storyline, waypoints)
    waypoint_sample['time'] = waypoint_sample.index.strftime("%H:%M:%S")
    waypoint_sample = gpd.GeoDataFrame(waypoint_sample,geometry=gpd.points_from_xy(waypoint_sample['x'],waypoint_sample['y'],crs=32632))

    # Joined measurements (skip bad measurements)
    good_measurements = waypoint_sample[~waypoint_sample['bad_measurement']]
    line_geometry = LineString(good_measurements.geometry.tolist())
    waypoint_joined = gpd.GeoDataFrame({'id': [trip_id]}, geometry=[line_geometry], crs=32632)

    # Buffered waypoints
    buffer = waypoint_sample.buffer(distance=waypoint_sample['accuracy'])
    waypoint_accuracy = waypoint_sample.copy()
    waypoint_accuracy['geometry'] = buffer

    # Write
    print("Writing cleaned waypoint data...")
    waypoint_sample.to_file('result/sample_trip/waypoint_cleaned.gpkg', layer = 'points', driver='GPKG')
    waypoint_joined.to_file('result/sample_trip/waypoint_cleaned.gpkg', layer = 'joined', driver='GPKG')
    waypoint_accuracy.to_file('result/sample_trip/waypoint_cleaned.gpkg', layer = 'accuracy', driver='GPKG')

# Writes storyline entry & waypoints map data for a given ID
# If the storyline entry is a trip, it also writes the stay(s) just before and after, if any
def write_raw_entry(storyline_id, storyline=None, waypoints=None):

    # Input database
    if storyline is None:
        storyline = database.get_storylines()

    # User details
    target_row = storyline.loc[storyline_id]
    user = target_row['user_id']
    is_track = target_row['type'] == 'Track'

    # Indentify which indices to keep
    idx_pos = storyline.index.get_loc(storyline_id)
    indices_to_keep = [idx_pos]

    if is_track:
        # Check previous row
        if idx_pos > 0:
            prev_row = storyline.iloc[idx_pos - 1]
            if prev_row['user_id'] == user and prev_row['type'] == 'Stay':
                indices_to_keep.append(idx_pos - 1)

        # Check next row
        if idx_pos < len(storyline) - 1:
            next_row = storyline.iloc[idx_pos + 1]
            if next_row['user_id'] == user and next_row['type'] == 'Stay':
                indices_to_keep.append(idx_pos + 1)

    # Raw storyline sample
    storyline_sample = storyline.iloc[indices_to_keep]
    write_storyline(storyline_sample, filename='result/sample_trip/storyline_raw.gpkg')

    # Raw waypoint sample
    write_raw_waypoints(user, storyline_sample['start'].min(), storyline_sample['end'].max(), storyline_sample, waypoints)

# Writes the
def write_raw_timeframe(user_id, time_from, time_to, storyline=None, waypoint=None):

    # Input database
    if storyline is None:
        storyline = database.get_storylines()

    if isinstance(time_from, str):
        time_from = convert_to_datetime(time_from)

    if isinstance(time_to,str):
        time_to = convert_to_datetime(time_to)

    storyline_sample = storyline[(storyline['user_id'] == user_id) & (storyline['end'] >= time_from) & (storyline['start'] <= time_to)]
    write_storyline(storyline_sample, filename='result/sample_trip/storyline_raw.gpkg')
    write_raw_waypoints(user_id, time_from, time_to, storyline, waypoint)
