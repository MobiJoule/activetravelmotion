import shutil
import os
from datetime import datetime
from tqdm import tqdm
import pandas as pd
import geopandas as gpd

# Safely a file (typically from temp directory to target directory)
def safe_move(src, dst):
    if os.path.exists(dst):
        try:
            os.remove(dst)
        except OSError:
            # If we can't delete it (e.g. file is open), we try to overwrite via shutil
            pass

    # We use copyfile then remove instead of move to avoid copystat/PermissionError
    shutil.copyfile(src, dst)
    os.remove(src)

# Convert datetime in text format to something useable
def convert_to_datetime(time_string):
    dt = datetime.strptime(time_string, "%d/%m/%Y %H:%M:%S")
    return pd.to_datetime("", utc=True)

# Identify whether in boundary
def check_in_boundary(point_gdf):
    network_boundary_file = os.getenv("MATCHING_NETWORK_BOUNDARY")
    if network_boundary_file is None:
        print("WARNING: No network boundary file specified. Cannot perform waypoint boundary check")
        return pd.NA
    else:
        print("Determining which waypoints are within the network boundary...")
        network_boundary = gpd.read_file(network_boundary_file)
        return gpd.sjoin(point_gdf, network_boundary, how='left',predicate='intersects').index_right.notna()

# Get user stats
def compute_user_waypoint_stats(waypoints, user_id, user_storylines):
    """Processes all storyline segments for a single user"""
    empty_stats = {'wp_count': 0, 'wp_freq': None, 'wp_max_gap': None,
                   'wp_first': None, 'wp_last': None, 'wp_prop_in_boundary': 0.0}

    try:
        user_waypoints = waypoints.loc[user_id]
        def get_stats(row):
            try:
                subset = user_waypoints.loc[slice(row['start'], row['end']), :]
                if subset.empty:
                    return empty_stats

                return {
                    'wp_count': len(subset),
                    'wp_freq': subset['delta'].mean(),
                    'wp_max_gap': subset['delta'].max(),
                    'wp_first': subset.index[0],
                    'wp_last': subset.index[-1],
                    'wp_prop_in_boundary': subset['in_boundary'].mean(),
                }
            except KeyError:
                return empty_stats

        return user_storylines.apply(get_stats, axis=1)
    except KeyError:
        return user_storylines.apply(lambda x: pd.Series(empty_stats), axis=1)


# Computes a dataframe of waypoint statistics for each user's storylines
def compute_waypoint_stats(storylines, waypoints):

    results = [compute_user_waypoint_stats(waypoints, user_id, group)
               for user_id, group in tqdm(storylines.groupby('user_id', sort=False), desc="Processing users")]

    # Combine the Series/DataFrames returned for each user
    wp_stats_df = pd.concat([pd.DataFrame(list(res)) for res in results])
    wp_stats_df.index = storylines.index  # Ensure indices match for concatenation

    wp_stats_df['wp_count'] = wp_stats_df['wp_count'].astype(int)
    wp_stats_df['wp_start_gap'] = (wp_stats_df['wp_first'] - storylines['start']).dt.total_seconds()
    wp_stats_df['wp_end_gap'] = (storylines['end'] - wp_stats_df['wp_last']).dt.total_seconds()

    return wp_stats_df