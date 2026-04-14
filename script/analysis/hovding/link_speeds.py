import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import MultiPoint
from tqdm import tqdm

from script.filter.smooth_to_line import smooth_to_line, create_matches
from script.matching.results import postprocess_matching_output

INPUT_FILE = "result/hovding/matched/new/batch50k5.gpkg"
OUTPUT_FILE = "result/hovding/smoothed_50k5.parquet"

# Read dates
print("Reading dates...")
dates = ((pd.read_parquet("data/hovding/copenhagen_points_for_mapmatching.parquet",
                         columns=['userid','tripidunique', 'sequence', 'datetime'])
         .rename(columns={'tripidunique': 'id',
                          'userid': 'user_id',
                          'datetime': 'date'})
         .set_index(['id','sequence']))
         .assign(t = (lambda df: (df['date'] - df.groupby(level='id')['date'].transform('first')).dt.total_seconds())))


###### LOAD AND PREPARE INPUTS ######
# Read trajectories
print("Reading raw trajectories...")
trajectories = (gpd.read_file('data/hovding/Trajectories.shp')
                .rename(columns={'tripid': 'id'})
                .set_index('id'))

# Convert to database
print("Processing map-matching results...")
(paths, segments, matches) = postprocess_matching_output(INPUT_FILE)

# Keep only paths without offroad or loops
print("Dropping paths with loops and/or offroad segments...")
paths = paths[(paths['offHead'] == False) & (paths['offMid'] == False) & (paths['has_loop'] == False)]
segments = segments[segments.index.get_level_values('id').isin(paths.index)]
matches = matches[matches.index.get_level_values('id').isin(paths.index)]
trajectories = trajectories[trajectories.index.isin(paths.index)]

# Create waypoints dataframe
print("Creating waypoints dataframe...")
points = (
    trajectories[['geometry']]
    .map(lambda g: MultiPoint(g.coords))
    .explode(index_parts=True)
    .rename_axis(['id', 'sequence'])
)
points.index = points.index.set_levels(points.index.levels[1] + 1, level=1)
points = points.join(dates)
points = points.join(matches.drop(columns = 'geometry'))

# Columns required for kalman filtering
points[['x','y']] = points[['x0','y0']]
points['accuracy'] = points['dist_traj_max']
points['speed'] = float('nan')
points['bad_measurement'] = False

##### CODE TO PROCESS TRIP #####
def process_trip(trip_id, write_debug=False):

    # Path
    trip = points.loc[trip_id]
    trip_path = paths.loc[trip_id].geometry
    trip_segments = segments.loc[trip_id]
    trip_path_length = trip_path.length
    trip_segments_cum_length = trip_segments['length'].cumsum().to_numpy()

    # Check lengths
    if trip_path_length != trip_segments_cum_length[-1]:
        raise ValueError(f"Trip length {trip_path_length} does not match cumulative segment length {trip_segments_cum_length[-1]}")

    # Smooth to line using kalman filter
    try:
        trajectory = smooth_to_line(trip.set_index('t'),trip_path,shorten_right_turns=True)
    except Exception as e:
        print(f"Error processing trip {trip_id}! {e}")
        return None

    # Get link IDs at each position
    segment_indices = np.searchsorted(trip_segments_cum_length, trajectory['position'], side='left')
    trajectory[['link_id']] = trip_segments[['link_id']].iloc[segment_indices].set_index(trajectory.index)

    # Write results to examine in GIS if requested
    if write_debug:
        trajectories.loc[[trip_id]].to_file("result/gis/hovding/sample.gpkg", layer="trajectory", driver="GPKG")
        paths.loc[[trip_id]].to_file("result/gis/hovding/sample.gpkg", layer="path", driver="GPKG")
        matches.loc[trip_id].to_file("result/gis/hovding/sample.gpkg", layer="matches_raw", driver="GPKG")
        trajectory.to_file("result/gis/hovding/sample.gpkg", layer="smoothed", driver="GPKG")
        create_matches(trajectory).to_file("result/gis/hovding/sample.gpkg", layer="matches_smoothed")
        create_matches(trajectory, trip_path, 'c1_pos').to_file("result/gis/hovding/sample.gpkg", layer="candidate1")
        create_matches(trajectory, trip_path, 'c2_pos').to_file("result/gis/hovding/sample.gpkg", layer="candidate2")
        print(f"Wrote results to result/gis/hovding/sample.gpkg")

    # Useful date/time details
    trajectory['user_id'] = dates['user_id'].loc[trip_id,1]
    trajectory['t_rev'] = -1 * trajectory.index[::-1]
    trajectory['t'] = trajectory.index
    trajectory.set_index('date', inplace=True)
    return trajectory[['user_id','t','t_rev','dx_unit','dy_unit','position','speed','acceleration','link_id','geometry']]

#### PREPARE LINK SPEED OUTPUTS ####
sample_results = [process_trip(trip_id) for trip_id in tqdm(paths.index)]

sample_results_combined = pd.concat(
    [trip for trip in sample_results],
    keys=[trip_id for trip_id, trip in zip(paths.index, sample_results)],
    names=['tripid', 'date']
)

# Compute maximum speed and seconds from midnight
sample_results_combined['maximum_speed'] = sample_results_combined.groupby('tripid')['speed'].transform('max')
sample_results_combined['seconds_from_midnight'] = (sample_results_combined.index.get_level_values('date').hour * 3600 +
                                                     sample_results_combined.index.get_level_values('date').minute * 60 +
                                                     sample_results_combined.index.get_level_values('date').second)

# Write to geopackage
sample_results_combined.to_parquet(OUTPUT_FILE)

##### ADDITIONAL ANALYSIS #####
# import os
# import shutil
# from multiprocessing import Pool, cpu_count
# import shapely
# from geopandas import GeoDataFrame
# from shapely.geometry import LineString

# # Read again
# sample_results_combined = gpd.read_parquet("result/hovding_sample_15k.parquet")
#
# # Filter only valid results
# valid_results = sample_results_combined[(sample_results_combined['maximum_speed'] < 10.) &
#                                         (~sample_results_combined['link_id'].isna()) &
#                                         (~sample_results_combined['speed'].isna()) &
#                                         (sample_results_combined['speed'] >= 0) &
#                                         (sample_results_combined['t'] > 30.) &
#                                         (sample_results_combined['t_rev'] < -30.)]
#
# valid_results = (valid_results
#                  .reset_index()
#                  .set_index(['link_id','date','tripid'])
#                  .sort_index())
#
# ##### CREATE NICE NETWORK VISUAL #####
# # Identify all links where we have data
# all_links = valid_results.index.get_level_values(0).unique()
# print(f"Number of unique links with data: {len(all_links)}")
#
# # Read network
# network = gpd.read_file(os.environ['MATCHING_NETWORK'])
# network = network[['network_id','geometry']]
# network = network[network['network_id'].isin(all_links)]
#
# def segmentize_and_split(linestring, max_length=5):
#     """Segmentize then split into separate linestrings"""
#     segmented = shapely.segmentize(linestring, max_segment_length=max_length)
#     coords = list(segmented.coords)
#     return [LineString([coords[i], coords[i + 1]]) for i in range(len(coords) - 1)]
#
# # Break network into segments
# network_segments = network.copy()
# network_segments['geometry'] = network_segments['geometry'].apply(lambda x: segmentize_and_split(x, max_length=5))
# network_segments = network_segments.explode()
# network_segments = GeoDataFrame(network_segments, geometry = 'geometry', crs = 32632)
#
#
#
# # Get centroid of each network segment and compute stats efficiently using multiprocessing
# # Pre-compute centroids
# network_segments['centroid'] = network_segments['geometry'].centroid
#
# # Function to process a single network_id
# def process_network_id(network_id):
#     """Process all segments for a single network_id"""
#     results = []
#
#     # Get all valid results for this link_id once
#     if network_id in valid_results.index.get_level_values('link_id'):
#         link_data = valid_results.loc[network_id, ['speed', 'geometry']].copy()
#         link_geometries = link_data['geometry'].values
#         link_speeds = link_data['speed'].values
#
#         # Get all segments for this link_id
#         link_segments = network_segments[network_segments['network_id'] == network_id]
#
#         # For each segment, compute distances and stats
#         for idx, row in link_segments.iterrows():
#             centroid = row['centroid']
#             # Vectorized distance calculation
#             distances = np.array([geom.distance(centroid) for geom in link_geometries])
#             mask = distances < 20.
#
#             if mask.any():
#                 filtered_speeds = link_speeds[mask]
#                 results.append({
#                     'idx': idx,
#                     'mean_speed': np.nanmean(filtered_speeds),
#                     'median_speed': np.nanmedian(filtered_speeds),
#                     'count': mask.sum()
#                 })
#             else:
#                 results.append({
#                     'idx': idx,
#                     'mean_speed': np.nan,
#                     'median_speed': np.nan,
#                     'count': 0
#                 })
#     else:
#         # No data for this link_id
#         link_segments = network_segments[network_segments['network_id'] == network_id]
#         for idx in link_segments.index:
#             results.append({
#                 'idx': idx,
#                 'mean_speed': np.nan,
#                 'median_speed': np.nan,
#                 'count': 0
#             })
#
#     return results
#
# # Use multiprocessing to parallelize across network_ids
# unique_network_ids = network_segments['network_id'].unique()
# n_processes = max(1, cpu_count() - 1)  # Leave one CPU free
#
# print(f"Processing {len(unique_network_ids)} network IDs using {n_processes} processes...")
# with Pool(processes=n_processes) as pool:
#     results_list = list(tqdm(
#         pool.imap(process_network_id, unique_network_ids),
#         total=len(unique_network_ids)
#     ))
#
# # Flatten results
# stats_list = [item for sublist in results_list for item in sublist]
#
# stats_df = pd.DataFrame(stats_list).set_index('idx')
# network_segments['mean_speed'] = stats_df['mean_speed']
# network_segments['median_speed'] = stats_df['median_speed']
# network_segments['count'] = stats_df['count']
# network_segments = network_segments.drop(columns=['centroid'])
#
# network_segments.to_file("result/hovding/network_segments.gpkg", driver = "GPKG")