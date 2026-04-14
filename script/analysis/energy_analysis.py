from script.clean import clean_trip
from script.energy.energy import bike_energy, walk_energy
from script.filter.smooth2D import smooth_trip
from script.filter.smooth_to_line import smooth_to_line, create_matches
from script.maps import write_raw_entry, write_cleaned_trip

import numpy as np
import os
import geopandas as gpd
import matplotlib.pyplot as plt

from script.matching.results import get_paths, get_segments, get_matches

# Get smoothed trajectories for each trip
def walk_motion_energy(trip_id):

    trip = smooth_trip(trip_id, write_smoothed_points=False)
    trip['mmet'] = walk_energy(trip, speed_var_name = 'v',slope_var_name = None)

    points = gpd.points_from_xy(trip['x'],trip['y'])

    trip = gpd.GeoDataFrame(trip, geometry=points, crs=os.environ["EPSG_32632"])

    return trip

def bike_motion_energy(trip_id):

    #Get trip details
    trip = clean_trip(trip_id).reset_index(names = 'date').set_index('t')
    trip_path = get_paths(trip_id).geometry
    trip_segments = get_segments(trip_id)
    trip_path_length = trip_path.length
    trip_segments_cum_length = trip_segments['length'].cumsum().to_numpy()

    # Check lengths
    if trip_path_length != trip_segments_cum_length[-1]:
        raise ValueError(f"Trip length {trip_path_length} does not match cumulative segment length {trip_segments_cum_length[-1]}")

    # Smooth to line using kalman filter
    try:
        trajectory = smooth_to_line(trip, trip_path)
    except Exception as e:
        print(f"Error processing trip {trip_id}! {e}")
        return None

    # Get details of links at each (smoothed) position
    network_variables = ['link_id','gradient', 'surface', 'smoothness']
    segment_indices = np.searchsorted(trip_segments_cum_length, trajectory['position'], side='left')
    trajectory[network_variables] = trip_segments[network_variables].iloc[segment_indices].set_index(trajectory.index)

    # Add reversed time
    trajectory['t_rev'] = -1 * trajectory.index[::-1]

    # Compute energy
    trajectory = trajectory.join(bike_energy(trajectory, detailed=True))

    # Convert to GeoDataFrame
    return trajectory

### PROCESS INDIVIDUAL TRIP ###
def write_bike_trip_detail(trip_id):

    # Initial processing
    write_raw_entry(trip_id)
    write_cleaned_trip(trip_id)
    initial_smoothing = smooth_trip(trip_id, fixed_dt=False)

    # Matching results
    get_paths().loc[[trip_id]].to_file('result/sample_trip/matched_path.gpkg', driver='GPKG', layer='path')
    get_segments(trip_id).to_file('result/sample_trip/matched_segments.gpkg', driver='GPKG')
    get_matches(trip_id).to_file('result/sample_trip/matches_raw.gpkg', driver='GPKG')

    # Smothed trajectory + energy
    trajectory = bike_motion_energy(trip_id)
    trajectory.to_file('result/sample_trip/waypoints_on_path.gpkg', driver='GPKG')
    create_matches(trajectory).to_file('result/sample_trip/matches_smoothed.gpkg', layer='matches_smoothed', driver='GPKG')
    create_matches(trajectory, get_paths(trip_id).geometry, 'c1_pos').to_file("result/sample_trip/matches_smoothed.gpkg", layer="candidate1", driver='GPKG')
    create_matches(trajectory, get_paths(trip_id).geometry, 'c2_pos').to_file("result/sample_trip/matches_smoothed.gpkg", layer="candidate2", driver='GPKG')


    # Plot speed, acceleration, gradient, power_wind, power_road, power_gravity, power_acceleration, power_human, mmet
    variables = ['speed', 'acceleration', 'gradient', 'power_wind', 'power_road',
                 'power_gravity', 'power_acceleration', 'power_human', 'mmet']

    trajectory['mmet'] = np.minimum(trajectory['mmet'],39.)
    trajectory['power_human'] = np.minimum(trajectory['power_human'],500.)

    fig, axes = plt.subplots(len(variables), 1, figsize=(20, 12), sharex=True)

    for ax, var in zip(axes, variables):
        ax.plot(trajectory['date'], trajectory[var])
        ax.set_ylabel(var)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('date')
    plt.tight_layout()
    plt.savefig('result/sample_trip/trajectory_sample.png', dpi=300, bbox_inches='tight')
    plt.show()