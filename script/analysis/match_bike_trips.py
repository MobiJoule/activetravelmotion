from script.clean import get_cleaned_linestring
from script.database.database import get_waypoints
from script.database.dtumobilitysurvey.load import load_dtumobilitysurvey
from script.database.emotionalcities.load import load_emotionalcities
from script.filter.smooth2D import get_smoothed_linestring
from script.maps import *
from tqdm import tqdm

from script.matching.matching import map_match_trips, create_matching_input
from script.matching.results import postprocess_matching_output

#### SCRIPT TO MAP-MATCH ALL BIKE TRIPS #####

RESULT_DIR = "result/dtumobilitysurvey/"

# Load database
load_dtumobilitysurvey()
# load_emotionalcities()

# Setup tqdm (for progress bar)
tqdm.pandas()

# Get storyline for ALL users
storyline = database.get_storylines()

# Filter storyline to usable bike trips (& write out)
bike_trips = storyline[(storyline['mode'] == 'Mode::Bicycle') & (storyline['wp_count'] > 5) & (storyline['wp_prop_in_boundary'] == 1)].copy()

# Clean geometries and identify bad measurements
print("Identifying bad measurements and cleaning geometries...")
cleaned_geometry = bike_trips.index.to_series().progress_apply(get_cleaned_linestring)

#Identify trips where cleaned geometries couldn't be created
if cleaned_geometry.isna().any():
    print("Cleaned geometries couldn't be created for the following trips:")
    print(cleaned_geometry[cleaned_geometry.isna()].index.tolist())

# Keep only trips that could be cleaned (i.e., had sufficient waypoints)
bike_trips = bike_trips[cleaned_geometry.notna()]
cleaned_geometry = cleaned_geometry[cleaned_geometry.notna()]

# Smoothed geometry
print("Smoothing geometries...")
# smoothed_geometry = bike_trips.index.to_series().progress_apply(get_smoothed_linestring, fixed_interval=False)
# smoothed_geometry_1s = bike_trips.index.to_series().progress_apply(get_smoothed_linestring, fixed_interval=True)

# Raw geometries (for visualisation only, doesn't need to run)
# raw_geometry = bike_trips.index.to_series().progress_apply(lambda x: LineString(get_waypoints(x).geometry.tolist()))

# Write out new geometries (so far)
# write_storyline(bike_trips, filename=RESULT_DIR +'bike_trips/original.gpkg')
# write_storyline(bike_trips, new_geometry=raw_geometry, filename=RESULT_DIR +'bike_trips/raw.gpkg')
# write_storyline(bike_trips, new_geometry=cleaned_geometry, filename=RESULT_DIR +'bike_trips/cleaned.gpkg')
# write_storyline(bike_trips, new_geometry=smoothed_geometry, filename=RESULT_DIR +'bike_trips/smoothed.gpkg')
# write_storyline(bike_trips, new_geometry=smoothed_geometry_1s , filename=RESULT_DIR +'bike_trips/smoothed_1s.gpkg')

##### MAP-MATCHING STEP #####
matching_input_filename = RESULT_DIR +'matching/all_bike_trips_input.csv'
matching_output_filename = RESULT_DIR +'matching/all_bike_trips_result.gpkg'

# OPTION 1: Write out and then match as a separate process
create_matching_input(bike_trips, file_path=matching_input_filename)

# OPTION 2: Do it all here
# map_match_trips(bike_trips, output_file=matching_output_filename, input_file = matching_input_filename) # To run map-matching

##### PROCESS AND WRITE OUT MAP-MATCHING RESULTS #####
# (paths, segments, matches) = postprocess_matching_output(matching_output_filename, id_lookup=database.create_id_lookup())
# paths.to_file(RESULT_DIR +'bike_trips/matched.gpkg', driver='GPKG', layer='paths')
# segments.to_file(RESULT_DIR +'bike_trips/matched.gpkg', driver='GPKG', layer='segments')
# matches.to_file(RESULT_DIR +'bike_trips/matched.gpkg', driver='GPKG', layer='matches')