from script.maps import *
from tqdm import tqdm

from script.matching.matching import map_match_trips

#### SCRIPT TO MAP-MATCH ALL TRIPS OF A GIVEN USER #####

# Setup tqdm (for progress bar)
tqdm.pandas()

# Get storyline for the user
storyline = database.get_storylines(user_id="d74d8c05-c755-4e08-ae08-737ed375a4ca")

# Filter storyline to usable bike trips (& write out)
bike_trips = storyline[(storyline['mode'] == 'Mode::Bicycle') & (storyline['wp_count'] > 5) & (storyline['wp_prop_in_boundary'] == 1)].copy()
# write_storyline(bike_trips, filename='result/gis/user_sample/original.gpkg')
#
# # Cleaned geometries (for visualisation only, doesn't need to run)
# cleaned_geometry = bike_trips.index.to_series().progress_apply(get_cleaned_linestring)
# write_storyline(bike_trips, new_geometry=cleaned_geometry, filename='result/gis/user_sample/cleaned.gpkg')
#
# # Smoothed geometries using kalman filter (& write out)
# smoothed_geometry = bike_trips.index.to_series().progress_apply(get_smoothed_linestring, fixed_interval=False)
# write_storyline(bike_trips, new_geometry=smoothed_geometry, filename='result/gis/user_sample/smoothed.gpkg')

# Run map-matching using smoothed geometry (& write out)
map_match_trips(bike_trips, output_file = 'result/matching/single_trip_matched.gpkg')

