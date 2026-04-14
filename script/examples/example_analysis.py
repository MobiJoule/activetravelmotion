from matplotlib import pyplot as plt

from script.database.dtumobilitysurvey.load import load_dtumobilitysurvey
from script.maps import *
from script.filter.smooth2D import smooth_trip, get_smoothed_linestring
import pandas as pd
from script.matching.matching import get_matched_paths, map_match_trips

#### Open waypoints & storyline ####
load_dtumobilitysurvey()

bike_trips_matched = get_matched_paths(result_filepath='result/matching/all_bike_trips_result.gpkg')

# # Write out storyline for all users as gpkg
# write_storyline(database.get_storylines(),filename='data/gis/storyline.gpkg')
# #
# # # Writing specific time period for a user
# write_raw_timeframe('1edfacae-d673-44a8-bb02-c579e14b2cb9',
#                     "11/10/2025 00:00:00",
#                     "11/10/2025 23:59:00")

#### Some kalman filter examples ####
example_1 = '1edfacae-d673-44a8-bb02-c579e14b2cb9'
example_2 = '8c734660-1389-4326-b030-ea3ac515ede3'
example_3 = '465b38c0-4dc2-4eaa-b8ef-a847b1ad7e60'
example_4 = '33ded1f2-05d3-4ca0-b285-06391ea2c647'
example_5 = '946cf3ac-3203-45de-ad8d-936bd7f1a023'

# Bike examples
example_6 = 'd2a5138b-a1e8-42d9-9624-598ee722afa2'
example_7 = '7a6d4f37-511e-451d-b551-89250576abf5'
example_8 = 'c10aa9af-39c9-4ce5-83c4-adc04814fe4c'
example_9 = 'f30175f3-1d70-47d4-8a1e-f7863cc00304'
example_10 = 'b449a112-dfa6-444d-8837-c1880fc9f46b'
example_11 = 'f60e4f22-ca86-407c-bb46-8ea0faa4557f'

# Write trip GIS data (load into QGIS after running)
test_trip_id = example_8
write_raw_entry(test_trip_id)
(cleaned, outliers) = clean_trip(test_trip_id, debug=True)
write_cleaned_trip(test_trip_id)
trajectory=smooth_trip(test_trip_id, fixed_dt=False)
write_storyline(bike_trips_matched.loc[[test_trip_id]], filename='result/gis/samples/matched_sample.gpkg')
matching_output = trajectory[['x','y','v','xy_covar']]



## PLOT COMPARISON OF COVARIANCE ##
# subset = trajectory[trajectory['measurement'] == True]
#
# plt.figure(figsize=(10, 6))
# plt.scatter(subset['xy_covar'], subset['accuracy'], alpha=0.5, edgecolors='w')
#
# plt.xlim(0,100)
# plt.ylim(0,100)
#
#
# plt.title('Filter XY Covariance vs. GPS Accuracy')
# plt.xlabel('Smoother XY Covariance (xy_covar)')
# plt.ylabel('Reported GPS Accuracy (meters)')
# plt.grid(True, linestyle='--', alpha=0.6)
#
# plt.tight_layout()
# plt.show()


# write_storyline(matched_paths.loc[[test_trip_id]], filename='result/gis/samples/matched_sample.gpkg')
#
# Look into example 11 (check whether result improves by increasing max candidates from 200 to 5000)
trip_11 = database.get_storylines().loc[[example_11]]
trip_11['geometry'] = get_smoothed_linestring(example_11, fixed_interval=False)
trip_11_matched = map_match_trips(trip_11, output_file='result/matching/example_11b.gpkg')
write_storyline(trip_11_matched.loc[[example_11]], filename='result/gis/samples/matched_sample.gpkg')