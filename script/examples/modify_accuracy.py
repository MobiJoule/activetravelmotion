from script.database import database
from script.filter.smooth2D import smooth_trip
from script.maps import write_cleaned_trip, write_raw_entry
from script.utils import convert_to_datetime

# EXAMPLE: If I modify the accuracy of an (unidentified) bad measurement to become higher, the trajectory becomes more realistic
# In this case, the measurement error wasn't severe enough to be picked up by clean.py

# User
user_id = '71aa32d2-19aa-45d5-b696-484cdaa616ab'
trip_id = '946cf3ac-3203-45de-ad8d-936bd7f1a023' # Some walk trip

# Original match
write_raw_entry(trip_id)
write_cleaned_trip(trip_id)
smooth_trip(trip_id, fixed_dt=True)

# Increase accuracy of problematic waypoints to 100 metres
waypoints_modified = database.get_waypoints(storyline_id=trip_id).copy()
waypoints_modified.loc[(user_id, slice(convert_to_datetime('16/09/2025 17:17:30'),
                                       convert_to_datetime('16/09/2025 17:17:31'))), 'accuracy'] = 100.
write_raw_entry(trip_id, waypoints=waypoints_modified)
write_cleaned_trip(trip_id, waypoints=waypoints_modified)
smooth_trip(trip_id, waypoints=waypoints_modified, fixed_dt=True)