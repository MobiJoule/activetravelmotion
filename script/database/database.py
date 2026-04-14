import pandas as pd
import geopandas as gpd
from typing import Optional

## DATABASE  ##
_users: Optional[pd.DataFrame] = None
_storylines: Optional[gpd.GeoDataFrame] = None
_waypoints: Optional[gpd.GeoDataFrame] = None

def empty_database_error():
    raise Exception("Database missing!")

def set_database(users: pd.DataFrame, storylines: gpd.GeoDataFrame, waypoints: gpd.GeoDataFrame):
    print("Setting database....")
    global _users, _storylines, _waypoints
    _users = users
    _storylines = storylines
    _waypoints = waypoints

def get_users():
    if _users is None:
        empty_database_error()

    return _users

def get_storylines(user_id=None):
    if _storylines is None:
        empty_database_error()

    if user_id is None:
        return _storylines
    else:
        return _storylines[_storylines['user_id'] == user_id]

def create_id_lookup(storyline=None):
    if storyline is None:
        storyline = get_storylines()

    return storyline.reset_index().set_index('id_int')['id'].to_dict()

def get_waypoints(storyline_id=None, storyline=None, waypoints=None):

    if storyline is None:
        storyline = get_storylines()

    if waypoints is None:
        if _waypoints is None:
            empty_database_error()
        waypoints = _waypoints

    # If no storyline ID given, return all waypoints
    if storyline_id is None:
        return waypoints

    # Lookup details
    try:
        trip_info = storyline.loc[storyline_id]
    except KeyError:
        raise Exception(f"Storyline ID {storyline_id} not found!")

    try:
        # Fast MultiIndex slicing
        return waypoints.loc[(trip_info['user_id'], slice(trip_info['start'], trip_info['end'])), :]
    except KeyError:
        # Case where the user_id or time range doesn't exist in waypoint data
        raise Exception("User ID or time range not found in waypoint data!")