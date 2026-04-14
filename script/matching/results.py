import os
import numpy as np
import pandas as pd
import geopandas as gpd
import dotenv
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from typing import Optional
from script.database import database

# Load environment variables
dotenv.load_dotenv()

# Database for storing results
_paths: Optional[gpd.GeoDataFrame] = None
_segments: Optional[gpd.GeoDataFrame] = None
_matches: Optional[gpd.GeoDataFrame] = None

def empty_results_error():
    raise Exception("Results missing!")

# Load results
def load_matching_results(filepath, network=None, id_lookup=None):
    global _paths, _segments, _matches
    _paths, _segments, _matches = postprocess_matching_output(filepath, network, id_lookup)

# Get results
def get_paths(id=None):
    if _paths is None:
        empty_results_error()
    if id is not None:
        return _paths.loc[id]
    return _paths

def get_segments(id=None):
    if _segments is None:
        empty_results_error()
    if id is not None:
        return _segments.loc[id]
    return _segments

def get_matches(id=None):
    if _matches is None:
        empty_results_error()
    if id is not None:
        return _matches.loc[id]
    else:
        return _matches

def smoothness(surface):

    smoothness_groups = {
        1.0: ["paved", "asphalt"],
        0.4: ["unhewn_cobblestone", "grass", "dirt/sand", "grass_paver;sand"],
        0.6: ["cobblestone", "sett", "earth", "dirt", "grass_paver", "wood"],
        0.9: ["concrete", "compacted"],
        0.8: ["concrete:lanes", "concrete:plates"],
        0.7: ["paving_stones", "stone", "pebblestone", "fine_gravel", "gravel", "ground", "unpaved"],
        0.2: ["sand", "mud", "woodchips", "stepping_stones"],
    }
    smoothness_map = {surface: val for val, surfaces in smoothness_groups.items() for surface in surfaces}
    return surface.map(smoothness_map).fillna(0.8)

def get_matches_coords(match_line):
    if match_line is None or (hasattr(match_line, "is_empty") and match_line.is_empty):
        raise Exception("Empty geometry!")

    coords = list(match_line.coords)
    if len(coords) != 2:
        raise ValueError("Matches LineString should have exactly two points.")

    return coords[0][0], coords[0][1], coords[1][0], coords[1][1]

def identify_loop_segments(trajectory_segments):
    """Identify all segments that form part of a loop in the trajectory."""
    loop_mask = np.zeros(len(trajectory_segments), dtype=bool)

    # Extract first and last points for all segments as arrays
    first_points = np.array([g.coords[0] for g in trajectory_segments.geometry])
    last_points = np.array([g.coords[-1] for g in trajectory_segments.geometry])

    # For each segment, check if its last point matches any previous segment's first point
    for idx in range(1, len(trajectory_segments)):

        # Vectorized comparison: check if last_point[idx] matches any first_points[0:idx]
        matches = np.all(last_points[idx] == first_points[:idx], axis=1)

        if np.any(matches):
            match_idx = np.where(matches)[0][0]  # Get first match
            loop_mask[match_idx:idx+1] = True

    return pd.Series(loop_mask, index=trajectory_segments.index)

def process_track_group(args):
    """Process a single track group for parallel execution."""
    track_id, group_data = args
    return track_id, identify_loop_segments(group_data)

def postprocess_matching_output(result_filepath, network=None, id_lookup=None):

    print("LOADING MATCHING RESULTS FROM " + result_filepath + "...")

    def lookup_id(track_ids):
        if id_lookup is None:
            return track_ids
        else:
            return track_ids.map(id_lookup)

    # Read network (if not given)
    if network is None:
        print("Loading network...")
        network = gpd.read_file(os.environ['MATCHING_NETWORK'])

    # Select relevant and format relevant network columns
    network = network[['network_id','u','v','gradient','surface']]
    network['smoothness'] = smoothness(network['surface'])
    network.rename(columns={'network_id':'link_id'}, inplace=True)
    network[['link_id','u','v']] = network[['link_id','u','v']].astype("Int64")

    # PATHS
    print("Loading paths...")
    paths = gpd.read_file(result_filepath, layer='paths')
    paths['length'] = paths.geometry.length
    paths['id'] = lookup_id(paths['track'])
    paths.drop(columns=['track','sid'], inplace=True)
    paths.set_index('id', inplace=True)

    # SEGMENTS
    print("Loading segments...")
    segments = gpd.read_file(result_filepath, layer='segments')
    segments['link_id'] = segments['type'].astype("Int64")
    segments = segments.merge(network,on='link_id', how='left')
    segments['id'] = lookup_id(segments['track'])
    segments.drop(columns=['track','sid','type'], inplace=True)
    segments.set_index(['id','subtrack'], inplace=True)

    # Offroad segments
    g = segments.groupby(level='id')
    segments = segments.assign(
        length=segments.geometry.length,
        smoothness=segments['smoothness'].fillna(0.7),
        off=segments["link_id"].isna(),
        offHead=lambda df: g["link_id"].transform(lambda s: s.notna().cumsum().eq(0)),
        offTail=lambda df: g["link_id"].transform(lambda s: s.notna()[::-1].cumsum().eq(0)[::-1]),
        offMid=lambda df: df["off"] & ~df["offHead"] & ~df["offTail"]
    )
    paths = paths.join(segments.groupby(level='id')[['off', 'offMid', 'offHead', 'offTail']].any(), how='left')

    # MATCHES
    print("Loading matches...")
    matches = gpd.read_file(result_filepath, layer='matches')
    matches['id'] = lookup_id(matches['track'])
    matches[['x0','y0','x1','y1']] = pd.DataFrame(matches.geometry.apply(get_matches_coords).tolist(),index=matches.index)
    matches = (
        matches.assign(
            err=matches.geometry.length,
            angle=np.where((matches['y1'] == matches['y0']) & (matches['x1'] == matches['x0']),np.nan,
                           np.arctan2(matches['y1'] - matches['y0'], matches['x1'] - matches['x0'])),
            sequence=matches.groupby('id').cumcount()+1,
            segments=matches['subtrack']
        ).drop(columns=['track','sid','subtrack']))
    matches.set_index(['id','sequence'], inplace=True)

    # Identify loops
    threads = cpu_count() - 2
    print(f'Identifying loops using {threads} threads...')

    # Prepare data for parallel processing
    track_groups = [(track_id, group) for track_id, group in segments.groupby(level='id')]

    # Process in parallel
    with Pool(threads) as pool:
        results = list(tqdm(pool.imap(process_track_group, track_groups),
                            total=len(track_groups),
                            desc="Processing tracks"))

    # Combine results
    segments['loop'] = pd.concat([result for _, result in results])
    paths['has_loop'] = segments.groupby(level='id')[['loop']].any().join(paths,how='right')['loop']

    # Add network distance to matches by summing segment lengths
    matches['dist_net'] = (
        matches[['segments']]
        .loc[matches.index.repeat(matches['segments'])]
        .assign(subtrack=lambda df: df.groupby(level='id').cumcount() + 1)
        .reset_index().set_index(['id','subtrack'])
        .join(segments[['length']])
        .groupby(['id','sequence'])[['length']]
        .sum()
        .join(matches, how='right')['length']
        .fillna(0)
    )

    # Group by id
    g = matches.groupby(level='id')
    matches['dist_traj'] = np.sqrt(g['x0'].diff(-1)**2 + g['y0'].diff(-1)**2)
    matches['dist_traj_max'] = np.maximum(matches['dist_traj'].fillna(0), g['dist_traj'].shift(-1).fillna(0))

    # # Shorten network distance at right turns to account for corner-cutting & geometry inaccuracy
    # # Old script for right-turn shortening via initial matches, but this doesn't work anymore todo: remove all this
    # matches['offset'] = np.minimum(15., matches['err']) + g['err'].transform(lambda x: np.minimum(15., x.shift(-1)))
    # matches['diff_angle'] = g['angle'].transform(lambda x: (x.diff(-1)) % (2 * np.pi))
    # matches['rt_angle'] = matches['diff_angle'].where(matches['diff_angle'] < np.pi)
    # matches['dist_rm'] = np.clip(matches['offset'] * np.tan(matches['rt_angle'] / 2),
    #                             a_min=0, a_max=np.maximum(0, matches['dist_net'] - matches['dist_traj']))
    # matches['dist_net_short'] = np.where(matches['rt_angle'].isna(), matches['dist_net'],
    #                                     matches['dist_net'] - matches['dist_rm'])
    # matches['shortening_factor'] = matches['dist_net_short'] / matches['dist_net']
    #
    # # Cumulative distance from trajectory start
    # matches['s'] = g['dist_net'].cumsum()
    # matches['s_short'] = g['dist_net_short'].cumsum()

    # Return all
    return paths, segments, matches


# Replace storyline geometry with matched paths
def get_matched_paths(result_filepath, storyline = None):
    if storyline is None:
        storyline = database.get_storylines()

    id_lookup = database.create_id_lookup(storyline)

    # Read map-matches
    print("Loading map-matching result...")
    paths = gpd.read_file(result_filepath, layer='paths')
    paths['id'] = paths['track'].map(id_lookup)
    paths.set_index('id', inplace=True)

    # Attach to storyline
    result = storyline.loc[paths.index].copy()
    result['geometry'] = paths['geometry']
    result.sort_values(['user_id', 'started_at'], inplace=True)
    return result