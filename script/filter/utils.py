import numpy as np
from geopandas import GeoDataFrame
from scipy.spatial import distance_matrix

def a_only(n):
    return np.eye(n-1,n)

def a_minus_b(n):
    return a_only(n) - np.eye(n-1,n,k=1)

def diff_prev(n):
    return np.eye(n,k=-1) - np.eye(n)

def diff_next(n):
    return np.eye(n,k=1) - np.eye(n)

def seg_to_both_pts(n):
    return np.eye(n,n-1) + np.eye(n,n-1,k=-1)

def find_minima(points, path, minima=2):

    n = len(points)
    m = len(path.coords)

    dummy_1_row = np.ones((1,n))
    dummy_nan_row = np.full((1,n), np.nan)

    # Distances between waypoints and path points
    dist_mat = distance_matrix(path.coords,points)
    dist2_mat = dist_mat**2

    # Matrix of segment lengths
    l_vec = np.linalg.norm(np.diff(path.coords,axis=0),axis=1)
    l_mat = l_vec.reshape(-1,1) * dummy_1_row
    l2_mat = l_vec.reshape(-1,1)**2 * dummy_1_row

    # Vector and matrix of cumulative lengths
    x_vec = np.insert(np.cumsum(l_vec),0,0)
    x_mat = x_vec.reshape(-1,1) * dummy_1_row

    # Calculate distances, heights, and which split the trajectory
    dists = (a_minus_b(m) @ dist2_mat + l2_mat) / (2 * l_mat)
    heights2 = a_only(m) @ dist2_mat - dists**2
    within = (dists > 0.0001) & (dists < l_mat-0.0001)

    if np.any(within & (heights2 < 0)):
        raise ValueError('Negative height encountered')

    # If the minimum is between two points on the path
    segment_min_x = x_mat + np.vstack([np.where(within,dists,np.nan),dummy_nan_row])
    segment_min_d = np.sqrt(np.vstack([np.where(within,heights2,np.nan),dummy_nan_row]))

    # Identify nodes that are local minima
    pos_slp_before = diff_prev(m) @ dist_mat > 0
    pos_slp_after = diff_next(m) @ dist_mat > 0

    # Default to True for first & last points on path
    pos_slp_before[0,:] = True
    pos_slp_after[-1,:] = True

    not_mid = seg_to_both_pts(m) @ within == 0
    has_node_minima = pos_slp_before & pos_slp_after & not_mid

    # Identify local min
    min_x = np.where(has_node_minima, x_mat, segment_min_x)
    min_d = np.where(has_node_minima, dist_mat, segment_min_d)

    # Find minima for each point
    part_indices = np.argsort(min_d, axis=0)[:minima,:]
    x_minima = min_x[part_indices, np.arange(n)].transpose()
    d_minima = min_d[part_indices, np.arange(n)].transpose()

    return x_minima, d_minima

def add_intermediate_intervals(trip: GeoDataFrame, min_dt):

    # Create new index with intermediate values
    new_indices = []

    for i, idx in enumerate(trip.index):
        new_indices.append(idx)
        if i < len(trip.index) - 1:
            next_idx = trip.index[i + 1]
            dt_val = next_idx - idx
            if dt_val > min_dt:
                # Calculate number of intermediate values needed
                n_intervals = int(np.ceil(dt_val / min_dt))
                # Calculate step size
                step = dt_val / n_intervals

                # Add intermediate index values
                for j in range(1, n_intervals):
                    new_indices.append(round(idx + j * step,3))

    # Reindex with new indices (sorted and deduplicated)
    # Note: Using sorted() on a set of floats preserves precision
    new_trip = trip.reindex(sorted(set(new_indices)))

    return new_trip


def shorten_turns(positions, trip_data):

    positions = np.clip(positions, a_min=0., a_max=np.max(trip_data['s']))
    idx = np.searchsorted(trip_data['s'], positions)

    s = trip_data['s'].to_numpy()
    s_short = trip_data['s_short'].to_numpy()
    m = trip_data['shortening_factor'].to_numpy()

    return s_short[idx] + (positions - s[idx]) * m[idx]

def restore_shortened_turns(positions, trip_matches, ratio_only=False):

    positions = np.maximum.accumulate(np.clip(positions, a_min=0., a_max=np.max(trip_matches['s_short'])))
    idx = np.searchsorted(trip_matches['s_short'], positions)

    m = trip_matches['shortening_factor'].to_numpy()

    if ratio_only:
        return m[idx]
    else:
        s = trip_matches['s'].to_numpy()
        s_short = trip_matches['s_short'].to_numpy()
        return s[idx] + (positions - s_short[idx]) / m[idx]