from numpy import dot, zeros
import numpy.linalg as linalg


from shapely.geometry import Point
from shapely.ops import nearest_points


def rts_smoother2(Xs, Ps, Fs, Qs, prepared_polygon, polygon):
    print("SMOOTHING SCRIPT STARTING!")
    """
    Runs the Rauch-Tung-Striebel Kalman smoother on a set of
    means and covariances computed by a Kalman filter. The usual input
    would come from the output of `KalmanFilter.batch_filter()`.

    Parameters
    ----------

    Xs : numpy.array
       array of the means (state variable x) of the output of a Kalman
       filter.

    Ps : numpy.array
        array of the covariances of the output of a kalman filter.

    Fs : list-like collection of numpy.array
        State transition matrix of the Kalman filter at each time step.

    Qs : list-like collection of numpy.array, optional
        Process noise of the Kalman filter at each time step.

    Returns
    -------

    x : numpy.ndarray
       smoothed means

    P : numpy.ndarray
       smoothed state covariances

    K : numpy.ndarray
        smoother gain at each step

    pP : numpy.ndarray
       predicted state covariances

    Examples
    --------

    .. code-block:: Python

        zs = [t + random.randn()*4 for t in range (40)]

        (mu, cov, _, _) = kalman.batch_filter(zs)
        (x, P, K, pP) = rts_smoother(mu, cov, kf.F, kf.Q)
    """

    if len(Xs) != len(Ps):
        raise ValueError("length of Xs and Ps must be the same")

    n = Xs.shape[0]
    dim_x = Xs.shape[1]

    # smoother gain
    K = zeros((n, dim_x, dim_x))
    x, P, pP = Xs.copy(), Ps.copy(), Ps.copy()

    for k in range(n - 2, -1, -1):
        pP[k] = dot(dot(Fs[k], P[k]), Fs[k].T) + Qs[k]

        # pylint: disable=bad-whitespace
        K[k] = dot(dot(P[k], Fs[k].T), linalg.inv(pP[k]))
        x[k] += dot(K[k], x[k + 1] - dot(Fs[k], x[k]))

        # Project estimated position to network (maybe need to also project speed?)
        pt = Point(x[k,0], x[k,2])

        print('SMOOTH: Checking geometry...')
        if not prepared_polygon.contains(pt):
            print(f'Point at time {k} not in polygon! Snapping')
            nearest = nearest_points(polygon, pt)[0]
            x[k,0] = nearest.x
            x[k,2] = nearest.y
        print('Geometry inside polygon!')

        P[k] += dot(dot(K[k], P[k + 1] - pP[k]), K[k].T)

    return (x, P, K, pP)