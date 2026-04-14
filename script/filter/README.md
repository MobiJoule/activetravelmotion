
# Kalman filter specifications
The kalman filters use the Bayesian Filters python library (https://georgepearse.github.io/bayesian_filters/)

The specifications described below applies guidance and notation consistent with the text "Kalman and Bayesian Filters in Python" 
by Roger R Labbe Jr (https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python)

## Extended kalman filter in 2D
The extended kalman filter in filter/smooth2D.py models movement in open 2D space and then smooths using a Rauch, Tung, and Striebel (RTS) smoother.
The filter inputs recorded waypoint timestamps, X/Y position, accuracy, and recorded speed. 


### Input arguments
**trip_id**: Used to retrieve the trip from the database

**waypoint**:  (optional) Waypoint data, if different from the database

**storyline**:  (optional) Storyline data, if different from the database.

**position_variance_fn**: (optional) custom function to compute variance in position measurements.
If not specified, the default function is used (var_pos = accuracy^2)

**speed_variance_fn**: (optional) custom function to compute variance in speed measurements.
If not specified, the default function is used (var_speed = 1.0)

**spectral_density**: (optional) spectral density of white noise (default is 1.0)

**fixed_dt**: (optional) Whether to use a fixed time delta of one second between states (default is False). If any measurements
have a time delta greater than one second, intermediate states are created without measurements.

### State vector
Position and first derivative in XY components

$$x=
   \begin{bmatrix}
    x & \dot{x} & y & \dot{y}\\
   \end{bmatrix}^{\intercal}$$

### Transition matrix
For each time step $\Delta t$ (default 1 second)

$$F=
   \begin{bmatrix}
    1 & \Delta t & 0 & 0 \\
    0 & 1 & 0 & 0 \\
    0 & 0 & 1 & \Delta t \\
    0 & 0 & 0 & 1 \\
   \end{bmatrix}$$

### Process noise matrix
We use a continuous white noise model

$$Q= 
   \begin{bmatrix}
   \frac{{\Delta t}^{3}}{3} & \frac{{\Delta t}^{2}}{2} & 0 & 0 \\
   \frac{{\Delta t}^{2}}{2} & \Delta t & 0 & 0 \\
   0 & 0 & \frac{{\Delta t}^{3}}{3} & \frac{{\Delta t}^{2}}{2} \\
   0 & 0 & \frac{{\Delta t}^{2}}{2} & \Delta t \\
   \end{bmatrix}\Phi_s$$

where $\Phi_s$ is the spectral density of white noise.

### Measurement vector
Waypoints data includes three measurements: position (x, y) and speed (v)

$$z=
   \begin{bmatrix}
    x & y & v\\
   \end{bmatrix}^{\intercal}$$

### Measurement noise matrix

The measurement noise matrix is estimated based on position variance $\sigma_{p}^{2}$
(same for x and y) and speed variance $\sigma_{v}^{2}$
These are defined by the functions _position_variance_fn_ and _speed_variance_fn_ described above.

$$R=
   \begin{bmatrix}
    \sigma_{p}^{2} & 0 & 0\\
    0 & \sigma_{p}^{2} & 0\\
    0 & 0 & \sigma_{v}^{2}\\
   \end{bmatrix}$$

### Measurement function & jacobian

The computation of speed requires trigonometry, which is nonlinear.
Therefore, this methodology applies an extended kalman filter that linearises the measurement equations 
at each state estimate using the equations:

$$h(\bar{x})=\begin{bmatrix}
    x \\
    y \\
    \sqrt{\dot{x}^2 + \dot{y}^2} \\
   \end{bmatrix}$$


$$H=\frac{\partial h(\bar{x})}{\partial \bar{x}}=
\begin{bmatrix}
    1 & 0 & 0 & 0 \\
    0 & 0 & 1 & 0 \\
    0 & \frac{\dot{x}}{\sqrt{\dot{x}^2 + \dot{y}^2}} & 0 & \frac{\dot{y}}{\sqrt{\dot{x}^2 + \dot{y}^2}}
   \end{bmatrix}$$

## Kalman Filter in 1D
The Kalman filter in filter/smooth_to_line.py models position, speed, and acceleration 
onto a projected one-dimensional line as described above. The output is then smoothed using an RTS smoother.

### Input arguments
**trip**: Dataframe of trip waypoints including the position coordinates (X and Y), accuracy, speed, and whether 
a boolean value 'bad_measurement' describing whether the measurement was flagged as erroneous in clean.py.

**trip_path_geom**:  Geometry of trip path linestring

**acceleration_fn**: (optional) custom function for dummy acceleration measurements.
If not specified, measurements of '0' are inserted for intermediate points between measurements.

**acceleration_variance_fn**: (optional) custom function for the variance of acceleration measurements.
If not specified, a default of 1 is used. 

**position_variance_fn**: (optional) custom function to compute variance in position measurements.
If not specified, the default function is used (var_pos = max(accuracy,distance to path)^2)

**speed_variance_fn**: (optional) custom function to compute variance in speed measurements.
If not specified, the default function is used (var_speed = 1.0)

**spectral_density**: (optional) spectral density of white noise (default is 1.0)

**min_dt**: (optional) minimum time delta between states (default is 1 second). If any measurements
have a time delta greater than this value, intermediate states are created without measurements.

### State vector
Position, velocity and acceleration in one dimension

$$x=
   \begin{bmatrix}
    x & \dot{x} & \ddot{x}\\
   \end{bmatrix}^{\intercal}$$

### Transition matrix
For each time step $\Delta t$ (default 1 second)

$$F=
   \begin{bmatrix}
    1 & \Delta t & \frac{{\Delta t}^{2}}{2} \\
    0 & 1 & \Delta t \\
    0 & 0 & 1 \\
   \end{bmatrix}$$

### Process noise matrix
We use a continuous white noise model

$$Q= 
   \begin{bmatrix}
   \frac{{\Delta t}^{5}}{20} & \frac{{\Delta t}^{4}}{8} & \frac{{\Delta t}^{3}}{6} \\
   \frac{{\Delta t}^{4}}{8} & \frac{{\Delta t}^{3}}{3} & \frac{{\Delta t}^{2}}{2} \\
   \frac{{\Delta t}^{3}}{6} & \frac{{\Delta t}^{2}}{2} & \Delta t  \\
   \end{bmatrix}\Phi_s$$

where $\Phi_s$ is the spectral density of white noise.

### Measurement vector
Four measurements are used: position of first candidate $x_1$, position of second candidate (where relevant) $x_2$,
recorded speed $v$, and acceleration $a$ as defined in acceleration_fn

$$z=
   \begin{bmatrix}
    x_1 & x_2 & v  & a\\
   \end{bmatrix}^{\intercal}$$

### Measurement noise matrix

The measurement noise matrix is estimated based on position variance $\sigma_{x_1}^{2}$ and $\sigma_{x_2}^{2}$ 
as defined in position_variance fn, speed variance $\sigma_{v}^{2}$ as defined in speed_variance_fn, and
acceleration variance $\sigma_{a}^{2}$ as defined in acceleration_variance_fn.

$$R=
   \begin{bmatrix}
    \sigma_{x_1}^{2} & 0 & 0 & 0\\
    0 & \sigma_{x_2}^{2} & 0 & 0\\
    0 & 0 & \sigma_{v}^{2} & 0\\
    0 & 0 & 0 & \sigma_{a}^{2}\\
   \end{bmatrix}$$

### Measurement function

$$H=
\begin{bmatrix}
    1 & 0 & 0 \\
    1 & 0 & 0 \\
    0 & 1 & 0 \\
    0 & 0 & 1 \\
\end{bmatrix}$$