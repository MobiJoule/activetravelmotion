from bayesian_filters.kalman import ExtendedKalmanFilter
from numpy import dot
import numpy as np



class ExtendedKalmanFilter2(ExtendedKalmanFilter):
    def predict_x(self, u=0, F=None):

        if F is None:
            F = self.F

        self.x = dot(F, self.x) + dot(self.B, u)

    def predict(self, u=0, F=None, Q=None):

        if F is None:
            F = self.F
        if Q is None:
            Q = self.Q

        self.predict_x(u,F)
        self.P = dot(F, self.P).dot(F.T) + Q

        # save prior
        self.x_prior = np.copy(self.x)
        self.P_prior = np.copy(self.P)