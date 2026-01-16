"""
Kalman filter implementation for 1D sensor fusion.

State vector: x = [position, velocity, bias]ᵀ
Inputs: IMU acceleration (high rate), GPS position (low rate)
"""
import numpy as np


class KalmanFilter1D:
    """
    1D Kalman filter for IMU-GPS fusion with bias estimation.
    
    State:
        x = [position, velocity, acceleration_bias]ᵀ
    
    Dynamics:
        position ← position + velocity * dt + 0.5 * (accel - bias) * dt²
        velocity ← velocity + (accel - bias) * dt
        bias ← bias (random walk)
    
    Measurements:
        GPS provides position only
    """
    
    def __init__(self, dt: float, Q: np.ndarray, R: float, 
                 initial_state: np.ndarray = None, 
                 initial_covariance: float = 100.0):
        """
        Initialize Kalman filter.
        
        Args:
            dt: Time step (IMU sample rate) [s]
            Q: Process noise covariance matrix (3x3) [various units]
            R: Measurement noise variance (GPS) [m²]
            initial_state: Initial state estimate [position, velocity, bias]
            initial_covariance: Initial uncertainty [units²]
        """
        self.dt = dt
        
        # State transition matrix (discrete-time)
        # x_k = F @ x_{k-1} + B @ u_k
        self.F = np.array([
            [1.0, dt,   0.0],  # position = position + velocity*dt
            [0.0, 1.0,  0.0],  # velocity = velocity + accel*dt
            [0.0, 0.0,  1.0]   # bias = bias (constant, random walk)
        ])
        
        # Control input matrix
        # Maps acceleration (minus bias) to state
        self.B = np.array([
            [0.5 * dt**2],  # position contribution
            [dt],           # velocity contribution
            [0.0]           # no direct bias contribution
        ])
        
        # Measurement matrix (GPS measures position only)
        # z_k = H @ x_k
        self.H = np.array([[1.0, 0.0, 0.0]])
        
        # Noise covariances
        self.Q = Q  # Process noise
        self.R = np.array([[R]])  # Measurement noise
        
        # State estimate and covariance
        if initial_state is not None:
            self.x = initial_state.reshape(3, 1)
        else:
            self.x = np.zeros((3, 1))
        
        self.P = np.eye(3) * initial_covariance
        
        # Store history for analysis
        self.state_history = [self.x.copy()]
        self.covariance_history = [self.P.copy()]
        self.innovation_history = []
        
    def predict(self, u: float):
        """
        Prediction step (time update).
        
        Uses IMU acceleration measurement to propagate state forward.
        
        Args:
            u: IMU acceleration measurement [m/s²]
        """
        # Bias-corrected acceleration
        u_corrected = u - self.x[2, 0]
        
        # Predict state
        # x̂⁻ = F @ x̂⁺ + B @ u
        self.x = self.F @ self.x + self.B * u_corrected
        
        # Predict covariance
        # P⁻ = F @ P⁺ @ Fᵀ + Q
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        # Store for analysis
        self.state_history.append(self.x.copy())
        self.covariance_history.append(self.P.copy())
        
    def update(self, z: float):
        """
        Update step (measurement update).
        
        Uses GPS position measurement to correct state estimate.
        
        Args:
            z: GPS position measurement [m]
        """
        # Innovation (measurement residual)
        # ỹ = z - H @ x̂⁻
        y = z - (self.H @ self.x)[0, 0]
        self.innovation_history.append(y)
        
        # Innovation covariance
        # S = H @ P⁻ @ Hᵀ + R
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain
        # K = P⁻ @ Hᵀ @ S⁻¹
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update state estimate
        # x̂⁺ = x̂⁻ + K @ ỹ
        self.x = self.x + K * y
        
        # Update covariance (Joseph form for numerical stability)
        # P⁺ = (I - K @ H) @ P⁻ @ (I - K @ H)ᵀ + K @ R @ Kᵀ
        I_KH = np.eye(3) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        
        # Store updated state
        self.state_history[-1] = self.x.copy()
        self.covariance_history[-1] = self.P.copy()
        
    def get_state(self) -> tuple:
        """
        Get current state estimate.
        
        Returns:
            tuple: (position [m], velocity [m/s], bias [m/s²])
        """
        return self.x[0, 0], self.x[1, 0], self.x[2, 0]
    
    def get_covariance(self) -> np.ndarray:
        """
        Get current state covariance matrix.
        
        Returns:
            3x3 covariance matrix
        """
        return self.P.copy()
    
    def get_position_std(self) -> float:
        """Get position uncertainty (1-sigma) [m]."""
        return np.sqrt(self.P[0, 0])
    
    def get_velocity_std(self) -> float:
        """Get velocity uncertainty (1-sigma) [m/s]."""
        return np.sqrt(self.P[1, 1])
    
    def get_bias_std(self) -> float:
        """Get bias uncertainty (1-sigma) [m/s²]."""
        return np.sqrt(self.P[2, 2])
    
    def get_innovation_statistics(self) -> tuple:
        """
        Compute innovation sequence statistics.
        
        For filter validation:
        - Mean should be ~0 (unbiased)
        - Sequence should be white (uncorrelated)
        
        Returns:
            tuple: (mean, std, normalized_innovations)
        """
        innovations = np.array(self.innovation_history)
        mean = np.mean(innovations)
        std = np.std(innovations)
        
        return mean, std, innovations
    
    def reset(self, initial_state: np.ndarray = None, 
              initial_covariance: float = 100.0):
        """
        Reset filter to initial conditions.
        
        Args:
            initial_state: New initial state [position, velocity, bias]
            initial_covariance: New initial uncertainty
        """
        if initial_state is not None:
            self.x = initial_state.reshape(3, 1)
        else:
            self.x = np.zeros((3, 1))
        
        self.P = np.eye(3) * initial_covariance
        
        self.state_history = [self.x.copy()]
        self.covariance_history = [self.P.copy()]
        self.innovation_history = []


def tune_process_noise(dt: float, sigma_accel: float = 0.1, 
                       sigma_bias_drift: float = 0.001) -> np.ndarray:
    """
    Helper function to construct Q matrix from physical parameters.
    
    Args:
        dt: Time step [s]
        sigma_accel: Acceleration noise [m/s²]
        sigma_bias_drift: Bias drift rate [m/s²/√s]
        
    Returns:
        3x3 process noise covariance matrix
    """
    # Simplified Q matrix (diagonal)
    # More sophisticated: use Van Loan discretization
    Q = np.diag([
        0.25 * dt**4 * sigma_accel**2,  # Position variance
        dt**2 * sigma_accel**2,          # Velocity variance
        sigma_bias_drift**2 * dt         # Bias variance (random walk)
    ])
    
    return Q
