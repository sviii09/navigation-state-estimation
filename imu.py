"""
IMU sensor simulation with realistic noise and bias drift.
"""
import numpy as np


class IMUSensor:
    """
    Simulate an Inertial Measurement Unit (IMU) accelerometer.
    
    Models:
    - White noise (high-frequency random fluctuations)
    - Bias drift (slowly varying offset - random walk process)
    """
    
    def __init__(self, dt: float, sigma_noise: float, sigma_drift: float, 
                 initial_bias: float = 0.0):
        """
        Initialize IMU sensor.
        
        Args:
            dt: Sample time [s]
            sigma_noise: White noise standard deviation [m/s²]
            sigma_drift: Bias drift rate [m/s²/√s] (random walk)
            initial_bias: Initial bias value [m/s²]
        """
        self.dt = dt
        self.sigma_noise = sigma_noise
        self.sigma_drift = sigma_drift
        self.bias = initial_bias
        
        # Store bias history for analysis
        self.bias_history = [initial_bias]
        
    def measure(self, true_acceleration: float) -> float:
        """
        Generate noisy IMU measurement with bias drift.
        
        Args:
            true_acceleration: True acceleration value [m/s²]
            
        Returns:
            Measured acceleration [m/s²]
        """
        # White noise component
        noise = np.random.normal(0, self.sigma_noise)
        
        # Bias random walk
        # Variance grows with sqrt(dt), hence sigma * sqrt(dt)
        bias_increment = np.random.normal(0, self.sigma_drift * np.sqrt(self.dt))
        self.bias += bias_increment
        self.bias_history.append(self.bias)
        
        # Measured = true + bias + noise
        return true_acceleration + self.bias + noise
    
    def reset(self, initial_bias: float = 0.0):
        """
        Reset sensor to initial state.
        
        Args:
            initial_bias: New initial bias [m/s²]
        """
        self.bias = initial_bias
        self.bias_history = [initial_bias]
    
    def get_bias(self) -> float:
        """Return current bias value."""
        return self.bias
    
    def get_bias_history(self) -> list:
        """Return complete bias history."""
        return np.array(self.bias_history)


class IMUBiasModel:
    """
    More sophisticated bias model for advanced simulations.
    
    Includes:
    - Temperature-dependent bias
    - Scale factor errors
    - Cross-axis sensitivity
    """
    
    def __init__(self, bias_nominal: float = 0.05, temp_coeff: float = 0.001):
        """
        Initialize advanced bias model.
        
        Args:
            bias_nominal: Nominal bias at reference temperature [m/s²]
            temp_coeff: Temperature coefficient [m/s²/°C]
        """
        self.bias_nominal = bias_nominal
        self.temp_coeff = temp_coeff
        
    def compute_bias(self, temperature: float, ref_temp: float = 25.0) -> float:
        """
        Compute temperature-dependent bias.
        
        Args:
            temperature: Current temperature [°C]
            ref_temp: Reference temperature [°C]
            
        Returns:
            Temperature-compensated bias [m/s²]
        """
        return self.bias_nominal + self.temp_coeff * (temperature - ref_temp)
