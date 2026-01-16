"""
GPS sensor simulation with realistic measurement noise.
"""
import numpy as np


class GPSSensor:
    """
    Simulate GPS position measurements.
    
    Characteristics:
    - Low update rate (typically 1-10 Hz)
    - Additive white Gaussian noise
    - No drift (unlike IMU)
    - Realistic noise: ~5-10m for civilian receivers
    """
    
    def __init__(self, sigma_noise: float):
        """
        Initialize GPS sensor.
        
        Args:
            sigma_noise: Measurement noise standard deviation [m]
        """
        self.sigma_noise = sigma_noise
        self.measurement_count = 0
        
    def measure(self, true_position: float) -> float:
        """
        Generate noisy GPS position measurement.
        
        Args:
            true_position: True position [m]
            
        Returns:
            Measured position [m]
        """
        noise = np.random.normal(0, self.sigma_noise)
        self.measurement_count += 1
        
        return true_position + noise
    
    def get_accuracy(self) -> float:
        """Return sensor accuracy (1-sigma) [m]."""
        return self.sigma_noise
    
    def reset(self):
        """Reset measurement counter."""
        self.measurement_count = 0


class GPSRealisticModel:
    """
    More realistic GPS model with additional effects.
    
    Includes:
    - HDOP (Horizontal Dilution of Precision) effects
    - Multipath errors
    - Atmospheric delays
    - Satellite geometry effects
    """
    
    def __init__(self, base_sigma: float = 5.0):
        """
        Initialize realistic GPS model.
        
        Args:
            base_sigma: Base measurement noise (good conditions) [m]
        """
        self.base_sigma = base_sigma
        
    def measure_with_hdop(self, true_position: float, hdop: float = 1.0) -> float:
        """
        Generate GPS measurement with HDOP scaling.
        
        Args:
            true_position: True position [m]
            hdop: Horizontal Dilution of Precision (1.0 = ideal, >5 = poor)
            
        Returns:
            Measured position [m]
        """
        # Noise scales with HDOP
        effective_sigma = self.base_sigma * hdop
        noise = np.random.normal(0, effective_sigma)
        
        return true_position + noise
    
    def simulate_multipath(self, true_position: float, 
                          multipath_sigma: float = 2.0) -> float:
        """
        Add multipath error (signal reflections from buildings, terrain).
        
        Args:
            true_position: True position [m]
            multipath_sigma: Multipath error magnitude [m]
            
        Returns:
            Position with multipath error [m]
        """
        # Multipath often has non-zero mean (systematic bias)
        multipath_error = np.random.normal(0, multipath_sigma)
        base_noise = np.random.normal(0, self.base_sigma)
        
        return true_position + base_noise + multipath_error
    
    def simulate_outage(self, available: bool, true_position: float) -> tuple:
        """
        Simulate GPS outage (tunnel, urban canyon, etc.).
        
        Args:
            available: Whether GPS signal is available
            true_position: True position [m]
            
        Returns:
            tuple: (measurement or None, validity flag)
        """
        if not available:
            return None, False
        
        noise = np.random.normal(0, self.base_sigma)
        return true_position + noise, True
