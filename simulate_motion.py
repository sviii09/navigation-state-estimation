"""
Ground truth motion generation for sensor fusion simulation.
"""
import numpy as np


class GroundTruth:
    """Generate ground truth motion profiles."""
    
    def __init__(self, dt: float, T: float):
        """
        Initialize ground truth generator.
        
        Args:
            dt: Time step [s]
            T: Total simulation time [s]
        """
        self.dt = dt
        self.t = np.arange(0, T, dt)
        self.n = len(self.t)
        
    def generate_sinusoidal(self) -> tuple:
        """
        Generate sinusoidal motion profile (realistic for vehicle dynamics).
        
        Returns:
            tuple: (time, position, velocity, acceleration) arrays
        """
        # Periodic motion with linear drift
        omega = 2 * np.pi / 10.0  # 10s period
        
        position = 10 * self.t + 5 * np.sin(omega * self.t)
        velocity = 10 + 5 * omega * np.cos(omega * self.t)
        acceleration = -5 * omega**2 * np.sin(omega * self.t)
        
        return self.t, position, velocity, acceleration
    
    def generate_constant_velocity(self, v0: float = 20.0) -> tuple:
        """
        Generate constant velocity motion.
        
        Args:
            v0: Constant velocity [m/s]
            
        Returns:
            tuple: (time, position, velocity, acceleration) arrays
        """
        position = v0 * self.t
        velocity = np.full_like(self.t, v0)
        acceleration = np.zeros_like(self.t)
        
        return self.t, position, velocity, acceleration
    
    def generate_acceleration_profile(self, a_max: float = 2.0, 
                                     T_accel: float = 5.0) -> tuple:
        """
        Generate motion with acceleration and deceleration phases.
        
        Args:
            a_max: Maximum acceleration [m/s²]
            T_accel: Acceleration duration [s]
            
        Returns:
            tuple: (time, position, velocity, acceleration) arrays
        """
        position = np.zeros_like(self.t)
        velocity = np.zeros_like(self.t)
        acceleration = np.zeros_like(self.t)
        
        for i in range(1, self.n):
            t = self.t[i]
            
            # Define acceleration profile
            if t < T_accel:
                acc = a_max
            elif t < 2 * T_accel:
                acc = -a_max
            else:
                acc = 0
            
            acceleration[i] = acc
            velocity[i] = velocity[i-1] + acc * self.dt
            position[i] = position[i-1] + velocity[i] * self.dt
        
        return self.t, position, velocity, acceleration