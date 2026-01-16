"""
Main simulation runner for 1D sensor fusion.

Integrates:
- Ground truth motion generation
- IMU and GPS sensor simulation
- Kalman filter estimation
- Performance analysis and visualization
"""
import numpy as np
import matplotlib.pyplot as plt
import os

from simulate_motion import GroundTruth
from imu import IMUSensor
from gps import GPSSensor
from kalman_filter import KalmanFilter1D, tune_process_noise


class SimulationConfig:
    """Simulation configuration parameters."""
    
    def __init__(self):
        # Timing
        self.T = 60.0               # Total simulation time [s]
        self.dt_imu = 0.01          # IMU sample period [s] (100 Hz)
        self.dt_gps = 1.0           # GPS sample period [s] (1 Hz)
        
        # IMU parameters
        self.sigma_imu_noise = 0.1      # IMU white noise [m/s²]
        self.sigma_imu_drift = 0.001    # Bias drift rate [m/s²/√s]
        self.initial_bias = 0.05        # Initial bias [m/s²]
        
        # GPS parameters
        self.sigma_gps = 5.0        # GPS noise [m]
        
        # Kalman filter tuning
        # These are critical - adjust based on sensor characteristics
        self.Q_position = 0.01**2   # Position process noise variance
        self.Q_velocity = 0.1**2    # Velocity process noise variance
        self.Q_bias = 0.001**2      # Bias process noise variance
        
        # Plotting
        self.output_dir = "plots"


def run_simulation(config: SimulationConfig):
    """
    Run complete sensor fusion simulation.
    
    Args:
        config: Simulation configuration
        
    Returns:
        Dictionary containing all simulation results
    """
    print("="*70)
    print("1D SENSOR FUSION SIMULATION")
    print("="*70)
    print(f"Simulation time:    {config.T} s")
    print(f"IMU rate:           {1/config.dt_imu:.1f} Hz")
    print(f"GPS rate:           {1/config.dt_gps:.1f} Hz")
    print(f"IMU noise (σ):      {config.sigma_imu_noise} m/s²")
    print(f"GPS noise (σ):      {config.sigma_gps} m")
    print(f"Initial bias:       {config.initial_bias} m/s²")
    print("="*70 + "\n")
    
    # Generate ground truth motion
    print("Generating ground truth motion...")
    gt = GroundTruth(config.dt_imu, config.T)
    t, pos_true, vel_true, acc_true = gt.generate_sinusoidal()
    n_samples = len(t)
    
    # Initialize sensors
    print("Initializing sensors...")
    imu = IMUSensor(
        dt=config.dt_imu,
        sigma_noise=config.sigma_imu_noise,
        sigma_drift=config.sigma_imu_drift,
        initial_bias=config.initial_bias
    )
    
    gps = GPSSensor(sigma_noise=config.sigma_gps)
    
    # Initialize Kalman filter
    print("Initializing Kalman filter...")
    Q = np.diag([
        config.Q_position,
        config.Q_velocity,
        config.Q_bias
    ])
    R = config.sigma_gps**2
    
    initial_state = np.array([pos_true[0], vel_true[0], 0.0])
    kf = KalmanFilter1D(
        dt=config.dt_imu,
        Q=Q,
        R=R,
        initial_state=initial_state,
        initial_covariance=100.0
    )
    
    # Storage arrays
    pos_kf = np.zeros(n_samples)
    vel_kf = np.zeros(n_samples)
    bias_kf = np.zeros(n_samples)
    pos_imu_only = np.zeros(n_samples)
    vel_imu_only = np.zeros(n_samples)
    acc_measured = np.zeros(n_samples)
    
    pos_gps_measurements = []
    t_gps_measurements = []
    
    pos_std = np.zeros(n_samples)
    vel_std = np.zeros(n_samples)
    bias_std = np.zeros(n_samples)
    
    # Initialize IMU-only integration
    pos_imu = pos_true[0]
    vel_imu = vel_true[0]
    
    # GPS update period
    gps_period = int(config.dt_gps / config.dt_imu)
    gps_counter = 0
    gps_update_count = 0
    
    print("Running simulation...")
    
    # Main simulation loop
    for i in range(n_samples):
        # IMU measurement (every timestep)
        acc_meas = imu.measure(acc_true[i])
        acc_measured[i] = acc_meas
        
        # Kalman filter prediction step
        kf.predict(acc_meas)
        
        # IMU-only integration (naive double integration - will drift)
        vel_imu += acc_meas * config.dt_imu
        pos_imu += vel_imu * config.dt_imu
        pos_imu_only[i] = pos_imu
        vel_imu_only[i] = vel_imu
        
        # GPS measurement (periodic)
        if gps_counter % gps_period == 0:
            pos_meas = gps.measure(pos_true[i])
            kf.update(pos_meas)
            
            pos_gps_measurements.append(pos_meas)
            t_gps_measurements.append(t[i])
            gps_update_count += 1
        
        gps_counter += 1
        
        # Store Kalman filter estimates
        p, v, b = kf.get_state()
        pos_kf[i] = p
        vel_kf[i] = v
        bias_kf[i] = b
        
        # Store uncertainties
        pos_std[i] = kf.get_position_std()
        vel_std[i] = kf.get_velocity_std()
        bias_std[i] = kf.get_bias_std()
    
    print(f"Simulation complete. GPS updates: {gps_update_count}\n")
    
    # Package results
    results = {
        't': t,
        'pos_true': pos_true,
        'vel_true': vel_true,
        'acc_true': acc_true,
        'acc_measured': acc_measured,
        'pos_kf': pos_kf,
        'vel_kf': vel_kf,
        'bias_kf': bias_kf,
        'pos_imu_only': pos_imu_only,
        'vel_imu_only': vel_imu_only,
        'pos_gps': np.array(pos_gps_measurements),
        't_gps': np.array(t_gps_measurements),
        'pos_std': pos_std,
        'vel_std': vel_std,
        'bias_std': bias_std,
        'bias_true': imu.get_bias_history(),
        'innovations': kf.innovation_history
    }
    
    return results


def compute_metrics(results: dict):
    """
    Compute and display performance metrics.
    
    Args:
        results: Simulation results dictionary
    """
    # RMS errors
    error_kf = results['pos_kf'] - results['pos_true']
    error_imu = results['pos_imu_only'] - results['pos_true']
    
    rms_kf = np.sqrt(np.mean(error_kf**2))
    rms_imu = np.sqrt(np.mean(error_imu**2))
    
    # Maximum errors
    max_error_kf = np.max(np.abs(error_kf))
    max_error_imu = np.max(np.abs(error_imu))
    
    # Final bias error
    bias_error = results['bias_kf'][-1] - results['bias_true'][-1]
    
    # Innovation statistics
    innovations = np.array(results['innovations'])
    innovation_mean = np.mean(innovations)
    innovation_std = np.std(innovations)
    
    # Print results
    print("="*70)
    print("PERFORMANCE METRICS")
    print("="*70)
    print(f"Position Estimation:")
    print(f"  RMS Error (Kalman):     {rms_kf:.3f} m")
    print(f"  RMS Error (IMU only):   {rms_imu:.3f} m")
    print(f"  Max Error (Kalman):     {max_error_kf:.3f} m")
    print(f"  Max Error (IMU only):   {max_error_imu:.3f} m")
    print(f"  Improvement factor:     {rms_imu/rms_kf:.2f}x")
    print(f"\nBias Estimation:")
    print(f"  Final true bias:        {results['bias_true'][-1]:.5f} m/s²")
    print(f"  Final estimated bias:   {results['bias_kf'][-1]:.5f} m/s²")
    print(f"  Final bias error:       {bias_error:.5f} m/s²")
    print(f"\nFilter Health (Innovation Statistics):")
    print(f"  Mean:                   {innovation_mean:.3f} m (should be ~0)")
    print(f"  Std dev:                {innovation_std:.3f} m")
    print("="*70 + "\n")


def plot_results(results: dict, config: SimulationConfig):
    """
    Generate comprehensive visualization plots.
    
    Args:
        results: Simulation results dictionary
        config: Simulation configuration
    """
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Main figure: 5 subplots
    fig, axes = plt.subplots(5, 1, figsize=(14, 16))
    
    # 1. Position comparison
    ax = axes[0]
    ax.plot(results['t'], results['pos_true'], 'k-', linewidth=2, label='True Position')
    ax.plot(results['t_gps'], results['pos_gps'], 'b.', markersize=5, alpha=0.6, 
            label='GPS Measurements')
    ax.plot(results['t'], results['pos_imu_only'], 'r--', linewidth=1.5, alpha=0.7, 
            label='IMU Only (Drift)')
    ax.plot(results['t'], results['pos_kf'], 'g-', linewidth=2, label='Kalman Filter')
    ax.set_ylabel('Position [m]', fontsize=11)
    ax.set_title('Position Estimation: Sensor Fusion Performance', fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 2. Position error with uncertainty bounds
    ax = axes[1]
    error_kf = results['pos_kf'] - results['pos_true']
    error_imu = results['pos_imu_only'] - results['pos_true']
    
    ax.fill_between(results['t'], -3*results['pos_std'], 3*results['pos_std'], 
                    color='g', alpha=0.2, label='3σ Uncertainty')
    ax.plot(results['t'], error_imu, 'r--', linewidth=1.5, alpha=0.7, label='IMU Only Error')
    ax.plot(results['t'], error_kf, 'g-', linewidth=1.5, label='Kalman Filter Error')
    ax.axhline(0, color='k', linestyle='-', linewidth=0.5)
    ax.set_ylabel('Position Error [m]', fontsize=11)
    ax.set_title('Position Error with Uncertainty Bounds (3σ)', fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 3. Velocity estimation
    ax = axes[2]
    ax.plot(results['t'], results['vel_true'], 'k-', linewidth=2, label='True Velocity')
    ax.plot(results['t'], results['vel_imu_only'], 'r--', linewidth=1.5, alpha=0.7, 
            label='IMU Only')
    ax.plot(results['t'], results['vel_kf'], 'g-', linewidth=1.5, label='Kalman Filter')
    ax.fill_between(results['t'], 
                    results['vel_kf'] - 2*results['vel_std'],
                    results['vel_kf'] + 2*results['vel_std'],
                    color='g', alpha=0.2, label='2σ Uncertainty')
    ax.set_ylabel('Velocity [m/s]', fontsize=11)
    ax.set_title('Velocity Estimation', fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 4. Bias estimation
    ax = axes[3]
    bias_true_interp = np.interp(results['t'], 
                                  np.linspace(0, results['t'][-1], len(results['bias_true'])),
                                  results['bias_true'])
    ax.plot(results['t'], bias_true_interp, 'k-', linewidth=2, label='True Bias')
    ax.plot(results['t'], results['bias_kf'], 'g-', linewidth=1.5, label='Estimated Bias')
    ax.fill_between(results['t'],
                    results['bias_kf'] - 2*results['bias_std'],
                    results['bias_kf'] + 2*results['bias_std'],
                    color='g', alpha=0.2, label='2σ Uncertainty')
    ax.axhline(config.initial_bias, color='b', linestyle='--', linewidth=1, 
               label='Initial Bias')
    ax.set_ylabel('Bias [m/s²]', fontsize=11)
    ax.set_title('IMU Bias Estimation (Random Walk)', fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 5. Innovation sequence (filter validation)
    ax = axes[4]
    innovations = np.array(results['innovations'])
    ax.plot(results['t_gps'], innovations, 'b-', linewidth=1.5, alpha=0.7)
    ax.axhline(0, color='k', linestyle='-', linewidth=0.5)
    ax.axhline(np.mean(innovations), color='r', linestyle='--', linewidth=1, 
               label=f'Mean = {np.mean(innovations):.3f} m')
    ax.fill_between(results['t_gps'], -3*np.std(innovations), 3*np.std(innovations),
                    color='gray', alpha=0.2, label='3σ Bounds')
    ax.set_ylabel('Innovation [m]', fontsize=11)
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_title('Innovation Sequence (Filter Consistency Check)', fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(config.output_dir, 'sensor_fusion_results.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to: {output_path}")
    
    return fig


def main():
    """Main execution function."""
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create configuration
    config = SimulationConfig()
    
    # Run simulation
    results = run_simulation(config)
    
    # Compute metrics
    compute_metrics(results)
    
    # Generate plots
    fig = plot_results(results, config)
    
    plt.show()
    
    print("\nSimulation complete!")


if __name__ == "__main__":
    main()
