CONFIG = {
    "host": "localhost",
    "port": 2000,
    "map": "Town01",
    "width": 800,
    "height": 600,
    "fixed_delta_seconds": 0.05,  # 20 FPS
    "vehicle_filter": "vehicle.tesla.model3",
    "wheel_config_file": "wheel_config.ini",
    "output_file": "extracted_features.npz",
    "control_smoothing": {
        "enabled": True,
        "throttle_tau": 0.5,
        "throttle_rate_up": 1.0,
        "throttle_rate_down": 1.5,
        "throttle_deadband": 0.03,
        "steer_tau": 0.2,
        "steer_rate": 2.5,
    },
}