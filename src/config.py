CONFIG = {
    # --- Chiavi usate dal tuo drivingInputContainer.py ---
    "host": "localhost",
    "port": 2000,
    "map": "Town01",
    "width": 800,
    "height": 600,
    "fixed_delta_seconds": 0.05,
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

    # --- Chiavi richieste da vehicle_sensors.py ---
    "carla": {
        "fixed_delta_seconds": 0.05,
    },
    "sensors": {
        "camera": {
            "width": 224,
            "height": 224,
            "fov": 90,
            "mount": {"x": 1.6, "y": 0.0, "z": 1.7},
        },
        "lidar": {
            "height": 64,
            "width": 64,
            "points_per_second": 56000,
            "range_m": 50.0,
            "rotation_frequency_hz": 20.0,
            "channels": 32,
            "upper_fov_deg": 10.0,
            "lower_fov_deg": -30.0,
            "horizontal_fov_deg": 360.0,
            "hist": {
                "x_min": 0.0,
                "x_max": 50.0,
                "y_min": -25.0,
            },
        },
    },
}