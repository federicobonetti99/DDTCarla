import numpy as np

from vehicle.ego_context import EgoContext
from vehicle.vehicle_sensors import VehicleSensors
from vehicle.vehicle_telemetry import VehicleTelemetry


class DrivingInputContainer(EgoContext, VehicleSensors, VehicleTelemetry):
    def __init__(self, world, vehicle, control_smoothing=None):
        super().__init__(
            world=world,
            vehicle=vehicle,
            enable_camera=True,
            enable_semantic=False,
            enable_lidar=True,
            enable_collision=True,
        )
        self._telemetry_spec = {
            "speed_mps": True,
            "speed_kph": True,
            "accel_mps2": True,
            "v_forward": True,
            "v_lateral": True,
        }
        self._telemetry_layout = [
            "speed_mps",
            "speed_kph",
            "accel_mps2",
            "v_forward",
            "v_lateral",
        ]

        self._control_smoothing = {
            "enabled": True,
            "dt": None,
            "throttle_tau": 0.5,
            "throttle_rate_up": 1.0,
            "throttle_rate_down": 1.5,
            "throttle_deadband": 0.03,
            "steer_tau": 0.2,
            "steer_rate": 2.5,
        }
        if control_smoothing:
            self._control_smoothing.update(control_smoothing)

        self._throttle_lp = None
        self._throttle_prev = None
        self._steer_lp = None
        self._steer_prev = None

    def _resolve_dt(self, snap):
        cfg_dt = self._control_smoothing.get("dt")
        if cfg_dt is not None:
            return float(cfg_dt)
        try:
            ts = getattr(snap, "timestamp", None)
            if ts is not None and hasattr(ts, "delta_seconds"):
                dt = float(ts.delta_seconds)
                if dt > 0.0:
                    return dt
        except Exception:
            pass
        try:
            settings = self.world.get_settings()
            dt = float(getattr(settings, "fixed_delta_seconds", 0.0))
            if dt > 0.0:
                return dt
        except Exception:
            pass
        return 0.05

    @staticmethod
    def _ema_step(raw, prev, tau, dt):
        if prev is None or tau <= 0.0:
            return raw
        alpha = dt / (tau + dt)
        return (alpha * raw) + ((1.0 - alpha) * prev)

    @staticmethod
    def _rate_limit_step(target, prev, rate_up, rate_down, dt):
        if prev is None:
            return target
        delta = target - prev
        max_up = rate_up * dt
        max_down = rate_down * dt
        if delta > max_up:
            delta = max_up
        elif delta < -max_down:
            delta = -max_down
        return prev + delta

    @staticmethod
    def _deadband(value, eps):
        return 0.0 if abs(value) < eps else value

    def _smooth_throttle(self, raw, dt):
        cfg = self._control_smoothing
        if not cfg.get("enabled", True):
            self._throttle_lp = raw
            self._throttle_prev = raw
            return raw

        self._throttle_lp = self._ema_step(raw, self._throttle_lp, float(cfg["throttle_tau"]), dt)
        smoothed = self._rate_limit_step(
            self._throttle_lp,
            self._throttle_prev,
            float(cfg["throttle_rate_up"]),
            float(cfg["throttle_rate_down"]),
            dt,
        )
        smoothed = self._deadband(smoothed, float(cfg["throttle_deadband"]))
        self._throttle_prev = smoothed
        return smoothed

    def _smooth_steer(self, raw, dt):
        cfg = self._control_smoothing
        if not cfg.get("enabled", True):
            self._steer_lp = raw
            self._steer_prev = raw
            return raw

        self._steer_lp = self._ema_step(raw, self._steer_lp, float(cfg["steer_tau"]), dt)
        smoothed = self._rate_limit_step(
            self._steer_lp,
            self._steer_prev,
            float(cfg["steer_rate"]),
            float(cfg["steer_rate"]),
            dt,
        )
        self._steer_prev = smoothed
        return smoothed

    def collect_step(self):
        snap = self.snapshot()
        if snap is None:
            return None
        rgb_u8, _, lidar_f32, _, _, _ = snap
        telem_vec = self._compute_telemetry(self._telemetry_spec, self._telemetry_layout)
        ctrl = self.vehicle.get_control()
        dt = self._resolve_dt(snap)
        throttle = float(self._smooth_throttle(float(ctrl.throttle), dt))
        steer = float(self._smooth_steer(float(ctrl.steer), dt))
        brake = float(ctrl.brake)
        controls = np.array([throttle, brake, steer], dtype=np.float32)
        return rgb_u8, lidar_f32[..., None], telem_vec, controls