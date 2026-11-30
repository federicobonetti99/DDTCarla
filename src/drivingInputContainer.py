import carla
import numpy as np
from config import CONFIG
from vehicle.ego_context import EgoContext
from vehicle.vehicle_reward import VehicleReward
from vehicle.vehicle_sensors import VehicleSensors
from vehicle.vehicle_telemetry import VehicleTelemetry
from vehicle.vehicle_waypoints import Waypoints


class DrivingInputContainer(EgoContext, VehicleSensors, VehicleTelemetry, Waypoints, VehicleReward):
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
        self._reward_telemetry_spec = {
            "speed_mps": True,
            "speed_kph": True,
            "accel_mps2": True,
            "v_forward": True,
            "v_lateral": True,
            "steering_angle": True,
            "throttle_input": True,
            "brake_input": True,
        }
        self._reward_telemetry_layout = [
            "speed_mps",
            "speed_kph",
            "accel_mps2",
            "v_forward",
            "v_lateral",
            "steering_angle",
            "throttle_input",
            "brake_input",
        ]
        self._brake_index = None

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
        if prev is None:
            return raw
        if tau <= 0.0:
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

        self._throttle_lp = self._ema_step(
            raw, self._throttle_lp, float(cfg["throttle_tau"]), dt
        )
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

        self._steer_lp = self._ema_step(
            raw, self._steer_lp, float(cfg["steer_tau"]), dt
        )
        smoothed = self._rate_limit_step(
            self._steer_lp,
            self._steer_prev,
            float(cfg["steer_rate"]),
            float(cfg["steer_rate"]),
            dt,
        )
        self._steer_prev = smoothed
        return smoothed

    def collect_step(self, include_reward=False):
        snap = self.snapshot()
        if snap is None:
            return None
        rgb_u8, _, lidar_f32, collision, _, _ = snap
        telem_vec = self._compute_telemetry(self._telemetry_spec, self._telemetry_layout)
        wp_norm, wp_raw = self._future_waypoint_path()
        ctrl = self.vehicle.get_control()
        dt = self._resolve_dt(snap)
        throttle = float(self._smooth_throttle(float(ctrl.throttle), dt))
        steer = float(self._smooth_steer(float(ctrl.steer), dt))
        brake = float(ctrl.brake)
        controls = np.array([throttle, brake, steer], dtype=np.float32)
        if not include_reward:
            return rgb_u8, lidar_f32[..., None], telem_vec, wp_norm, controls

        reward_telem = self._compute_telemetry(
            self._reward_telemetry_spec, self._reward_telemetry_layout
        )
        reward = float(self.compute_reward(float(collision), reward_telem, wp_raw))
        return rgb_u8, lidar_f32[..., None], telem_vec, wp_norm, controls, reward, float(collision)

    def pop_collision(self):
        collision = float(self.get_collision())
        if collision > 0.0:
            self.clear_collision()
        return collision

def main():
    client = carla.Client(CONFIG["host"], CONFIG["port"])
    client.set_timeout(10.0)
    world = client.get_world()

    # Carica la mappa indicata in config.py se non è già quella attiva
    if CONFIG.get("map") and not world.get_map().name.endswith(CONFIG["map"]):
        print(f"Caricamento mappa {CONFIG['map']}...")
        world = client.load_world(CONFIG["map"])

    # Imposta la simulazione in modalità sincrona
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = CONFIG["fixed_delta_seconds"]
    world.apply_settings(settings)

    vehicle = None
    container = None

    try:
        # Crea l'auto e attiva l'autopilot di CARLA per raccogliere dati in movimento
        bp_lib = world.get_blueprint_library()
        vehicle_bp = bp_lib.filter(CONFIG["vehicle_filter"])[0]
        spawn_point = world.get_map().get_spawn_points()[0]
        vehicle = world.spawn_actor(vehicle_bp, spawn_point)
        vehicle.set_autopilot(True)

        # Avvia l'estrattore di feature passando i parametri da config.py
        container = DrivingInputContainer(
            world,
            vehicle,
            control_smoothing=CONFIG["control_smoothing"],
        )

        print(f"Connesso a CARLA. Estraggo {CONFIG['num_steps']} step...")
        rgb_list, lidar_list, telem_list, wp_list, ctrl_list = [], [], [], [], []

        for step in range(CONFIG["num_steps"]):
            world.tick()
            step_data = container.collect_step(include_reward=False)

            if step_data is None:
                continue  # I sensori stanno ancora caricando i primi frame

            rgb, lidar, telemetry, waypoints, controls = step_data

            if step % 20 == 0:
                print(
                    f"Step {step:03d} | "
                    f"RGB: {rgb.shape} | "
                    f"LiDAR: {lidar.shape} | "
                    f"Telem: {np.round(telemetry, 2)} | "
                    f"Controls: {np.round(controls, 2)}"
                )

            rgb_list.append(rgb)
            lidar_list.append(lidar)
            telem_list.append(telemetry)
            wp_list.append(waypoints)
            ctrl_list.append(controls)

        if not ctrl_list:
            print("Nessun frame raccolto: i sensori non hanno restituito dati.")
            return

        np.savez_compressed(
            CONFIG["output_file"],
            rgb=np.array(rgb_list, dtype=np.uint8),
            lidar=np.array(lidar_list, dtype=np.float32),
            telemetry=np.array(telem_list, dtype=np.float32),
            waypoints=np.array(wp_list, dtype=np.float32),
            controls=np.array(ctrl_list, dtype=np.float32),
        )
        print(f"Fatto! Salvati {len(ctrl_list)} frame validi in {CONFIG['output_file']}")

    finally:
        # Pulizia obbligatoria alla chiusura
        world.apply_settings(original_settings)
        if container is not None and hasattr(container, "destroy"):
            container.destroy()
        if vehicle is not None and vehicle.is_alive:
            vehicle.destroy()
        print("Simulatore ripulito.")


if __name__ == "__main__":
    main()