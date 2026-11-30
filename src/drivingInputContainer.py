import carla
import numpy as np
import pygame

from config import CONFIG
from controls import WheelAndKeyboardControl
from sensors import DrivingInputContainer


def main():
    pygame.init()
    screen = pygame.display.set_mode((CONFIG["width"], CONFIG["height"]))
    pygame.display.set_caption("CARLA - Estrazione Feature (Guida Manuale / Volante)")
    clock = pygame.time.Clock()

    client = carla.Client(CONFIG["host"], CONFIG["port"])
    client.set_timeout(10.0)
    world = client.get_world()

    if CONFIG.get("map") and not world.get_map().name.endswith(CONFIG["map"]):
        print(f"Caricamento mappa {CONFIG['map']}...")
        world = client.load_world(CONFIG["map"])

    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = CONFIG["fixed_delta_seconds"]
    world.apply_settings(settings)

    vehicle = None
    container = None

    try:
        bp_lib = world.get_blueprint_library()
        vehicle_bp = bp_lib.filter(CONFIG["vehicle_filter"])[0]
        spawn_point = world.get_map().get_spawn_points()[0]
        vehicle = world.spawn_actor(vehicle_bp, spawn_point)

        controller = WheelAndKeyboardControl(CONFIG["wheel_config_file"])
        container = DrivingInputContainer(
            world,
            vehicle,
            control_smoothing=CONFIG["control_smoothing"],
        )

        rgb_list, lidar_list, telem_list, wp_list, ctrl_list = [], [], [], [], []
        running = True

        print("Guida attiva! Premi ESC per fermare e salvare tutte le feature estratte.")

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                else:
                    controller.handle_event(event)

            vehicle.apply_control(controller.get_control())
            world.tick()

            step_data = container.collect_step(include_reward=False)
            if step_data is not None:
                rgb, lidar, telemetry, waypoints, controls = step_data

                surface = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
                surface = pygame.transform.scale(surface, (CONFIG["width"], CONFIG["height"]))
                screen.blit(surface, (0, 0))
                pygame.display.flip()

                rgb_list.append(rgb)
                lidar_list.append(lidar)
                telem_list.append(telemetry)
                wp_list.append(waypoints)
                ctrl_list.append(controls)

                if len(ctrl_list) % 100 == 0:
                    print(f"Frame acquisiti: {len(ctrl_list)} | Ultimi comandi [T,B,S]: {np.round(controls, 2)}")

            clock.tick(int(1.0 / CONFIG["fixed_delta_seconds"]))

        if ctrl_list:
            np.savez_compressed(
                CONFIG["output_file"],
                rgb=np.array(rgb_list, dtype=np.uint8),
                lidar=np.array(lidar_list, dtype=np.float32),
                telemetry=np.array(telem_list, dtype=np.float32),
                waypoints=np.array(wp_list, dtype=np.float32),
                controls=np.array(ctrl_list, dtype=np.float32),
            )
            print(f"Fatto! Salvati {len(ctrl_list)} frame in {CONFIG['output_file']}")
        else:
            print("Nessun frame salvato.")

    finally:
        world.apply_settings(original_settings)
        if container is not None and hasattr(container, "destroy"):
            container.destroy()
        if vehicle is not None and vehicle.is_alive:
            vehicle.destroy()
        pygame.quit()
        print("Simulatore ripulito.")


if __name__ == "__main__":
    main()