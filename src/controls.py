import math
import os
from configparser import ConfigParser

import carla
import pygame


class WheelAndKeyboardControl:
    """Legge il Logitech G29 (da wheel_config.ini) se collegato, altrimenti usa la tastiera."""
    def __init__(self, ini_path):
        self.reverse = False
        self.joystick = None

        pygame.joystick.init()
        if pygame.joystick.get_count() > 0:
            if not os.path.exists(ini_path):
                raise FileNotFoundError(
                    f"Volante rilevato ma file '{ini_path}' mancante nella cartella del progetto!"
                )
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()

            parser = ConfigParser()
            parser.read(ini_path)
            section = "G29 Racing Wheel"
            self.steer_idx = int(parser.get(section, "steering_wheel"))
            self.throttle_idx = int(parser.get(section, "throttle"))
            self.brake_idx = int(parser.get(section, "brake"))
            self.reverse_idx = int(parser.get(section, "reverse"))
            self.handbrake_idx = int(parser.get(section, "handbrake"))
            print(f"[INPUT] Volante collegato: {self.joystick.get_name()}")
            print("[INPUT] Premi un colpetto freno e acceleratore prima di partire.")
        else:
            print("[INPUT] Nessun volante trovato: guida attiva da tastiera (WASD / Frecce).")

    def handle_event(self, event):
        if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
            self.reverse = not self.reverse
            print(f"Retromarcia: {'ATTIVA' if self.reverse else 'DISATTIVA'}")
        elif self.joystick is not None and event.type == pygame.JOYBUTTONDOWN:
            if event.button == self.reverse_idx:
                self.reverse = not self.reverse
                print(f"Retromarcia: {'ATTIVA' if self.reverse else 'DISATTIVA'}")

    def get_control(self):
        control = carla.VehicleControl()
        control.reverse = self.reverse

        if self.joystick is not None:
            steer_raw = float(self.joystick.get_axis(self.steer_idx))
            throttle_raw = float(self.joystick.get_axis(self.throttle_idx))
            brake_raw = float(self.joystick.get_axis(self.brake_idx))

            steer_cmd = math.tan(1.1 * steer_raw)
            throttle_cmd = 1.6 + (2.05 * math.log10(max(1e-4, 0.7 * throttle_raw + 1.4)) - 1.2) / 0.92
            brake_cmd = 1.6 + (2.05 * math.log10(max(1e-4, 0.7 * brake_raw + 1.4)) - 1.2) / 0.92

            control.steer = max(-1.0, min(1.0, steer_cmd))
            control.throttle = max(0.0, min(1.0, throttle_cmd))
            control.brake = max(0.0, min(1.0, brake_cmd))
            control.hand_brake = bool(self.joystick.get_button(self.handbrake_idx))
        else:
            keys = pygame.key.get_pressed()
            control.throttle = 0.7 if (keys[pygame.K_UP] or keys[pygame.K_w]) else 0.0
            control.brake = 1.0 if (keys[pygame.K_DOWN] or keys[pygame.K_s]) else 0.0
            control.hand_brake = bool(keys[pygame.K_SPACE])
            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                control.steer = -0.5
            elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                control.steer = 0.5
            else:
                control.steer = 0.0

        return control