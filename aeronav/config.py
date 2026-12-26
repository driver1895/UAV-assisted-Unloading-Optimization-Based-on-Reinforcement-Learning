"""SI units except explicitly named degrees and milliseconds."""

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Config:
    physics_hz: int = 200
    control_hz: int = 100
    policy_hz: int = 20
    width: int = 80
    height: int = 60
    fov_deg: float = 90.0
    near: float = 0.2
    far: float = 10.0
    radius: float = 0.23
    max_speed: float = 2.0
    max_accel: float = 3.0
    max_yaw_rate: float = 1.5
    tau: float = 0.18
    delay_ms: int = 50
    jitter_ms: int = 0
    odom_noise: float = 0.0
    goal_radius: float = 0.5
    dwell_s: float = 0.5
    timeout_scale: float = 1.5
    reference_speed: float = 2.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(name)
            if value < 0 or (
                value == 0 and name not in ("delay_ms", "jitter_ms", "odom_noise")
            ):
                raise ValueError(name)
        for key in (
            "width",
            "height",
            "physics_hz",
            "control_hz",
            "policy_hz",
            "delay_ms",
            "jitter_ms",
        ):
            if not isinstance(getattr(self, key), int):
                raise ValueError(key)
        if self.physics_hz % self.control_hz or self.control_hz % self.policy_hz:
            raise ValueError(
                "Rates must be integer multiples: physics / control / policy"
            )
        if (
            self.near >= self.far
            or self.fov_deg >= 175
            or min(self.width, self.height) < 8
        ):
            raise ValueError("Invalid camera geometry")
        if self.radius >= 0.75 or self.tau < 1 / self.control_hz:
            raise ValueError("Invalid radius or tracking time constant")

    @classmethod
    def load(cls, path):
        return (
            cls(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else cls()
        )
