"""Walking deployment settings; joint parameters come from ONNX metadata.

Matches deploy_robot df89fe0464f470b27b3bda853ab3ecfec44b9727,
deploy/configs/g1/g1_29dof_vel.yaml. Commands here are effective policy twists:
the deployment joystick command has already been multiplied by cmd_scale.
"""

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT/'policy/g1_29dof_vel.onnx'
XML_PATH = ROOT/'models/g1_29dof/g1_29dof_mode11_scene.xml'


@dataclass
class G1Config:
    control_dt: float = .02
    gait_period: float = .6
    stand_cmd_threshold: float = .1
    cmd_scale: np.ndarray = field(default_factory=lambda: np.array([.5, .5, 1.], np.float32))
    default_base_pos: np.ndarray = field(default_factory=lambda: np.array([0, 0, .78, 1, 0, 0, 0.]))
    home_joint_pos: np.ndarray = field(default_factory=lambda: np.array([
        -.1, 0, 0, .3, -.2, 0, -.1, 0, 0, .3, -.2, 0, 0, 0, 0,
        .35, .18, 0, .87, 0, 0, 0, .35, -.18, 0, .87, 0, 0, 0], np.float32))
    Kp: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    Kd: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    action_scale: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))
    default_joint_pos: np.ndarray = field(default_factory=lambda: np.empty(0, np.float32))

    def __post_init__(self):
        import onnx
        from policy.actor import parse_metadata
        metadata = {entry.key: parse_metadata(entry.value) for entry in onnx.load(str(POLICY_PATH)).metadata_props}
        self.configure(metadata)

    def configure(self, metadata):
        for attribute, key in [('Kp', 'joint_stiffness'), ('Kd', 'joint_damping'),
                               ('action_scale', 'action_scale'), ('default_joint_pos', 'default_joint_pos')]:
            value = np.asarray(metadata[key], np.float32)
            if value.shape != self.home_joint_pos.shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid ONNX joint parameter: {key}')
            setattr(self, attribute, value)
        return self
