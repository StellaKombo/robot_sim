"""Fixed ground/yaw frame for the native 103-state G1 schema."""

from dataclasses import dataclass, field
import numpy as np
from utils.relative_frame import RelativeFrame

G1_SINCOS_STATE_DIM = 103
G1_RELATIVE_SINCOS_SCHEMA = "g1_kcf_policy_sincos_window_v2"


def _values(values, name, width):
    array = np.asarray(values)
    if array.ndim == 0 or array.shape[-1] != width:
        raise ValueError(f"{name} must have shape (..., {width})")
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise TypeError(f"{name} must contain real numeric values")
    if not np.issubdtype(array.dtype, np.floating):
        array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array


@dataclass(frozen=True)
class G1KCFSinCosFrame:
    """Transform native states; retain continuous heading for diagnostics."""

    frame: RelativeFrame
    yaw_origin_world: float | None = None
    _rotation: np.ndarray = field(init=False, repr=False, compare=False)
    _heading_world: float = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if (
            abs(float(self.frame.origin_world[2])) > 1e-5
            or np.max(np.abs(self.frame.orientation_world[1:3])) > 1e-5
        ):
            raise ValueError(
                "the G1 frame must be ground-anchored and contain yaw only"
            )
        frame_heading = self.frame.heading_world
        yaw = (
            frame_heading
            if self.yaw_origin_world is None
            else float(self.yaw_origin_world)
        )
        difference = yaw - frame_heading
        if (
            not np.isfinite(yaw)
            or abs(np.arctan2(np.sin(difference), np.cos(difference))) > 1e-5
        ):
            raise ValueError(
                "continuous heading must match the frame orientation modulo 2*pi"
            )
        object.__setattr__(self, "yaw_origin_world", float(yaw))
        # Cache the immutable frame's rotation once. Pose conversion needs only
        # its XY block; avoid temporary 3D points and repeated quaternion crosses.
        w, x, y, z = self.frame.orientation_world
        rotation = np.array((
            (1.-2.*(y*y+z*z), 2.*(x*y-w*z), 2.*(x*z+w*y)),
            (2.*(x*y+w*z), 1.-2.*(x*x+z*z), 2.*(y*z-w*x)),
            (2.*(x*z-w*y), 2.*(y*z+w*x), 1.-2.*(x*x+y*y))))
        rotation.setflags(write=False)
        object.__setattr__(self, "_rotation", rotation)
        object.__setattr__(self, "_heading_world", frame_heading)

    @classmethod
    def from_state(cls, anchor_state_world, *, heading_world=None):
        anchor = _values(anchor_state_world, "anchor_state_world", G1_SINCOS_STATE_DIM)
        if anchor.shape != (G1_SINCOS_STATE_DIM,):
            raise ValueError("anchor_state_world must have shape (103,)")
        if not np.isclose(np.linalg.norm(anchor[2:4]), 1.0, atol=1e-5):
            raise ValueError("heading sine/cosine must have unit norm")
        half_yaw = 0.5 * np.arctan2(anchor[2], anchor[3])
        frame = RelativeFrame(
            [anchor[0], anchor[1], 0.0],
            [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)],
        )
        return cls(frame, heading_world)

    def _pose(self, pose, *, inverse=False):
        pose = _values(pose, "pose", 4)
        if np.any(np.linalg.norm(pose[..., 2:4], axis=-1) < 1e-12):
            raise ValueError("heading sine/cosine must have nonzero magnitude")
        precise = pose.astype(np.float64, copy=False)
        origin = self.frame.origin_world
        angle = np.arctan2(precise[..., 2], precise[..., 3])
        if inverse:
            position = precise[..., :2] @ self._rotation[:2, :2].T + origin[:2]
            angle = angle + self._heading_world
        else:
            position = ((precise[..., :2] - origin[:2]) @ self._rotation[:2, :2]
                        - origin[2] * self._rotation[2, :2])
            angle = angle - self._heading_world
        heading = np.stack((np.sin(angle), np.cos(angle)), axis=-1)
        return np.concatenate((position, heading), axis=-1).astype(pose.dtype)

    def pose_to_local(self, pose_world):
        return self._pose(pose_world)

    def state_to_local(self, state_world):
        result = _values(state_world, "state_world", G1_SINCOS_STATE_DIM).copy()
        result[..., :4] = self.pose_to_local(result[..., :4])
        return result

    def state_to_world(self, state_local):
        result = _values(state_local, "state_local", G1_SINCOS_STATE_DIM).copy()
        result[..., :4] = self._pose(result[..., :4], inverse=True)
        return result
