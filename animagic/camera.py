"""Pinhole camera reproducing a Blender camera (sensor_fit AUTO, lens shift) in numpy. Validated by
blender/project_vertices.py against bpy_extras.object_utils.world_to_camera_view."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PinholeCamera:
    R_wc: np.ndarray   # (3,3) world -> camera rotation (camera looks down its -Z, +Y up)
    t_wc: np.ndarray   # (3,)
    f_px: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_blender(cls, params: dict) -> "PinholeCamera":
        M = np.array(params["matrix_world"], dtype=np.float64)  # camera -> world
        R_cw, t_cw = M[:3, :3], M[:3, 3]
        R_wc = R_cw.T
        t_wc = -R_wc @ t_cw
        W, H = params["resolution"]
        pa_x, pa_y = params.get("pixel_aspect", [1.0, 1.0])
        aspect = (W * pa_x) / (H * pa_y)
        fit = params["sensor_fit"]
        if fit == "AUTO":
            # Blender AUTO: sensor_width spans the LONGER image side, whichever it is (sensor_height is unused)
            long_px = W if aspect >= 1.0 else H
            f_px = params["lens_mm"] / params["sensor_width_mm"] * long_px
        elif fit == "HORIZONTAL":
            f_px = params["lens_mm"] / params["sensor_width_mm"] * W
            long_px = W
        else:
            f_px = params["lens_mm"] / params["sensor_height_mm"] * H
            long_px = H
        # Blender shift is a fraction of the longer image side. Validated against world_to_camera_view:
        # positive shift_x moves the principal point left (-x pixels), positive shift_y moves it down (+y pixels).
        cx = W / 2.0 - params["shift_x"] * long_px
        cy = H / 2.0 + params["shift_y"] * long_px
        return cls(R_wc=R_wc, t_wc=t_wc, f_px=f_px, cx=cx, cy=cy, width=W, height=H)

    def cropped(self, scale: float, offset_x: float, offset_y: float, width: int, height: int) -> "PinholeCamera":
        """Camera of an image that was resized by `scale` then cropped with the given top-left offset."""
        return PinholeCamera(R_wc=self.R_wc.copy(), t_wc=self.t_wc.copy(), f_px=self.f_px * scale,
                             cx=self.cx * scale - offset_x, cy=self.cy * scale - offset_y, width=width, height=height)

    def orbited(self, center: np.ndarray, axis: np.ndarray, angle_rad: float) -> "PinholeCamera":
        """This camera rotated about `axis` through `center` by `angle_rad` (world frame), still looking at the subject."""
        from scipy.spatial.transform import Rotation
        Rw = Rotation.from_rotvec(np.asarray(axis, float) / np.linalg.norm(axis) * angle_rad).as_matrix()
        R_cw = self.R_wc.T
        pos = -R_cw @ self.t_wc
        pos2 = center + Rw @ (pos - center)
        R_cw2 = Rw @ R_cw
        R_wc2 = R_cw2.T
        return PinholeCamera(R_wc=R_wc2, t_wc=-R_wc2 @ pos2, f_px=self.f_px, cx=self.cx, cy=self.cy,
                             width=self.width, height=self.height)

    def to_camera(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self.R_wc.T + self.t_wc

    def project(self, pts: np.ndarray) -> np.ndarray:
        c = self.to_camera(np.asarray(pts, dtype=np.float64))
        z = -c[:, 2]
        z = np.where(np.abs(z) < 1e-9, 1e-9, z)
        u = self.cx + self.f_px * c[:, 0] / z
        v = self.cy - self.f_px * c[:, 1] / z
        return np.stack([u, v], axis=1)

    def as_dict(self) -> dict:
        return {"R_wc": self.R_wc.tolist(), "t_wc": self.t_wc.tolist(), "f_px": self.f_px, "cx": self.cx, "cy": self.cy,
                "width": self.width, "height": self.height}
