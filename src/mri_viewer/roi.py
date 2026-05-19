from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from mri_viewer.dicom_loader import DicomVolume

class RoiAnalyzer:
    def __init__(self, volume: DicomVolume):
        self.volume = volume
        self.valid = False

        if volume is None or volume.image_data is None:
            self.data = np.zeros((1, 1, 1), dtype=np.float32)
            self.valid = False
            return

        dims = volume.dimensions

        scalars = volume.image_data.GetPointData().GetScalars()
        if scalars is None:
            self.data = np.zeros((dims[2], dims[1], dims[0]), dtype=np.float32)
            self.valid = False
            return

        scalar_array = vtk_to_numpy(scalars)
        if scalar_array is None:
            self.data = np.zeros((dims[2], dims[1], dims[0]), dtype=np.float32)
            self.valid = False
            return

        expected_size = dims[0] * dims[1] * dims[2]
        if scalar_array.size != expected_size:
            self.data = np.zeros((dims[2], dims[1], dims[0]), dtype=np.float32)
            self.valid = False
            return

        # VTK scalar memory maps to NumPy as depth, height, width.
        self.data = np.ascontiguousarray(scalar_array).reshape((dims[2], dims[1], dims[0]))
        self.valid = True

    def _safe_multiply_point(self, matrix: vtk.vtkMatrix4x4, point: Tuple[float, ...]) -> Tuple[float, float, float]:
        """Local decoupled coordinate transform helper."""
        try:
            res = matrix.MultiplyPoint((*point, 1.0))
            return (res[0], res[1], res[2])
        except Exception:
            return (0.0, 0.0, 0.0)

    def world_to_ijk_float(self, world):
        if self.volume.affine_matrix is None:
            return (0.0, 0.0, 0.0)

        inv = vtk.vtkMatrix4x4()
        inv.DeepCopy(self.volume.affine_matrix)

        # Do not attempt coordinate conversion through a singular affine.
        if abs(inv.Determinant()) < 1e-8:
            return (0.0, 0.0, 0.0)
        try:
            inv.Invert()
        except Exception:
            return (0.0, 0.0, 0.0)

        out = self._safe_multiply_point(inv, world)
        return (float(out[0]), float(out[1]), float(out[2]))

    def world_to_ijk(self, world):
        out = self.world_to_ijk_float(world)

        i, j, k = [int(round(x)) for x in out]

        dims = self.volume.dimensions
        i = max(0, min(i, dims[0] - 1))
        j = max(0, min(j, dims[1] - 1))
        k = max(0, min(k, dims[2] - 1))

        return i, j, k

    def ijk_to_world(self, ijk: Tuple[float, float, float]) -> Tuple[float, float, float]:
        if self.volume.affine_matrix is None:
            return (float(ijk[0]), float(ijk[1]), float(ijk[2]))
        return self._safe_multiply_point(self.volume.affine_matrix, ijk)

    def analyze_ijk(self, ijk_a: Tuple[int, int, int], ijk_b: Tuple[int, int, int]) -> Dict[str, float]:
        if not getattr(self, "valid", False):
            return {"count": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
        imin, imax = sorted((ijk_a[0], ijk_b[0]))
        jmin, jmax = sorted((ijk_a[1], ijk_b[1]))
        kmin, kmax = sorted((ijk_a[2], ijk_b[2]))
        dims = self.volume.dimensions
        imin = max(0, min(dims[0]-1, imin))
        imax = max(0, min(dims[0]-1, imax))
        jmin = max(0, min(dims[1]-1, jmin))
        jmax = max(0, min(dims[1]-1, jmax))
        kmin = max(0, min(dims[2]-1, kmin))
        kmax = max(0, min(dims[2]-1, kmax))
        if kmax < kmin or jmax < jmin or imax < imin:
            return {"count": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}

        roi = self.data[kmin : kmax + 1, jmin : jmax + 1, imin : imax + 1]
        flat = roi.ravel()
        if flat.size == 0:
            return {"count": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
        return {
            "count": float(flat.size),
            "min": float(np.min(flat)),
            "max": float(np.max(flat)),
            "mean": float(np.mean(flat)),
            "std": float(np.std(flat)),
        }

    def _display_to_world(self, renderer: vtk.vtkRenderer, x: float, y: float, z: float) -> Tuple[float, float, float]:
        renderer.SetDisplayPoint(float(x), float(y), float(z))
        renderer.DisplayToWorld()
        world = renderer.GetWorldPoint()
        w = world[3] if len(world) > 3 else 1.0
        if abs(w) > 1e-8:
            return (world[0] / w, world[1] / w, world[2] / w)
        return (world[0], world[1], world[2])

    def display_to_ijk_on_slice(
        self,
        renderer: vtk.vtkRenderer,
        x: float,
        y: float,
        slice_axis: int,
        slice_index: float,
    ) -> Tuple[float, float, float]:
        world_near = self._display_to_world(renderer, x, y, 0.0)
        world_far = self._display_to_world(renderer, x, y, 1.0)
        ijk_near = np.array(self.world_to_ijk_float(world_near), dtype=np.float64)
        ijk_far = np.array(self.world_to_ijk_float(world_far), dtype=np.float64)
        ray = ijk_far - ijk_near
        denom = float(ray[slice_axis])
        if abs(denom) <= 1e-8:
            ijk = ijk_near
        else:
            t = (float(slice_index) - float(ijk_near[slice_axis])) / denom
            ijk = ijk_near + t * ray
        ijk[slice_axis] = float(slice_index)
        return (float(ijk[0]), float(ijk[1]), float(ijk[2]))

    def analyze_viewport_roi(
        self,
        renderer: vtk.vtkRenderer,
        rect: Tuple[int, int, int, int],
        slice_axis: int,
        slice_index: int,
    ) -> Dict[str, float]:
        x_min, y_min, x_max, y_max = rect
        corners = [
            self.display_to_ijk_on_slice(renderer, x_min, y_min, slice_axis, slice_index),
            self.display_to_ijk_on_slice(renderer, x_max, y_min, slice_axis, slice_index),
            self.display_to_ijk_on_slice(renderer, x_min, y_max, slice_axis, slice_index),
            self.display_to_ijk_on_slice(renderer, x_max, y_max, slice_axis, slice_index),
        ]

        dims = self.volume.dimensions
        in_plane_axes = [axis for axis in (0, 1, 2) if axis != slice_axis]
        lower = [int(round(slice_index)), int(round(slice_index)), int(round(slice_index))]
        upper = [int(round(slice_index)), int(round(slice_index)), int(round(slice_index))]
        for axis in in_plane_axes:
            values = [pt[axis] for pt in corners]
            lower[axis] = int(np.floor(min(values)))
            upper[axis] = int(np.ceil(max(values)))

        lower[slice_axis] = int(round(slice_index))
        upper[slice_axis] = int(round(slice_index))
        for axis in (0, 1, 2):
            lower[axis] = max(0, min(dims[axis] - 1, lower[axis]))
            upper[axis] = max(0, min(dims[axis] - 1, upper[axis]))
        return self.analyze_ijk(tuple(lower), tuple(upper))


