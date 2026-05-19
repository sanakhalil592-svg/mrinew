import logging
from typing import Any, Dict, List, Tuple

import vtk
import numpy as np
from PySide6 import QtCore

from mri_viewer.dicom_loader import DicomVolume
from mri_viewer.state import AppState
from mri_viewer.utils import camera_view_up_for_slice_axis

# Fallback for older VTK builds that lack vtkSmartVolumeMapper in the module
try:
    _smart_mapper_cls = vtkSmartVolumeMapper
except NameError:
    try:
        _smart_mapper_cls = vtk.vtkSmartVolumeMapper
    except AttributeError:
        _smart_mapper_cls = vtk.vtkFixedPointVolumeRayCastMapper
vtkSmartVolumeMapper = _smart_mapper_cls

class VolumeManager:
    def __init__(self, state: AppState, mw: Any):
        self.state = state
        self.mw = mw

    def set_volume(self, volume: DicomVolume, frame_index: int = 0, reset_view: bool = False):
        if volume is None:
            return

        with QtCore.QMutexLocker(self.mw.vtk_lock):
            self.state.volume = volume
            self.state.frame_index = frame_index

        self.mw.configure_mpr_orientation_from_volume(volume)

        self.mw.update_pipeline(reason="volume_changed" if reset_view else "frame_changed")

    def set_frame(self, index: int):
        with QtCore.QMutexLocker(self.mw.vtk_lock):
            frames = self.state.frames
            if not frames:
                return

            index = max(0, min(index, len(frames) - 1))
            volume = frames[index]

        self.set_volume(volume, index, reset_view=False)

    def advance_frame(self) -> None:
        with QtCore.QMutexLocker(self.mw.vtk_lock):
            if not self.mw.study or not self.state.component:
                return
            frames = self.mw.study.frames_by_component[self.state.component]
        if len(frames) < 2:
            return

        if self.mw.is_flow_mode and self.state.volume:
            v_vol = self.state.volume
            if v_vol is None or not self.mw.ensure_velocity_vectors_for_current_frame():
                return

            dims = v_vol.dimensions
            i, j, k = self.state.ijk
            dt = 1.0 # normalize velocity to physical spacing if needed

            # 4D Flow Vector tracking logic
            try:
                pd = v_vol.image_data.GetPointData()
                vectors = pd.GetArray("VelocityVectors")

                comp = v_vol.component_label
                flow_vx, flow_vy, flow_vz = 0.0, 0.0, 0.0

                if vectors:
                    idx = k * (dims[1] * dims[0]) + j * dims[0] + i
                    num = vectors.GetNumberOfTuples()
                    if 0 <= idx < num:
                        vec = vectors.GetTuple(idx)
                        # Map back to expected components if relying on 'comp'
                        if comp == "Velocity" or comp == "RL": flow_vx = vec[0] * dt
                        if comp == "Velocity" or comp == "AP": flow_vy = vec[1] * dt
                        if comp == "Velocity" or comp == "FH": flow_vz = vec[2] * dt
                    else:
                        # Safety fallback: if out of bounds, stop displacement
                        return
                else:
                    v = v_vol.image_data.GetScalarComponentAsDouble(i, j, k, 0)
                    displacement_mm = v * dt
                    if comp == "RL": flow_vx = displacement_mm
                    elif comp == "AP": flow_vy = displacement_mm
                    elif comp == "FH": flow_vz = displacement_mm

                # Physical to Voxel coordinate transformation
                if abs(flow_vx) > 1e-5 or abs(flow_vy) > 1e-5 or abs(flow_vz) > 1e-5:
                    inv = vtk.vtkMatrix4x4()
                    inv.DeepCopy(v_vol.affine_matrix)
                    if abs(inv.Determinant()) > 1e-8:
                        try:
                            inv.Invert()
                        except Exception:
                            logging.warning("Flow marker failed: affine singular")
                            return

                        # Transform purely as a vector (ignore translation)
                        disp_ijk = [0.0, 0.0, 0.0]
                        for r in range(3):
                            disp_ijk[r] = (inv.GetElement(r, 0) * flow_vx +
                                           inv.GetElement(r, 1) * flow_vy +
                                           inv.GetElement(r, 2) * flow_vz)

                        self.state.ijk_f[0] += disp_ijk[0]
                        self.state.ijk_f[1] += disp_ijk[1]
                        self.state.ijk_f[2] += disp_ijk[2]

                        new_ijk = [
                            int(round(self.state.ijk_f[0])),
                            int(round(self.state.ijk_f[1])),
                            int(round(self.state.ijk_f[2]))
                        ]

                        # Boundary clamping
                        dims = self.state.volume.dimensions
                        new_ijk[0] = max(0, min(new_ijk[0], dims[0]-1))
                        new_ijk[1] = max(0, min(new_ijk[1], dims[1]-1))
                        new_ijk[2] = max(0, min(new_ijk[2], dims[2]-1))

                        self.mw.set_state_ijk(new_ijk)
            except Exception:
                pass

        frames = self.state.frames
        if not frames:
            return
        next_index = (self.state.frame_index + 1) % len(frames)
        self.set_frame(next_index)


class MPRManager:
    def __init__(self, state: AppState, viewers: Dict[str, vtk.vtkResliceImageViewer], mw: Any):
        self.state = state
        self.viewers = viewers
        self.mw = mw
        self.reslice_filters = {}

    def update_mpr(self, img, recenter: bool = False):
        if img is None:
            return

        dims = img.GetDimensions()
        if recenter:
            self.state.ijk = [dims[0] // 2, dims[1] // 2, dims[2] // 2]
            self.state.ijk_f = [float(v) for v in self.state.ijk]
        else:
            self.state.ijk = [
                max(0, min(int(self.state.ijk[axis]), dims[axis] - 1))
                for axis in (0, 1, 2)
            ]
            self.state.ijk_f = [float(v) for v in self.state.ijk]

        if self.state.volume is not None and self.state.volume.affine_matrix is not None:
            center = self.mw.safe_multiply_point(self.state.volume.affine_matrix, tuple(self.state.ijk))
        else:
            center = [float(v) for v in self.state.ijk]

        for key, viewer in self.viewers.items():
            viewer.SetInputData(img)
            axis = self.mw.orientation_axis.get(key, 2)
            viewer.SetSlice(max(0, min(dims[axis] - 1, int(self.state.ijk[axis]))))
            cursor = viewer.GetResliceCursor()
            if cursor:
                cursor.SetCenter(center)
                cursor.Update()

    def initialize_viewers(self, reset_camera: bool = False) -> None:
        if self.state.volume is None:
            return

        if self.state.volume.image_data is None:
            return
        # Guard: skip if VTK volume has no geometry yet
        if self.state.volume.image_data.GetPointData().GetScalars() is None:
            return

        dims = self.state.volume.dimensions
        scalar_range = self.state.volume.image_data.GetScalarRange()
        if scalar_range is None:
            return

        s_min, s_max = scalar_range
        if abs(s_max - s_min) < 1e-8:
            return

        data_min, data_max = scalar_range

        window = data_max - data_min
        level = (data_max + data_min) / 2

        if not self.mw.play_timer.isActive():
            self.mw.window_slider.blockSignals(True)
            self.mw.level_slider.blockSignals(True)
            self.mw.window_slider.setRange(1, max(8000, int(window * 3)))
            self.mw.window_slider.setValue(int(window))
            self.mw.level_slider.setRange(int(data_min - window), int(data_max + window))
            self.mw.level_slider.setValue(int(level))
            self.mw.window_slider.blockSignals(False)
            self.mw.level_slider.blockSignals(False)

            for key, slider in self.mw.slice_sliders.items():
                if slider:
                    axis = self.mw.orientation_axis[key]
                    slider.blockSignals(True)
                    slider.setRange(0, dims[axis] - 1)
                    slider.setValue(self.state.ijk[axis])
                    slider.setEnabled(True)
                    slider.blockSignals(False)

        for key, viewer in self.viewers.items():
            cursor_widget = viewer.GetResliceCursorWidget()
            if cursor_widget:
                # Set input data directly to the viewer (standard VTK MPR approach)
                viewer.SetInputData(self.state.volume.image_data)
                cursor_widget.On()

            # 2. Update World-Space Center & Orientation (STRICT SAFE MODE)
            if not self.mw.has_affine():
                return
            world_center = self.mw.safe_multiply_point(self.state.volume.affine_matrix, tuple(self.state.ijk))

            reslice_cursor = viewer.GetResliceCursor()
            if reslice_cursor:
                reslice_cursor.SetCenter(world_center)
                reslice_cursor.Update()

            if not self.mw.play_timer.isActive():
                viewer.SetColorWindow(float(window))
                viewer.SetColorLevel(float(level))

            if reset_camera:
                renderer = viewer.GetRenderer()
                camera = renderer.GetActiveCamera()
                camera.SetViewUp(*camera_view_up_for_slice_axis(self.mw.orientation_axis.get(key, 2)))
                camera.ParallelProjectionOn()
                bounds = viewer.GetImageActor().GetBounds()
                if (
                    bounds
                    and all(np.isfinite(v) for v in bounds)
                    and bounds[0] <= bounds[1]
                    and bounds[2] <= bounds[3]
                    and bounds[4] <= bounds[5]
                ):
                    renderer.ResetCamera(bounds)
                else:
                    renderer.ResetCamera()
                self.fit_camera_to_slice(key, viewer)
                renderer.ResetCameraClippingRange()

        self.mw._dirty["render"] = True
        self.mw.request_render()

        self.mw.update_sync_marker()

        if reset_camera or self.mw._dirty.get("volume_render", False):
            self.mw.configure_volume_rendering(reset_camera=reset_camera)
            self.mw._dirty["volume_render"] = False

        for viewer in self.viewers.values():
            viewer.GetRenderer().ResetCameraClippingRange()

    def fit_camera_to_slice(self, key: str, viewer: vtk.vtkResliceImageViewer) -> None:
        if self.state.volume is None or self.state.volume.image_data is None:
            return

        render_size = viewer.GetRenderWindow().GetSize()
        if render_size[0] <= 0 or render_size[1] <= 0:
            return

        viewer.GetRenderWindow().Render()
        renderer = viewer.GetRenderer()
        camera = viewer.GetRenderer().GetActiveCamera()
        camera.ParallelProjectionOn()
        
        # Calculate a single, uniform scale based on the maximum physical dimension of the volume
        img = self.state.volume.image_data
        dims = img.GetDimensions()
        spacing = img.GetSpacing()
        
        max_dim = max(
            float(max(1, dims[0] - 1)) * float(spacing[0]),
            float(max(1, dims[1] - 1)) * float(spacing[1]),
            float(max(1, dims[2] - 1)) * float(spacing[2])
        )

        aspect = max(0.1, float(render_size[0]) / float(render_size[1]))
        # Use a slightly larger multiplier (1.05) to ensure padding around the image
        parallel_scale = 0.5 * max(max_dim, max_dim / aspect) * 1.05

        camera.SetParallelScale(parallel_scale)
        renderer.ResetCameraClippingRange()

    def fit_camera_to_volume_plane(
        self,
        key: str,
        viewer: vtk.vtkResliceImageViewer,
        render_size: Tuple[int, int],
    ) -> None:
        # Both methods now use the same uniform scaling logic
        self.fit_camera_to_slice(key, viewer)

    def fit_cameras(self) -> None:
        if self.state.volume is None:
            return
        for key, viewer in self.viewers.items():
            self.fit_camera_to_slice(key, viewer)
        self.mw.request_render()


class FlowManager:
    def __init__(self, state: AppState, mw: Any):
        self.state = state
        self.mw = mw

    def toggle_4d_flow(self, checked: bool) -> None:
        self.mw.is_flow_mode = checked
        if checked:
            if self.mw.ensure_velocity_vectors_for_current_frame():
                self.mw.show_status("4D Flow Analysis Enabled: synchronization marker will follow velocity vectors.")
            else:
                self.mw.show_status("4D Flow Analysis Enabled: RL/AP/FH phase vectors are not available for this loaded component set.")
        else:
            self.mw.show_status("4D Flow Analysis Disabled.")
        if self.state.volume is not None:
            self.mw.configure_volume_rendering()
            self.mw.request_render()

    def update_sync_marker(self) -> None:
        if self.state.volume is None:
            return

        if not self.mw.has_affine():
            return

        world_pos = self.mw.safe_multiply_point(self.state.volume.affine_matrix, tuple(self.state.ijk))
        self.mw.marker_actor.SetPosition(world_pos)

        for key, viewer in self.mw.mpr_viewers.items():
            cursor_widget = viewer.GetResliceCursorWidget()
            if cursor_widget:
                cursor_widget.Render()


class ROIManager:
    def __init__(self, state: AppState, mw: Any):
        self.state = state
        self.mw = mw

    def toggle_roi_tools(self, state: int) -> None:
        if self.state.volume is None or self.state.volume.image_data is None:
            return
        enabled = (state == QtCore.Qt.CheckState.Checked)
        for widget in self.mw.roi_widgets.values():
            if enabled: widget.On()
            else: widget.Off()

    def toggle_distance_tools(self, state: int) -> None:
        if self.state.volume is None or self.state.volume.image_data is None:
            return
        enabled = (state == QtCore.Qt.CheckState.Checked)
        for widget in self.mw.distance_widgets.values():
            if enabled: widget.On()
            else: widget.Off()

    def on_roi_finished(self, key: str) -> None:
        if self.state.volume is None or self.state.volume.image_data is None or self.mw.roi_analyzer is None:
            return

        render_window = self.mw.vtk_widgets[key].GetRenderWindow()
        if not render_window:
            return

        renderer = render_window.GetRenderers().GetFirstRenderer()
        if not renderer:
            return

        representation = self.mw.roi_widgets[key].GetRepresentation()
        pos1 = representation.GetPosition()
        pos2 = representation.GetPosition2()

        # Ignore incomplete widget state before converting ROI bounds.
        if not (0 <= pos1[0] <= 1 and 0 <= pos1[1] <= 1):
            return

        # Calculate viewport coordinates
        size = render_window.GetSize()
        x1, y1 = int(pos1[0] * size[0]), int(pos1[1] * size[1])
        x2, y2 = int((pos1[0] + pos2[0]) * size[0]), int((pos1[1] + pos2[1]) * size[1])

        # Ensure x1 < x2 and y1 < y2
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)

        axis = self.mw.orientation_axis[key]
        slice_index = self.state.ijk[axis]
        stats = self.mw.roi_analyzer.analyze_viewport_roi(
            renderer,
            (x_min, y_min, x_max, y_max),
            axis,
            slice_index,
        )

        if stats:
            msg = (f"ROI {key.upper()}: Mean={stats['mean']:.1f}, "
                   f"Std={stats['std']:.1f}, Max={stats['max']:.1f}, "
                   f"Area={stats['count']}px")
            self.mw.show_status(msg, timeout_ms=6000)
