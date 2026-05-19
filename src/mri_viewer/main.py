from __future__ import annotations

import logging
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PySide6 import QtCore, QtWidgets, QtGui
from PySide6.QtCore import Signal
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from mri_viewer.dicom_loader import DicomLoader, DicomVolume, StudyData
from mri_viewer.roi import RoiAnalyzer

vtk.vtkObject.GlobalWarningDisplayOff()
PROJECT_ROOT = Path(__file__).resolve().parents[2]


from mri_viewer.utils import set_vtk_input, camera_view_up_for_slice_axis, get_reslice_axes
from mri_viewer.state import AppState
from mri_viewer.widgets import ViewportRenderWidget, TransferFunctionWidget
from mri_viewer.managers import (
    vtkSmartVolumeMapper,
    VolumeManager,
    MPRManager,
    FlowManager,
    ROIManager
)

class MainWindow(QtWidgets.QMainWindow):

    DARK_STYLE = """
        QMainWindow, QWidget {
            background-color: #1e1e1e;
            color: #e0e0e0;
            font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        }
        QPushButton {
            background-color: #3d3d3d;
            border: 1px solid #555;
            padding: 5px 15px;
            border-radius: 4px;
            min-height: 25px;
        }
        QPushButton:hover {
            background-color: #4d4d4d;
            border-color: #666;
        }
        QPushButton:pressed {
            background-color: #2d2d2d;
        }
        QPushButton:checked {
            background-color: #007acc;
            color: white;
        }
        QComboBox, QSlider::handle:horizontal {
            background-color: #3d3d3d;
            border: 1px solid #555;
        }
        QComboBox {
            padding: 3px 10px;
            border-radius: 3px;
        }
        QComboBox::drop-down {
            border: none;
        }
        QSlider::groove:horizontal {
            border: 1px solid #444;
            height: 6px;
            background: #222;
            margin: 2px 0;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #007acc;
            border: 1px solid #005a9e;
            width: 14px;
            height: 14px;
            margin: -5px 0;
            border-radius: 7px;
        }
        QLabel {
            font-weight: 500;
        }
        #StatusPanel {
            background-color: #252526;
            border-top: 1px solid #333;
        }
        #StatusLabel {
            color: #00aaff;
            font-family: 'Consolas', monospace;
            padding: 7px 10px;
        }
    """

    class DownloadThread(QtCore.QThread):
        finished_signal = Signal(str)
        error_signal = Signal(str)

        def run(self):
            process = None
            try:
                sample_script = PROJECT_ROOT / "download_sample.py"
                process = subprocess.Popen(
                    [sys.executable, str(sample_script)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    cwd=str(PROJECT_ROOT),
                )
                out, err = process.communicate(timeout=300)
                if process.returncode == 0:
                    self.finished_signal.emit(out)
                else:
                    self.error_signal.emit(err or out)
            except subprocess.TimeoutExpired:
                if process:
                    process.kill()
                self.error_signal.emit("Sample preparation timed out")
            except Exception as e:
                self.error_signal.emit(str(e))

    class LoadThread(QtCore.QThread):
        finished_signal = Signal(object, str)
        error_signal = Signal(str)

        def __init__(self, directory: str):
            super().__init__()
            self.directory = directory

        def run(self):
            try:
                study = DicomLoader.load_study(self.directory)
                self.finished_signal.emit(study, self.directory)
            except Exception as e:
                self.error_signal.emit(str(e))

    @staticmethod
    def safe_multiply_point(matrix: vtk.vtkMatrix4x4, point: List[float] | Tuple[float, ...]) -> List[float]:
        # Robust wrapper to prevent crashes in VTK's MultiplyPoint and detect NaN propagation
        if matrix is None:
            return [float(point[0]), float(point[1]), float(point[2])]

        try:
            det = matrix.Determinant()
        except Exception:
            return [float(point[0]), float(point[1]), float(point[2])]

        if abs(det) < 1e-8:
            return [float(point[0]), float(point[1]), float(point[2])]

        pt = [float(point[0]), float(point[1]), float(point[2]), 1.0]
        # Check for NaN/Inf in input
        if np.any(np.isnan(pt)) or np.any(np.isinf(pt)):
            return [0.0, 0.0, 0.0]

        out = [0.0, 0.0, 0.0, 0.0]
        matrix.MultiplyPoint(pt, out)

        # Check for NaN/Inf in output
        if np.any(np.isnan(out)) or np.any(np.isinf(out)):
            return [0.0, 0.0, 0.0]

        return [float(out[0]), float(out[1]), float(out[2])]

    def _get_lps_orientation_matrix(self, orientation: str) -> vtk.vtkMatrix4x4:
        m = vtk.vtkMatrix4x4()
        m.Identity()

        # LPS standard orthonormal axes
        if orientation == "axial":
            m.DeepCopy([1,0,0,0,
                        0,1,0,0,
                        0,0,1,0,
                        0,0,0,1])

        elif orientation == "coronal":
            m.DeepCopy([1,0,0,0,
                        0,0,1,0,
                        0,1,0,0,
                        0,0,0,1])

        elif orientation == "sagittal":
            m.DeepCopy([0,1,0,0,
                        0,0,1,0,
                        1,0,0,0,
                        0,0,0,1])

        return m

    def configure_mpr_orientation_from_volume(self, volume: DicomVolume) -> None:
        if volume is None or volume.affine_matrix is None:
            return

        voxel_dirs: List[np.ndarray] = []
        for col in range(3):
            v = np.array(
                [volume.affine_matrix.GetElement(row, col) for row in range(3)],
                dtype=np.float64,
            )
            norm = float(np.linalg.norm(v))
            voxel_dirs.append(v / norm if norm > 1e-8 else v)

        # patient axes: 0=RL/LR, 1=AP/PA, 2=FH/HF in DICOM LPS space
        best_perm = max(
            permutations((0, 1, 2)),
            key=lambda perm: sum(abs(voxel_dirs[perm[patient_axis]][patient_axis]) for patient_axis in range(3)),
        )
        patient_axis_to_voxel_axis = {patient_axis: best_perm[patient_axis] for patient_axis in range(3)}

        view_patient_axis = {"sagittal": 0, "coronal": 1, "axial": 2}
        patient_axis_codes = {0: "RL", 1: "AP", 2: "FH"}
        plane_specs = {
            "axial": ("Axial", "RL/AP"),
            "coronal": ("Coronal", "RL/FH"),
            "sagittal": ("Sagittal", "AP/FH"),
        }
        for view, patient_axis in view_patient_axis.items():
            voxel_axis = patient_axis_to_voxel_axis[patient_axis]
            self.orientation_axis[view] = voxel_axis
            viewer = self.mpr_viewers.get(view)
            if viewer is not None:
                viewer.SetSliceOrientation(int(voxel_axis))

        for view, patient_axis in view_patient_axis.items():
            label = self.view_title_labels.get(view)
            if label is not None:
                voxel_axis = self.orientation_axis[view]
                title, plane = plane_specs[view]
                axis_code = patient_axis_codes[patient_axis]
                direction = self.patient_direction_label(voxel_dirs[voxel_axis])
                label.setText(f"{title} Slice | plane {plane} | axis {axis_code} ({direction})")
        self.update_mpr_clipping_planes()

    @staticmethod
    def patient_direction_label(direction: np.ndarray) -> str:
        if direction.size < 3 or float(np.linalg.norm(direction)) <= 1e-8:
            return "unknown"
        dominant = int(np.argmax(np.abs(direction)))
        positive = float(direction[dominant]) >= 0.0
        labels = {
            0: ("R-to-L", "L-to-R"),
            1: ("A-to-P", "P-to-A"),
            2: ("F-to-H", "H-to-F"),
        }
        return labels[dominant][0 if positive else 1]

    def update_mpr_clipping_planes(self) -> None:
        if self.state.volume is None or self.state.volume.affine_matrix is None:
            return
        world_center = self.safe_multiply_point(self.state.volume.affine_matrix, tuple(self.state.ijk))
        for key, plane in self.mpr_clipping_planes.items():
            axis = self.orientation_axis.get(key)
            if axis is None:
                continue
            normal = np.array(
                [self.state.volume.affine_matrix.GetElement(row, axis) for row in range(3)],
                dtype=np.float64,
            )
            norm = float(np.linalg.norm(normal))
            if norm <= 1e-8:
                continue
            normal = normal / norm
            plane.SetOrigin(world_center)
            plane.SetNormal(float(normal[0]), float(normal[1]), float(normal[2]))

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MRI Precision Workstation - 4D MPR & 3D Volume")
        self.setMinimumSize(1280, 860)
        self.resize(1680, 1040)
        self.setStyleSheet(self.DARK_STYLE)

        self.study: StudyData | None = None
        self.roi_analyzer: RoiAnalyzer | None = None
        self.vtk_lock = QtCore.QMutex()
        self._slice_sync_in_progress = False
        self._frame_sync_in_progress = False

        self.mpr_viewers: Dict[str, vtk.vtkResliceImageViewer] = {}
        self.mpr_planes: Dict[str, vtk.vtkImageReslice] = {}
        self.mpr_plane_actors: Dict[str, vtk.vtkImageActor] = {}
        self.mpr_clipping_planes: Dict[str, vtk.vtkPlane] = {
            "axial": vtk.vtkPlane(),
            "coronal": vtk.vtkPlane(),
            "sagittal": vtk.vtkPlane()
        }
        self.clipping_enabled = False
        self.orientation_axis = {"axial": 2, "coronal": 1, "sagittal": 0}
        self.view_title_labels: Dict[str, QtWidgets.QLabel] = {}
        self.vtk_widgets: Dict[str, ViewportRenderWidget] = {}
        self.distance_widgets: Dict[str, vtk.vtkDistanceWidget] = {}
        self.roi_widgets: Dict[str, vtk.vtkBorderWidget] = {}
        self.is_flow_mode: bool = False
        self._is_vtk_ready = False
        self._pipeline_lock = threading.RLock()

        self._render_pending = False
        self._render_scheduled = False
        self._suspend_render = False
        self._viewport_refit_scheduled = False

        self.state = AppState()
        self.vol_mgr = VolumeManager(self.state, self)
        self.mpr_mgr = MPRManager(self.state, self.mpr_viewers, self)
        self.flow_mgr = FlowManager(self.state, self)
        self.roi_mgr = ROIManager(self.state, self)

        self._dirty = {
            "volume": False,
            "slice": False,
            "tf": False,
            "volume_render": False,
            "render": False,
        }
        self._last_histogram_volume = None

        self._cached_color_tf = vtk.vtkColorTransferFunction()
        self._cached_opacity_tf = vtk.vtkPiecewiseFunction()

        self.tf_editor = TransferFunctionWidget()
        self.tf_editor.changed.connect(self.on_tf_changed)

        self.volume_renderer = vtk.vtkRenderer()
        self.volume_actor = vtk.vtkVolume()
        self.marker_actor = vtk.vtkActor()
        self.volume_picker = vtk.vtkVolumePicker() if hasattr(vtk, "vtkVolumePicker") else vtk.vtkCellPicker()
        if hasattr(self.volume_picker, "SetTolerance"):
            self.volume_picker.SetTolerance(0.005)
        self._outline_actor: vtk.vtkActor | None = None
        self._outline_filter: vtk.vtkOutlineFilter | None = None
        self.play_timer = QtCore.QTimer(self)
        self.play_timer.setInterval(180)
        self.play_timer.timeout.connect(self.advance_frame)
        self.flow_glyph_actor = vtk.vtkActor()
        self.glyph_mapper = vtk.vtkPolyDataMapper()
        self.flow_glyph_actor.SetMapper(self.glyph_mapper)

        self.flow_streamline_actor = vtk.vtkActor()
        self.stream_mapper = vtk.vtkPolyDataMapper()
        self.flow_streamline_actor.SetMapper(self.stream_mapper)

        # Build the vector-flow pipelines once, then update their inputs per frame.
        self.arrow_source = vtk.vtkArrowSource()
        self.arrow_source.Update()
        self.glyph_filter = vtk.vtkGlyph3D()
        self.glyph_filter.SetSourceConnection(self.arrow_source.GetOutputPort())
        self.glyph_filter.SetVectorModeToUseVector()
        self.glyph_filter.SetScaleModeToScaleByVector()
        self.glyph_filter.SetScaleFactor(1.5)
        self.glyph_filter.OrientOn()

        # Proper StreamTracer init with all integration params
        self.streamer = vtk.vtkStreamTracer()
        self.streamer.SetIntegrationDirectionToBoth()
        self.streamer.SetMaximumPropagation(200)
        self.streamer.SetComputeVorticity(False)
        # Guard: LENGTH_UNIT not present in all VTK builds
        if hasattr(vtk.vtkStreamTracer, "LENGTH_UNIT"):
            self.streamer.SetIntegrationStepUnit(vtk.vtkStreamTracer.LENGTH_UNIT)
        self.streamer.SetInitialIntegrationStep(0.5)
        self.streamer.SetMinimumIntegrationStep(0.1)
        self.streamer.SetMaximumIntegrationStep(2.0)

        # Safe seed source (vtkPointSource is VTK-version safe)
        self.seeds = vtk.vtkPointSource()
        self.seeds.SetCenter(0, 0, 0)
        self.seeds.SetRadius(20)
        self.seeds.SetNumberOfPoints(200)
        self.streamer.SetSourceConnection(self.seeds.GetOutputPort())

        self.volume_renderer.SetBackground(0.05, 0.05, 0.05)
        self.volume_renderer.AddActor(self.flow_glyph_actor)
        self.volume_renderer.AddActor(self.flow_streamline_actor)

        self.last_directory = str(PROJECT_ROOT)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        root_layout = QtWidgets.QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(6)

        # 1. Define all widgets first
        self.load_button = QtWidgets.QPushButton("Load DICOM Folder")
        self.load_button.clicked.connect(self.load_dicom)

        self.download_button = QtWidgets.QPushButton("Prepare Sample Data")
        self.download_button.clicked.connect(self.download_sample_data)
        self.download_button.setToolTip("Prepare public MR DICOM sample files")

        self.component_combo = QtWidgets.QComboBox()
        self.component_combo.setEnabled(False)
        self.component_combo.setMinimumWidth(260)
        self.component_combo.setMinimumContentsLength(24)
        self.component_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.component_combo.currentTextChanged.connect(self.on_component_changed)

        self.play_button = QtWidgets.QPushButton("Play 4D")
        self.play_button.setCheckable(True)
        self.play_button.setEnabled(False)
        self.play_button.toggled.connect(self.toggle_playback)

        self.window_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.window_slider.setRange(1, 4000)
        self.window_slider.setValue(1200)
        self.window_slider.setMinimumWidth(150)
        self.window_slider.valueChanged.connect(self.update_window_level)

        self.level_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.level_slider.setRange(-1500, 1500)
        self.level_slider.setValue(40)
        self.level_slider.setMinimumWidth(150)
        self.level_slider.valueChanged.connect(self.update_window_level)

        self.transfer_combo = QtWidgets.QComboBox()
        self.transfer_combo.addItems(["Soft Tissue", "Bone", "Vascular"])
        self.transfer_combo.currentTextChanged.connect(self.apply_transfer_preset)

        self.distance_checkbox = QtWidgets.QCheckBox("Distance Tool")
        self.distance_checkbox.stateChanged.connect(self.toggle_distance_tools)

        self.roi_checkbox = QtWidgets.QCheckBox("Rectangular ROI")
        self.roi_checkbox.stateChanged.connect(self.toggle_roi_tools)

        self.flow_toggle = QtWidgets.QPushButton("4D Flow")
        self.flow_toggle.setCheckable(True)
        self.flow_toggle.setToolTip("Toggle 4D Flow Analysis")
        self.flow_toggle.toggled.connect(self.toggle_4d_flow)

        self.clipping_button = QtWidgets.QPushButton("Clipping")
        self.clipping_button.setCheckable(True)
        self.clipping_button.setToolTip("Toggle 3D clipping")
        self.clipping_button.toggled.connect(self.toggle_clipping)

        # 2. Add widgets to layouts
        controls_row1 = QtWidgets.QHBoxLayout()
        controls_row1.addWidget(self.load_button)
        controls_row1.addWidget(self.download_button)
        controls_row1.addSpacing(15)
        controls_row1.addWidget(QtWidgets.QLabel("Component"))
        controls_row1.addWidget(self.component_combo, 1) # added stretch factor to allow resizing
        controls_row1.addSpacing(15)
        controls_row1.addWidget(self.play_button)
        controls_row1.addStretch()

        controls_row2 = QtWidgets.QHBoxLayout()
        controls_row2.addWidget(QtWidgets.QLabel("Window"))
        controls_row2.addWidget(self.window_slider)
        controls_row2.addSpacing(10)
        controls_row2.addWidget(QtWidgets.QLabel("Level"))
        controls_row2.addWidget(self.level_slider)
        controls_row2.addSpacing(15)
        controls_row2.addWidget(QtWidgets.QLabel("Transfer"))
        controls_row2.addWidget(self.transfer_combo)
        controls_row2.addSpacing(15)
        controls_row2.addWidget(self.distance_checkbox)
        controls_row2.addWidget(self.roi_checkbox)
        controls_row2.addSpacing(15)
        controls_row2.addWidget(self.flow_toggle)
        controls_row2.addWidget(self.clipping_button)
        controls_row2.addStretch()

        root_layout.addLayout(controls_row1)
        root_layout.addLayout(controls_row2)

        frame_row = QtWidgets.QHBoxLayout()
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self.on_frame_changed)
        self.frame_label = QtWidgets.QLabel("Frame: n/a")
        self.frame_label.setMinimumWidth(360)
        self.frame_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        frame_row.addWidget(QtWidgets.QLabel("4D Frame"))
        frame_row.addWidget(self.frame_slider)
        frame_row.addWidget(self.frame_label)
        root_layout.addLayout(frame_row)

        slicer_row = QtWidgets.QHBoxLayout()
        self.slice_sliders: Dict[str, QtWidgets.QSlider] = {}
        for key in ["axial", "coronal", "sagittal"]:
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setEnabled(False)

            slider.valueChanged.connect(
                lambda value, k=key: self.on_slice_changed(k, value)
            )
            self.slice_sliders[key] = slider

            column = QtWidgets.QVBoxLayout()
            title = QtWidgets.QLabel(f"{key.capitalize()} Slice")
            self.view_title_labels[key] = title
            column.addWidget(title)
            column.addWidget(slider)
            slicer_row.addLayout(column)

        root_layout.addLayout(slicer_row)

        vtk_grid = QtWidgets.QGridLayout()
        for idx, key in enumerate(["axial", "coronal", "sagittal", "volume3d"]):
            widget = ViewportRenderWidget(root)
            widget.setFocusPolicy(QtCore.Qt.StrongFocus)
            widget.resized.connect(self.schedule_viewport_refit)
            widget.Initialize()
            widget.Start()
            self.vtk_widgets[key] = widget
            vtk_grid.addWidget(widget, idx // 2, idx % 2)

        # Stable 4-quadrant workstation layout.
        vtk_grid.setSpacing(0)
        vtk_grid.setContentsMargins(0, 0, 0, 0)
        vtk_grid.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)
        vtk_grid.setRowStretch(0, 1)
        vtk_grid.setRowStretch(1, 1)
        vtk_grid.setColumnStretch(0, 1)
        vtk_grid.setColumnStretch(1, 1)
        vtk_grid.setRowMinimumHeight(0, 0)
        vtk_grid.setRowMinimumHeight(1, 0)
        vtk_grid.setColumnMinimumWidth(0, 0)
        vtk_grid.setColumnMinimumWidth(1, 0)

        root_layout.addLayout(vtk_grid, 1)

        # Add Transfer Function Editor to a side panel or bottom
        tf_panel = QtWidgets.QGroupBox("Interactive Transfer Function (Opacity Editor)")
        tf_panel.setMinimumHeight(104)
        tf_panel.setMaximumHeight(126)
        tf_panel.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        tf_layout = QtWidgets.QVBoxLayout(tf_panel)
        tf_layout.setContentsMargins(8, 10, 8, 8)
        self.tf_editor.setMinimumHeight(66)
        tf_layout.addWidget(self.tf_editor)
        root_layout.addWidget(tf_panel)

        self.status_panel = QtWidgets.QFrame(root)
        self.status_panel.setObjectName("StatusPanel")
        self.status_panel.setMaximumHeight(0)
        self.status_panel.setVisible(False)
        self.status_panel.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        status_layout = QtWidgets.QHBoxLayout(self.status_panel)
        status_layout.setContentsMargins(0, 0, 0, 0)
        self.status_label = QtWidgets.QLabel("")
        self.status_label.setObjectName("StatusLabel")
        self.status_label.setWordWrap(True)
        status_layout.addWidget(self.status_label)
        root_layout.addWidget(self.status_panel)

        self.status_timer = QtCore.QTimer(self)
        self.status_timer.setSingleShot(True)
        self.status_timer.timeout.connect(self.hide_status)
        self.status_animation = QtCore.QPropertyAnimation(self.status_panel, b"maximumHeight", self)
        self.status_animation.setDuration(180)
        self.status_animation.setEasingCurve(QtCore.QEasingCurve.OutCubic)
        self.status_animation.finished.connect(self._on_status_animation_finished)

        self.setCentralWidget(root)

        self._setup_mpr_viewers()
        self._setup_volume_view()

    def show_status(self, message: str, timeout_ms: int = 4500) -> None:
        if not hasattr(self, "status_panel"):
            return
        self.status_label.setText(message)
        self.status_timer.stop()
        self.status_panel.setVisible(True)
        target_height = max(34, self.status_panel.sizeHint().height())
        self.status_animation.stop()
        self.status_animation.setStartValue(max(0, self.status_panel.maximumHeight()))
        self.status_animation.setEndValue(target_height)
        self.status_animation.start()
        if timeout_ms > 0:
            self.status_timer.start(timeout_ms)

    def hide_status(self) -> None:
        if not hasattr(self, "status_panel") or not self.status_panel.isVisible():
            return
        self.status_timer.stop()
        self.status_animation.stop()
        self.status_animation.setStartValue(max(0, self.status_panel.maximumHeight()))
        self.status_animation.setEndValue(0)
        self.status_animation.start()

    def _on_status_animation_finished(self) -> None:
        if hasattr(self, "status_panel") and self.status_panel.maximumHeight() <= 0:
            self.status_panel.setVisible(False)
            self.fit_mpr_cameras()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self.schedule_viewport_refit()

    def schedule_viewport_refit(self) -> None:
        if not hasattr(self, "_viewport_refit_scheduled") or self._viewport_refit_scheduled:
            return
        self._viewport_refit_scheduled = True
        QtCore.QTimer.singleShot(0, self.refit_all_viewports)

    def refit_all_viewports(self) -> None:
        if not hasattr(self, "_viewport_refit_scheduled"):
            return
        self._viewport_refit_scheduled = False
        if self.state.volume is not None:
            self.fit_mpr_cameras()
        if hasattr(self, "volume_renderer"):
            self.volume_renderer.ResetCameraClippingRange()
        self.request_render()

    def fit_mpr_cameras(self) -> None:
        if hasattr(self, "mpr_mgr"):
            self.mpr_mgr.fit_cameras()

    def _setup_mpr_viewers(self) -> None:
        # Create a shared grayscale lookup table for pixel-perfect display
        self.grayscale_lut = vtk.vtkLookupTable()
        self.grayscale_lut.SetRange(0, 255)
        self.grayscale_lut.SetValueRange(0.0, 1.0)
        self.grayscale_lut.SetSaturationRange(0.0, 0.0)
        self.grayscale_lut.SetRampToLinear()
        self.grayscale_lut.Build()

        def make_callback(k):
            return lambda obj, evt: self.on_viewer_slice_changed(k)

        def make_cursor_callback(k):
            return lambda obj, evt: self.on_reslice_cursor_changed(k)

        def make_roi_callback(k):
            return lambda obj, evt: self.on_roi_finished(k)

        for key in ["axial", "coronal", "sagittal"]:
            viewer = vtk.vtkResliceImageViewer()

            viewer.SetResliceModeToAxisAligned()
            viewer.SetSliceOrientation(self.orientation_axis.get(key, 2))

            viewer.SetResliceMode(0)  # IMPORTANT: axis-aligned

            # Hide annotations when supported by the installed VTK build.
            if hasattr(viewer, "SetShowAnnotations"):
                viewer.SetShowAnnotations(False)
            viewer.GetRenderer().SetTexturedBackground(False)
            viewer.GetRenderer().RemoveAllViewProps()
            renderer = viewer.GetRenderer()
            if hasattr(renderer, "AutomaticLightRenderOff"):
                renderer.AutomaticLightRenderOff()
            elif hasattr(renderer, "AutomaticLightCreationOff"):
                renderer.AutomaticLightCreationOff()

            rw = self.vtk_widgets[key].GetRenderWindow()
            viewer.SetRenderWindow(rw)
            rw.SetWindowName("")
            viewer.SetupInteractor(rw.GetInteractor())
            viewer.AddObserver("SliceChangedEvent", make_callback(key))
            cursor_widget = viewer.GetResliceCursorWidget()
            if cursor_widget:
                cursor_widget.AddObserver("InteractionEvent", make_cursor_callback(key))
                cursor_widget.AddObserver("EndInteractionEvent", make_cursor_callback(key))

            # Removed redundant vtkCursor2D. Relying entirely on vtkResliceCursorWidget for crosshairs.

            # Pixel-perfect and neutral background settings
            # Dark neutral background, linear interpolation
            viewer.GetRenderer().SetBackground(0.05, 0.05, 0.05)
            viewer.GetImageActor().GetProperty().SetInterpolationTypeToLinear()
            viewer.SetLookupTable(self.grayscale_lut)

            self.mpr_viewers[key] = viewer


            distance_widget = vtk.vtkDistanceWidget()
            distance_widget.SetInteractor(self.vtk_widgets[key].GetRenderWindow().GetInteractor())
            dist_rep = vtk.vtkDistanceRepresentation2D()
            # Ensure distance tool reflects physical millimeters (LPS World)
            dist_rep.SetLabelFormat("%g mm")
            distance_widget.SetRepresentation(dist_rep)
            distance_widget.Off()
            self.distance_widgets[key] = distance_widget

            roi_widget = vtk.vtkBorderWidget()
            roi_widget.SetInteractor(self.vtk_widgets[key].GetRenderWindow().GetInteractor())
            roi_rep = vtk.vtkBorderRepresentation()
            roi_rep.SetShowBorderToOn()
            roi_rep.ProportionalResizeOff()
            roi_widget.SetRepresentation(roi_rep)
            roi_widget.AddObserver("EndInteractionEvent", make_roi_callback(key))
            roi_widget.Off()
            self.roi_widgets[key] = roi_widget

            viewer.GetRenderWindow().Render()

    def _setup_volume_view(self) -> None:
        render_window = self.vtk_widgets["volume3d"].GetRenderWindow()
        render_window.AddRenderer(self.volume_renderer)
        interactor = render_window.GetInteractor()
        style = vtk.vtkInteractorStyleTrackballCamera()
        interactor.SetInteractorStyle(style)
        interactor.SetPicker(self.volume_picker)
        interactor.AddObserver("LeftButtonPressEvent", self.on_volume_left_click)
        self.volume_renderer.SetBackground(0.0, 0.0, 0.0)

        marker_source = vtk.vtkSphereSource()
        marker_source.SetRadius(2.0)
        marker_mapper = vtk.vtkPolyDataMapper()
        marker_mapper.SetInputConnection(marker_source.GetOutputPort())
        self.marker_actor.SetMapper(marker_mapper)
        self.marker_actor.GetProperty().SetColor(1.0, 1.0, 0.0)
        self.volume_renderer.AddActor(self.marker_actor)

        # Initialize Clipping Planes (facing standard directions)
        self.mpr_clipping_planes["axial"].SetNormal(0, 0, 1)
        self.mpr_clipping_planes["coronal"].SetNormal(0, 1, 0)
        self.mpr_clipping_planes["sagittal"].SetNormal(1, 0, 0)

        # Initialize 3D MPR Planes (Slice Visualization)
        for key, color in [("axial", (1, 0, 0)), ("coronal", (0, 1, 0)), ("sagittal", (1, 1, 0))]:
            actor = vtk.vtkImageActor()
            actor.GetProperty().SetOpacity(0.7)
            self.mpr_plane_actors[key] = actor
            self.volume_renderer.AddActor(actor)

    def download_sample_data(self) -> None:
        self.download_button.setEnabled(False)
        self.show_status("Preparing sample DICOM files...", timeout_ms=0)

        self.thread = self.DownloadThread()
        self.thread.finished_signal.connect(self.on_download_finished)
        self.thread.error_signal.connect(self.on_download_error)
        self.thread.start()

    def on_download_finished(self, output: str) -> None:
        self.download_button.setEnabled(True)
        self.show_status("Sample data ready. Click 'Load DICOM Folder' and select the 'data/sample_series' directory.")
        QtWidgets.QMessageBox.information(self, "Sample Data Ready", "Sample data has been prepared in 'data/sample_series'.\n\nYou can now load it using the 'Load DICOM Folder' button.")

    def on_download_error(self, error: str) -> None:
        self.download_button.setEnabled(True)
        self.show_status(f"Sample preparation failed: {error[:80]}...", timeout_ms=8000)
        QtWidgets.QMessageBox.critical(self, "Sample Data Error", f"Failed to prepare sample data:\n{error}")

    def load_dicom(self) -> None:
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select DICOM Series Folder",
            self.last_directory
        )

        if not directory:
            return

        self.start_dicom_load(directory)

    def start_dicom_load(self, directory: str) -> None:
        self.load_button.setEnabled(False)
        self.download_button.setEnabled(False)
        self.component_combo.setEnabled(False)
        self.play_button.setEnabled(False)
        self.frame_slider.setEnabled(False)
        self.show_status("Loading DICOM study in background... Please wait.", timeout_ms=0)

        self.load_thread = self.LoadThread(directory)
        self.load_thread.finished_signal.connect(self.on_study_loaded)
        self.load_thread.error_signal.connect(self.on_study_load_error)
        self.load_thread.finished.connect(self.load_thread.deleteLater)
        self.load_thread.start()

    def on_study_load_error(self, error: str) -> None:
        self.load_button.setEnabled(True)
        self.download_button.setEnabled(True)
        self.show_status(f"Load failed: {error}", timeout_ms=8000)
        QtWidgets.QMessageBox.critical(self, "DICOM Error", error)

    def on_study_loaded(self, study: StudyData, directory: str) -> None:
        try:
            self.study = study
            self.last_directory = directory

            # pick default component
            comp_name = self.study.default_component
            self.state.component = comp_name

            volumes = self.study.frames_by_component.get(comp_name, [])
            if not volumes:
                raise ValueError("No volumes found in study.")

            # Ensure VTK recognizes real voxel size (Physical LPS normalization)
            for v in volumes:
                img = v.image_data
                img.SetSpacing(v.spacing)
                if v.uses_vtk_direction:
                    img.SetOrigin(v.origin)
                else:
                    img.SetOrigin(0.0, 0.0, 0.0)

            self.state.frames = volumes
            self.state.frame_index = 0
            dims = volumes[0].dimensions
            self.state.ijk = [dims[0] // 2, dims[1] // 2, dims[2] // 2]
            self.state.ijk_f = [float(v) for v in self.state.ijk]

            self.set_volume(volumes[0], 0, reset_view=True)

            # enable UI
            self.load_button.setEnabled(True)
            self.download_button.setEnabled(True)
            self.component_combo.setEnabled(True)
            self.play_button.setEnabled(len(volumes) > 1)
            self.frame_slider.setEnabled(len(volumes) > 1)

            self.component_combo.blockSignals(True)
            self.component_combo.clear()
            self.component_combo.addItems(self.study.component_names)
            self.component_combo.setCurrentText(comp_name)
            self.component_combo.blockSignals(False)

            # frame slider setup
            self.frame_slider.blockSignals(True)
            self.frame_slider.setRange(0, len(volumes) - 1)
            self.frame_slider.setValue(0)
            self.frame_slider.blockSignals(False)

            # Update range/value only; signal connections are created during UI setup.
            for key, axis in self.orientation_axis.items():
                slider = self.slice_sliders[key]
                slider.blockSignals(True)
                slider.setEnabled(True)
                slider.setRange(0, dims[axis] - 1)
                slider.setValue(self.state.ijk[axis])
                slider.blockSignals(False)

            self.request_render()

            self.show_status("DICOM loaded successfully.")

        except Exception as e:
            self.load_button.setEnabled(True)
            self.download_button.setEnabled(True)
            self.show_status(f"Load failed: {str(e)}", timeout_ms=8000)
            QtWidgets.QMessageBox.critical(self, "DICOM Error", str(e))



    def _render_all(self):
        self._dirty["render"] = True
        self.request_render()

    def update_pipeline(self, reason: str = "slice_changed"):
        """Centralized event pipeline for all VTK and UI updates."""
        with QtCore.QMutexLocker(self.vtk_lock):
            if self.state.volume is None:
                return

        if reason in ["volume_changed", "frame_changed"]:
            img = self.state.volume.image_data

            # 1. Update Core Visualization Data
            self.mpr_mgr.update_mpr(img, recenter=(reason == "volume_changed"))
            self.build_volume_pipeline_once()

            # 2. Update Diagnostic Tooling
            self.roi_analyzer = RoiAnalyzer(self.state.volume)
            self._update_histogram_if_needed(img)

            # 3. Synchronize Viewports & UI
            self.update_frame_controls()
            self.mpr_mgr.initialize_viewers(reset_camera=(reason == "volume_changed"))

            if reason == "volume_changed":
                # Initial slice centering and camera reset handled by mpr_mgr.update_mpr
                pass

            self.apply_transfer_preset(self.transfer_combo.currentText())

        elif reason == "slice_changed":
            self.sync_all_views()
            self.flow_mgr.update_sync_marker()

        self.request_render()

    def has_affine(self) -> bool:
        return self.state.volume is not None and self.state.volume.affine_matrix is not None

    def set_state_ijk(self, ijk):
        with QtCore.QMutexLocker(self.vtk_lock):
            self.state.ijk = list(ijk)
            self.state.ijk_f = list(map(float, ijk))
            self._dirty["slice"] = True
            self.request_render()

    def set_volume(self, volume: DicomVolume, frame_index: int = 0, reset_view: bool = False):
        self.vol_mgr.set_volume(volume, frame_index, reset_view=reset_view)

    def _update_mpr(self, img):
        self.mpr_mgr.update_mpr(img)

    def build_volume_pipeline_once(self):
        if self.state.volume is None:
            return

        img = self.state.volume.image_data

        # 1. Initialize Mapper only if needed (Idempotent)
        mapper = self.volume_actor.GetMapper()
        if not mapper:
            mapper = vtkSmartVolumeMapper()
            self.volume_actor.SetMapper(mapper)

        set_vtk_input(mapper, img)

        # 2. Hardened Actor Registration
        if not getattr(self, "_volume_added", False):
            self.volume_renderer.AddVolume(self.volume_actor)
            self.volume_renderer.AddActor(self.marker_actor)
            self._volume_added = True

        # 3. Detailed Config (Clipping, TF, Flow)
        self.configure_volume_rendering()

    def ensure_velocity_vectors_for_current_frame(self) -> bool:
        if self.study is None or self.state.volume is None:
            return False

        target_vol = self.state.volume
        point_data = target_vol.image_data.GetPointData()
        existing = point_data.GetArray("VelocityVectors")
        if target_vol.vector_data is not None and existing is not None:
            return True

        sources: Dict[str, DicomVolume] = {}
        for volumes in self.study.frames_by_component.values():
            if self.state.frame_index >= len(volumes):
                continue
            volume = volumes[self.state.frame_index]
            if volume.component_role not in {"phase", "velocity"}:
                continue
            if volume.velocity_axis not in {"RL", "AP", "FH"}:
                continue
            if volume.dimensions != target_vol.dimensions:
                continue
            sources[volume.velocity_axis] = volume

        if not all(axis in sources for axis in ("RL", "AP", "FH")):
            return False

        scalars = {
            axis: sources[axis].image_data.GetPointData().GetScalars()
            for axis in ("RL", "AP", "FH")
        }
        if any(array is None for array in scalars.values()):
            return False

        num_points = target_vol.image_data.GetNumberOfPoints()
        if any(array.GetNumberOfTuples() != num_points for array in scalars.values()):
            return False

        arrays = [vtk_to_numpy(scalars[axis]) for axis in ("RL", "AP", "FH")]
        if any(array is None for array in arrays):
            return False

        combined = np.ascontiguousarray(np.stack(arrays, axis=1), dtype=np.float32)
        vtk_vectors = numpy_to_vtk(combined, deep=True, array_type=vtk.VTK_FLOAT)
        vtk_vectors.SetName("VelocityVectors")
        vtk_vectors.SetNumberOfComponents(3)

        old = point_data.GetArray("VelocityVectors")
        if old is not None:
            point_data.RemoveArray("VelocityVectors")
        point_data.AddArray(vtk_vectors)
        point_data.SetVectors(vtk_vectors)
        point_data.SetActiveVectors("VelocityVectors")
        point_data.Modified()

        target_vol.vector_data = vtk_vectors
        return True

    def _update_histogram_if_needed(self, img):
        if self.play_timer.isActive():
            return

        # Only recompute if we don't have a histogram or if the volume itself has changed (Study/Component level)
        if self._last_histogram_volume != img:
            self._last_histogram_volume = img

            scalar_range = img.GetScalarRange()
            scalars = img.GetPointData().GetScalars()
            if scalars is not None and scalars.GetNumberOfTuples() > 0:
                try:
                    from vtk.util.numpy_support import vtk_to_numpy
                    numpy_data = vtk_to_numpy(scalars)
                except Exception:
                    numpy_data = None

                if numpy_data is not None:
                    step = max(10, len(numpy_data) // 50000)
                    sampled = numpy_data[::step]
                    self.tf_editor.set_data(sampled, scalar_range)

    def on_frame_changed(self, value: int):
        if self._frame_sync_in_progress:
            return
        self.vol_mgr.set_frame(value)

    def update_frame_controls(self) -> None:
        if not self.state.frames or not self.state.component:
            return

        frames = self.state.frames
        self._frame_sync_in_progress = True
        try:
            self.frame_slider.setEnabled(len(frames) > 1)
            self.frame_slider.setRange(0, len(frames) - 1)
            self.frame_slider.setValue(self.state.frame_index)
            self.frame_label.setText(frames[self.state.frame_index].frame_label)
        finally:
            self._frame_sync_in_progress = False

    def configure_volume_rendering(self, reset_camera: bool = False) -> None:
        if self.state.volume is None:
            return

        # 1. Reuse Mapper to prevent OpenGL context churn
        mapper = self.volume_actor.GetMapper()
        if not mapper or not isinstance(mapper, vtkSmartVolumeMapper):
            mapper = vtkSmartVolumeMapper()
            self.volume_actor.SetMapper(mapper)

        if hasattr(mapper, "SetBlendModeToComposite"):
            mapper.SetBlendModeToComposite()
        if hasattr(mapper, "SetRequestedRenderModeToGPU"):
            try:
                mapper.SetRequestedRenderModeToGPU()
            except Exception:
                if hasattr(mapper, "SetRequestedRenderModeToDefault"):
                    mapper.SetRequestedRenderModeToDefault()
        if hasattr(mapper, "SetAutoAdjustSampleDistances"):
            mapper.SetAutoAdjustSampleDistances(1)
        if hasattr(mapper, "SetImageSampleDistance"):
            mapper.SetImageSampleDistance(1.0)
        if hasattr(mapper, "SetSampleDistance") and self.state.volume is not None:
            mapper.SetSampleDistance(max(0.35, min(self.state.volume.spacing) * 0.5))

        try:
            current = mapper.GetInputDataObject(0, 0)
            if current != self.state.volume.image_data:
                set_vtk_input(mapper, self.state.volume.image_data)
        except Exception:
            set_vtk_input(mapper, self.state.volume.image_data)

        # 2. Update Clipping Planes
        mapper.RemoveAllClippingPlanes()
        self.update_mpr_clipping_planes()
        if self.clipping_enabled:
            for plane in self.mpr_clipping_planes.values():
                mapper.AddClippingPlane(plane)

        # 3. Reuse Volume Property
        volume_property = self.volume_actor.GetProperty()
        if not volume_property:
            volume_property = vtk.vtkVolumeProperty()
            volume_property.SetInterpolationTypeToLinear()
            volume_property.ShadeOn()
            volume_property.SetAmbient(0.2)
            volume_property.SetDiffuse(0.8)
            volume_property.SetSpecular(0.2)
            volume_property.SetSpecularPower(10)
            self.volume_actor.SetProperty(volume_property)

        # Update Transfer Functions (only if not in high-speed playback to save CPU/GPU)
        if reset_camera or not self.play_timer.isActive():
            self.apply_transfer_preset(self.transfer_combo.currentText())

        # 4. 4D Flow Visualization Throttling (Glyphs & Streamlines)
        has_vectors = self.is_flow_mode and self.ensure_velocity_vectors_for_current_frame()
        if has_vectors and (reset_camera or self.state.frame_index % 5 == 0):
            pd = self.state.volume.image_data.GetPointData()
            if pd.GetArray("VelocityVectors") is None:
                pd.AddArray(self.state.volume.vector_data)

            pd.SetActiveVectors("VelocityVectors")
            pd.Modified()

            set_vtk_input(self.glyph_filter, self.state.volume.image_data)
            self.glyph_filter.SetInputArrayToProcess(
                0, 0, 0,
                vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,
                "VelocityVectors"
            )
            self.glyph_filter.SetVectorModeToUseVector()
            self.glyph_filter.SetScaleModeToScaleByMagnitude()
            self.glyph_filter.SetScaleFactor(1.2)
            self.glyph_filter.OrientOn()
            self.glyph_filter.Update()

            self.glyph_mapper.SetInputConnection(self.glyph_filter.GetOutputPort())
            self.glyph_mapper.Update()

            self.flow_glyph_actor.SetVisibility(bool(self.state.volume.vector_data))

            # STREAMLINES
            set_vtk_input(self.streamer, self.state.volume.image_data)
            self.streamer.SetInputArrayToProcess(
                0, 0, 0,
                vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,
                "VelocityVectors"
            )

            ijk = self.state.ijk
            if self.state.volume.uses_vtk_direction:
                seed_center = self.safe_multiply_point(self.state.volume.affine_matrix, tuple(ijk))
            else:
                sx, sy, sz = self.state.volume.spacing
                seed_center = (float(ijk[0]) * sx, float(ijk[1]) * sy, float(ijk[2]) * sz)
            self.seeds.SetCenter(float(seed_center[0]), float(seed_center[1]), float(seed_center[2]))
            self.seeds.SetRadius(max(self.state.volume.spacing) * 6.0)
            self.seeds.SetNumberOfPoints(200)
            self.seeds.Modified()

            self.streamer.SetSourceConnection(self.seeds.GetOutputPort())

            try:
                self.streamer.Update()
                output_port = self.streamer.GetOutputPort()
                self.stream_mapper.SetInputConnection(output_port)
                self.stream_mapper.Update()
                self.flow_streamline_actor.SetVisibility(bool(self.state.volume.vector_data))
            except Exception:
                self.flow_streamline_actor.SetVisibility(False)

        else:
            self.flow_glyph_actor.SetVisibility(False)
            self.flow_streamline_actor.SetVisibility(False)

        # 5. Apply Global Spatial Orientation.
        # VTK 9+ stores DICOM direction/origin natively on vtkImageData. Older
        # builds fall back to an actor transform derived from the same affine.
        render_matrix = vtk.vtkMatrix4x4()
        render_matrix.Identity()
        if not self.state.volume.uses_vtk_direction:
            render_matrix.DeepCopy(self.state.volume.affine_matrix)
            sx, sy, sz = self.state.volume.spacing
            for i in range(3):
                render_matrix.SetElement(i, 0, render_matrix.GetElement(i, 0) / sx)
                render_matrix.SetElement(i, 1, render_matrix.GetElement(i, 1) / sy)
                render_matrix.SetElement(i, 2, render_matrix.GetElement(i, 2) / sz)

        self.volume_actor.SetUserMatrix(render_matrix)
        self.flow_glyph_actor.SetUserMatrix(render_matrix)
        self.flow_streamline_actor.SetUserMatrix(render_matrix)

        # Actor registration is handled robustly in build_volume_pipeline_once
        pass

        # Update Outline
        if self._outline_filter is None:
            self._outline_filter = vtk.vtkOutlineFilter()
            outline_mapper = vtk.vtkPolyDataMapper()
            outline_mapper.SetInputConnection(self._outline_filter.GetOutputPort())
            self._outline_actor = vtk.vtkActor()
            self._outline_actor.SetMapper(outline_mapper)
            self._outline_actor.GetProperty().SetColor(1, 1, 1)
            self.volume_renderer.AddActor(self._outline_actor)

        set_vtk_input(self._outline_filter, self.state.volume.image_data)
        self._outline_actor.SetUserMatrix(render_matrix)

        if reset_camera:
            self.volume_renderer.ResetCamera()
            camera = self.volume_renderer.GetActiveCamera()
            if camera is not None:
                camera.Zoom(1.05)
            self.volume_renderer.ResetCameraClippingRange()

        if not self.play_timer.isActive() or reset_camera:
            self.request_render()

    def on_tf_changed(self, points):
        if not points:
            return

        opacity_tf = self._cached_opacity_tf
        opacity_tf.RemoveAllPoints()

        for val, alpha in points:
            opacity_tf.AddPoint(val, alpha)

        self.volume_actor.GetProperty().SetScalarOpacity(opacity_tf)

        self._dirty["tf"] = True
        self.request_render()

    def _robust_scalar_window(self) -> Tuple[float, float]:
        if self.state.volume is None:
            return (0.0, 1.0)

        image = self.state.volume.image_data
        scalar_min, scalar_max = image.GetScalarRange()
        scalars = image.GetPointData().GetScalars()
        if scalars is None or scalars.GetNumberOfTuples() <= 0:
            return (float(scalar_min), float(scalar_max))

        try:
            array = vtk_to_numpy(scalars)
        except Exception:
            return (float(scalar_min), float(scalar_max))

        if array is None or array.size == 0:
            return (float(scalar_min), float(scalar_max))

        step = max(1, array.size // 250000)
        sampled = np.asarray(array[::step], dtype=np.float32)
        sampled = sampled[np.isfinite(sampled)]
        if sampled.size == 0:
            return (float(scalar_min), float(scalar_max))

        foreground = sampled[sampled > float(scalar_min)]
        if foreground.size >= 128:
            sampled = foreground

        low, high = np.percentile(sampled, [1.0, 99.6])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            return (float(scalar_min), float(scalar_max))
        return (float(low), float(high))

    def apply_transfer_preset(self, preset_name: str) -> None:
        if self.state.volume is None:
            return

        prop = self.volume_actor.GetProperty()
        color_tf = self._cached_color_tf
        opacity_tf = self._cached_opacity_tf

        color_tf.RemoveAllPoints()
        opacity_tf.RemoveAllPoints()

        scalar_range = self.state.volume.image_data.GetScalarRange()
        scalar_min, scalar_max = map(float, scalar_range)
        display_min, display_max = self._robust_scalar_window()
        if display_max <= display_min:
            display_min, display_max = scalar_min, scalar_max
        span = max(display_max - display_min, 1.0)

        if preset_name == "Bone":
            color_tf.AddRGBPoint(scalar_min, 0, 0, 0)
            color_tf.AddRGBPoint(display_min + 0.35 * span, 0.72, 0.72, 0.55)
            color_tf.AddRGBPoint(display_max, 1, 1, 1)
            opacity_tf.AddPoint(scalar_min, 0.0)
            opacity_tf.AddPoint(display_min + 0.25 * span, 0.0)
            opacity_tf.AddPoint(display_min + 0.55 * span, 0.22)
            opacity_tf.AddPoint(display_max, 0.72)
        elif preset_name == "Vascular":
            color_tf.AddRGBPoint(scalar_min, 0, 0, 0)
            color_tf.AddRGBPoint(display_min + 0.12 * span, 0.35, 0.0, 0.0)
            color_tf.AddRGBPoint(display_min + 0.36 * span, 0.95, 0.18, 0.16)
            color_tf.AddRGBPoint(display_max, 1.0, 0.82, 0.72)
            opacity_tf.AddPoint(scalar_min, 0.0)
            opacity_tf.AddPoint(display_min + 0.12 * span, 0.0)
            opacity_tf.AddPoint(display_min + 0.38 * span, 0.22)
            opacity_tf.AddPoint(display_max, 0.78)
        else:  # Soft Tissue
            color_tf.AddRGBPoint(scalar_min, 0.0, 0.0, 0.0)
            color_tf.AddRGBPoint(display_min + 0.18 * span, 0.48, 0.40, 0.34)
            color_tf.AddRGBPoint(display_min + 0.56 * span, 0.86, 0.76, 0.66)
            color_tf.AddRGBPoint(display_max, 1.0, 0.94, 0.88)
            opacity_tf.AddPoint(scalar_min, 0.0)
            opacity_tf.AddPoint(display_min + 0.10 * span, 0.0)
            opacity_tf.AddPoint(display_min + 0.32 * span, 0.05)
            opacity_tf.AddPoint(display_min + 0.62 * span, 0.22)
            opacity_tf.AddPoint(display_max, 0.58)

        prop.SetColor(color_tf)
        prop.SetScalarOpacity(opacity_tf)
        if hasattr(prop, "SetScalarOpacityUnitDistance"):
            prop.SetScalarOpacityUnitDistance(max(0.35, min(self.state.volume.spacing) * 0.75))

        # Clear gradient opacity if any, as it hides volumes
        prop.SetGradientOpacity(vtk.vtkPiecewiseFunction())

        # Synchronize TF Editor points with the preset
        tf_points = []
        for i in range(opacity_tf.GetSize()):
            val = [0.0, 0.0, 0.0, 0.0]  # VTK needs 4-element buffer: [x, opacity, midpoint, sharpness]
            opacity_tf.GetNodeValue(i, val)
            tf_points.append([float(val[0]), float(val[1])])

        self.tf_editor.points = tf_points
        self.tf_editor.redraw()

        self.request_render()

    def update_window_level(self) -> None:
        if self.state.volume is None:
            return

        window = float(self.window_slider.value())
        level = float(self.level_slider.value())
        self.state.window = window
        self.state.level = level
        for viewer in self.mpr_viewers.values():
            viewer.SetColorWindow(window)
            viewer.SetColorLevel(level)

        self.request_render()

    def on_component_changed(self, component_name: str) -> None:
        if not self.study or self.state.volume is None:
            return

        volumes = self.study.frames_by_component.get(component_name, [])
        if not volumes:
            return

        self.state.component = component_name
        self.state.frames = volumes
        dims = volumes[0].dimensions
        self.state.ijk = [
            max(0, min(int(self.state.ijk[axis]), dims[axis] - 1))
            for axis in (0, 1, 2)
        ]
        self.state.ijk_f = [float(v) for v in self.state.ijk]
        self.set_volume(volumes[0], 0, reset_view=False)



    def toggle_playback(self, checked: bool) -> None:
        if checked:
            self.play_timer.start()
            self.play_button.setText("Pause 4D")
        else:
            self.play_timer.stop()
            self.play_button.setText("Play 4D")
    def set_frame(self, index: int):
        self.vol_mgr.set_frame(index)

    def advance_frame(self) -> None:
        self.vol_mgr.advance_frame()

    def on_slice_changed(self, key: str, value: int) -> None:
        if self.state.volume is None or self._slice_sync_in_progress:
            return
        axis = self.orientation_axis[key]
        curr = list(self.state.ijk)
        curr[axis] = int(value)
        self.set_state_ijk(curr)
        self.update_pipeline(reason="slice_changed")

    def on_viewer_slice_changed(self, key: str) -> None:
        if self.state.volume is None or self._slice_sync_in_progress:
            return
        axis = self.orientation_axis[key]
        curr = list(self.state.ijk)
        curr[axis] = int(self.mpr_viewers[key].GetSlice())
        self.set_state_ijk(curr)
        self.update_pipeline(reason="slice_changed")

    def on_reslice_cursor_changed(self, key: str) -> None:
        if self.state.volume is None or self._slice_sync_in_progress or self.roi_analyzer is None:
            return
        viewer = self.mpr_viewers.get(key)
        if viewer is None:
            return
        cursor = viewer.GetResliceCursor()
        if cursor is None:
            return

        center = cursor.GetCenter()
        if not center or not all(np.isfinite(v) for v in center[:3]):
            return

        ijk_float = list(self.roi_analyzer.world_to_ijk_float((center[0], center[1], center[2])))
        dims = self.state.volume.dimensions
        ijk_int: List[int] = []
        for axis in (0, 1, 2):
            ijk_float[axis] = max(0.0, min(float(dims[axis] - 1), ijk_float[axis]))
            ijk_int.append(int(round(ijk_float[axis])))

        if ijk_int == self.state.ijk:
            return

        with QtCore.QMutexLocker(self.vtk_lock):
            self.state.ijk = ijk_int
            self.state.ijk_f = ijk_float
            self._dirty["slice"] = True

        self.sync_all_views(source=key)
        self.update_sync_marker()

    def sync_all_views(self, source: str | None = None):
        if self.state.volume is None:
            return

        ijk = self.state.ijk

        # update sliders safely
        self._slice_sync_in_progress = True
        try:
            for key, slider in self.slice_sliders.items():
                axis = self.orientation_axis[key]
                val = ijk[axis]

                slider.blockSignals(True)
                slider.setValue(val)
                slider.blockSignals(False)

            # update MPR centers
            if not self.has_affine():
                return

            world_pos = self.safe_multiply_point(
                self.state.volume.affine_matrix, tuple(ijk)
            )

            for key, viewer in self.mpr_viewers.items():
                axis = self.orientation_axis[key]
                target_slice = max(0, min(ijk[axis], self.state.volume.dimensions[axis] - 1))
                if viewer.GetSlice() != target_slice:
                    viewer.SetSlice(int(target_slice))
                cursor = viewer.GetResliceCursor()
                if cursor:
                    cursor.SetCenter(world_pos)
                    cursor.Update()

            self.update_mpr_clipping_planes()

        finally:
            self._slice_sync_in_progress = False

        self._dirty["render"] = True
        self.request_render()

    def toggle_distance_tools(self, state: int) -> None:
        self.roi_mgr.toggle_distance_tools(state)

    def toggle_roi_tools(self, state: int) -> None:
        self.roi_mgr.toggle_roi_tools(state)

    def toggle_4d_flow(self, checked: bool) -> None:
        self.flow_mgr.toggle_4d_flow(checked)

    def toggle_clipping(self, checked: bool) -> None:
        self.clipping_enabled = bool(checked)
        if self.state.volume is not None:
            self.configure_volume_rendering()
        state = "enabled" if self.clipping_enabled else "disabled"
        self.show_status(f"3D clipping {state}.", timeout_ms=3000)

    def update_sync_marker(self) -> None:
        self.flow_mgr.update_sync_marker()

    def request_render(self):
        if self._suspend_render:
            return

        self._dirty["render"] = True

        if self._render_scheduled:
            return

        self._render_scheduled = True
        QtCore.QTimer.singleShot(16, self._render_tick)  # ~60 FPS cap

    def _render_tick(self):
        self._render_scheduled = False

        if not self._dirty["render"]:
            return

        self._dirty["render"] = False

        try:
            # Only render MPR views
            for viewer in self.mpr_viewers.values():
                viewer.GetRenderWindow().Render()

            # 3D view
            if "volume3d" in self.vtk_widgets:
                self.vtk_widgets["volume3d"].GetRenderWindow().Render()

        except Exception:
            pass

    def on_volume_left_click(self, obj, event: str) -> None:
        interactor = obj
        if self.state.volume is None or self.roi_analyzer is None:
            interactor.GetInteractorStyle().OnLeftButtonDown()
            return

        # Absolute LPS localized picking
        click_pos = interactor.GetEventPosition()
        self.volume_picker.Pick(click_pos[0], click_pos[1], 0, self.volume_renderer)

        if self.volume_picker.GetVolume() and self.volume_picker.GetCellId() != -1:
            p = self.volume_picker.GetPickPosition()
            if not all(np.isfinite(v) for v in p):
                return
            ijk = self.roi_analyzer.world_to_ijk(p)
            self.set_state_ijk(ijk)
            self.sync_all_views(source="volume3d")
            self.update_sync_marker()
            return

        interactor.GetInteractorStyle().OnLeftButtonDown()

    def on_roi_finished(self, key: str) -> None:
        self.roi_mgr.on_roi_finished(key)

def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
