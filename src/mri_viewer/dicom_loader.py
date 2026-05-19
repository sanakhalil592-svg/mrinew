from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pydicom
import vtk
from vtk.util.numpy_support import numpy_to_vtk


@dataclass
class DicomVolume:
    image_data: vtk.vtkImageData
    spacing: Tuple[float, float, float]
    origin: Tuple[float, float, float]
    dimensions: Tuple[int, int, int]
    series_uid: str
    component_label: str
    component_role: str
    velocity_axis: str | None
    frame_label: str
    frame_index: int
    frame_count: int
    affine_matrix: vtk.vtkMatrix4x4
    uses_vtk_direction: bool = False
    vector_data: vtk.vtkFloatArray | None = None



@dataclass
class StudyData:
    component_names: List[str]
    frames_by_component: Dict[str, List[DicomVolume]]
    default_component: str


class DicomLoader:
    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _should_skip_path(file_path: Path, root: Path) -> bool:
        non_dicom_suffixes = {
            ".cfg",
            ".csv",
            ".doc",
            ".docx",
            ".gif",
            ".ini",
            ".jpg",
            ".jpeg",
            ".json",
            ".log",
            ".mat",
            ".md",
            ".mp4",
            ".pdf",
            ".png",
            ".py",
            ".pyc",
            ".toml",
            ".txt",
            ".xlsx",
            ".zip",
        }
        if file_path.suffix.lower() in non_dicom_suffixes:
            return True
        skip_dirs = {
            ".git",
            ".hg",
            ".svn",
            ".venv",
            "venv",
            "env",
            "__pycache__",
            "site-packages",
            "dist-info",
        }
        try:
            rel_parts = file_path.relative_to(root).parts[:-1]
        except ValueError:
            rel_parts = file_path.parts[:-1]
        return any(part in skip_dirs or part.startswith(".") for part in rel_parts)

    @staticmethod
    def _to_float_list(value: Any, length: int, default: List[float]) -> List[float]:
        if value is None:
            return list(default)
        try:
            values = list(value)
        except TypeError:
            return list(default)
        if len(values) < length:
            return list(default)
        return [DicomLoader._safe_float(v, default[i]) for i, v in enumerate(values[:length])]

    @staticmethod
    def _functional_group_value(
        ds: pydicom.dataset.Dataset,
        frame_index: int | None,
        sequence_name: str,
        attribute_name: str,
    ) -> Any:
        if frame_index is not None:
            per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
            if per_frame is not None and frame_index < len(per_frame):
                seq = getattr(per_frame[frame_index], sequence_name, None)
                if seq is not None and len(seq) > 0:
                    value = getattr(seq[0], attribute_name, None)
                    if value is not None:
                        return value

        direct = getattr(ds, attribute_name, None)
        if direct is not None:
            return direct

        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        if shared is not None and len(shared) > 0:
            seq = getattr(shared[0], sequence_name, None)
            if seq is not None and len(seq) > 0:
                value = getattr(seq[0], attribute_name, None)
                if value is not None:
                    return value

        return None

    @staticmethod
    def _image_orientation(ds: pydicom.dataset.Dataset, frame_index: int | None = None) -> List[float]:
        value = DicomLoader._functional_group_value(
            ds, frame_index, "PlaneOrientationSequence", "ImageOrientationPatient"
        )
        return DicomLoader._to_float_list(value, 6, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    @staticmethod
    def _image_position(ds: pydicom.dataset.Dataset, frame_index: int | None = None) -> List[float]:
        value = DicomLoader._functional_group_value(
            ds, frame_index, "PlanePositionSequence", "ImagePositionPatient"
        )
        return DicomLoader._to_float_list(value, 3, [0.0, 0.0, 0.0])

    @staticmethod
    def _pixel_spacing(ds: pydicom.dataset.Dataset, frame_index: int | None = None) -> List[float]:
        value = DicomLoader._functional_group_value(
            ds, frame_index, "PixelMeasuresSequence", "PixelSpacing"
        )
        return DicomLoader._to_float_list(value, 2, [1.0, 1.0])

    @staticmethod
    def _slice_spacing_value(ds: pydicom.dataset.Dataset, frame_index: int | None = None) -> float:
        value = DicomLoader._functional_group_value(
            ds, frame_index, "PixelMeasuresSequence", "SpacingBetweenSlices"
        )
        if value is None:
            value = DicomLoader._functional_group_value(
                ds, frame_index, "PixelMeasuresSequence", "SliceThickness"
            )
        return DicomLoader._safe_float(value, 1.0)

    @staticmethod
    def _per_frame_sequence_value(
        ds: pydicom.dataset.Dataset,
        frame_index: int | None,
        sequence_name: str,
        attribute_names: Tuple[str, ...],
    ) -> Any:
        if frame_index is None:
            return None
        per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
        if per_frame is None or frame_index >= len(per_frame):
            return None
        seq = getattr(per_frame[frame_index], sequence_name, None)
        if seq is None or len(seq) == 0:
            return None
        item = seq[0]
        for attr in attribute_names:
            value = getattr(item, attr, None)
            if value is not None:
                return value
        return None

    @staticmethod
    def _temporal_position_value(ds: pydicom.dataset.Dataset, frame_index: int = 0) -> Any:
        direct = getattr(ds, "TemporalPositionIdentifier", None)
        if direct is not None:
            return direct
        value = DicomLoader._per_frame_sequence_value(
            ds,
            frame_index,
            "FrameContentSequence",
            ("TemporalPositionIdentifier", "TemporalPositionIndex", "DimensionIndexValues"),
        )
        return value

    @staticmethod
    def _temporal_sort_tuple(value: Any, fallback: int) -> Tuple[int, ...]:
        if value is None:
            return (fallback,)
        if isinstance(value, (str, bytes)):
            return (DicomLoader._safe_int(value, fallback),)
        try:
            values = list(value)
        except TypeError:
            return (DicomLoader._safe_int(value, fallback),)
        if not values:
            return (fallback,)
        return tuple(DicomLoader._safe_int(v, fallback) for v in values)

    @staticmethod
    def _trigger_time_value(ds: pydicom.dataset.Dataset, frame_index: int = 0) -> float:
        direct = getattr(ds, "TriggerTime", None)
        if direct is not None:
            return DicomLoader._safe_float(direct, float("inf"))
        value = DicomLoader._per_frame_sequence_value(
            ds,
            frame_index,
            "FrameContentSequence",
            ("TriggerTime", "FrameReferenceTime"),
        )
        return DicomLoader._safe_float(value, float("inf"))

    @staticmethod
    def _compute_slice_position(ds: pydicom.dataset.Dataset, fallback: int, frame_index: int | None = None) -> float:
        raw_position = DicomLoader._functional_group_value(
            ds, frame_index, "PlanePositionSequence", "ImagePositionPatient"
        )
        if raw_position is not None:
            position = DicomLoader._to_float_list(raw_position, 3, [0.0, 0.0, 0.0])
            orientation = DicomLoader._image_orientation(ds, frame_index)
            row = np.array(orientation[:3], dtype=np.float64)
            col = np.array(orientation[3:6], dtype=np.float64)
            normal = np.cross(row, col)
            norm = float(np.linalg.norm(normal))
            if norm > 1e-8:
                normal = normal / norm
                point = np.array(position[:3], dtype=np.float64)
                return float(np.dot(point, normal))

        slice_location = getattr(ds, "SliceLocation", None)
        if slice_location is not None:
            return DicomLoader._safe_float(slice_location, float(fallback))

        frame_count = DicomLoader._safe_int(getattr(ds, "NumberOfFrames", 0), 0)
        has_temporal_tag = (
            getattr(ds, "TemporalPositionIdentifier", None) is not None
            or getattr(ds, "TriggerTime", None) is not None
        )
        if frame_count > 1 and frame_index is not None and not has_temporal_tag:
            return float(frame_index)

        return float(fallback)

    @staticmethod
    def _frame_key(ds: pydicom.dataset.Dataset, frame_index: int = 0) -> Tuple[Any, ...]:
        trigger = DicomLoader._trigger_time_value(ds, frame_index)
        return (
            DicomLoader._temporal_position_value(ds, frame_index),
            -1.0 if trigger == float("inf") else trigger,
            DicomLoader._safe_int(getattr(ds, "AcquisitionNumber", None), -1),
            str(getattr(ds, "ContentTime", "")),
        )

    @staticmethod
    def _temporal_sort_key(ds: pydicom.dataset.Dataset, frame_index: int, file_index: int) -> Tuple[Any, ...]:
        tid_value = DicomLoader._temporal_sort_tuple(
            DicomLoader._temporal_position_value(ds, frame_index),
            frame_index,
        )
        trigger = DicomLoader._trigger_time_value(ds, frame_index)
        acquisition = DicomLoader._safe_int(getattr(ds, "AcquisitionNumber", None), -1)
        acquisition_time = str(getattr(ds, "AcquisitionTime", ""))
        content_time = str(getattr(ds, "ContentTime", ""))
        return (tid_value, trigger, acquisition, acquisition_time, content_time, frame_index, file_index)

    @staticmethod
    def _frame_label(key: Tuple[Any, ...], index: int, total: int) -> str:
        tid, trigger_time, acquisition_number, content_time = key
        trigger_text = "-" if trigger_time == -1.0 else f"{trigger_time:.1f} ms"
        tid_text = "-" if tid is None else str(tid)
        acq_text = "-" if acquisition_number == -1 else str(acquisition_number)
        time_text = "-" if not content_time else content_time
        return (
            f"Frame {index + 1}/{total} | Trigger={trigger_text} | "
            f"TID={tid_text} | Acq={acq_text} | ContentTime={time_text}"
        )

    @staticmethod
    def _component_key(ds: pydicom.dataset.Dataset) -> Tuple[Any, ...]:
        image_type = tuple(getattr(ds, "ImageType", []))
        return (
            getattr(ds, "SeriesInstanceUID", ""),
            getattr(ds, "SeriesDescription", ""),
            image_type,
            getattr(ds, "SequenceName", ""),
        )

    @staticmethod
    def _component_label(key: Tuple[Any, ...]) -> str:
        _, series_description, image_type, sequence_name = key
        type_parts = [str(part) for part in image_type if str(part).strip()]
        description = str(series_description).strip()
        sequence = str(sequence_name).strip()
        if description and type_parts:
            return f"{description} | {'/'.join(type_parts)}"
        if description:
            return description
        if type_parts:
            return "/".join(type_parts)
        if sequence:
            return sequence
        return "Default Component"

    @staticmethod
    def _component_role(key: Tuple[Any, ...]) -> str:
        _, series_description, image_type, sequence_name = key
        tokens = [str(part).strip().upper() for part in image_type if str(part).strip()]
        text = " ".join([str(series_description).upper(), *tokens, str(sequence_name).upper()])
        if "PHASE" in text or any(token == "P" for token in tokens):
            return "phase"
        if "VELOCITY" in text or "VENC" in text:
            return "velocity"
        if any(token in {"M", "MAG", "MAGNITUDE", "M_FFE", "M_PCA"} for token in tokens):
            return "magnitude"
        return "other"

    @staticmethod
    def _component_velocity_axis(key: Tuple[Any, ...]) -> str | None:
        _, series_description, _, sequence_name = key
        text = f"{series_description} {sequence_name}".upper()
        normalized = (
            text.replace("|", " ")
            .replace("/", " ")
            .replace("\\", " ")
            .replace("_", " ")
            .replace("-", " ")
            .replace(",", " ")
        )
        tokens = set(normalized.split())
        aliases = {
            "RL": {"RL", "VX", "RIGHTLEFT", "RIGHT", "LEFT"},
            "AP": {"AP", "VY", "ANTERIORPOSTERIOR", "ANTERIOR", "POSTERIOR"},
            "FH": {"FH", "HF", "VZ", "FOOTHEAD", "HEADFOOT", "FOOT", "HEAD"},
        }
        matches = [axis for axis, names in aliases.items() if tokens.intersection(names)]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _read_pixel_array(ds: pydicom.dataset.Dataset) -> np.ndarray:
        try:
            pixels = np.asarray(ds.pixel_array, dtype=np.float32)
            slope = DicomLoader._safe_float(getattr(ds, "RescaleSlope", 1.0), 1.0)
            intercept = DicomLoader._safe_float(getattr(ds, "RescaleIntercept", 0.0), 0.0)
            return pixels * slope + intercept
        except Exception as e:
            raise ValueError(f"Failed to read DICOM pixel data: {e}. Check compression (GDCM/pylibjpeg required).")

    @staticmethod
    def _iter_pixel_frames(ds: pydicom.dataset.Dataset, pixels: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        samples_per_pixel = DicomLoader._safe_int(getattr(ds, "SamplesPerPixel", 1), 1)
        if samples_per_pixel != 1:
            return []
        if pixels.ndim == 2:
            return [(0, pixels)]
        if pixels.ndim == 3:
            declared = DicomLoader._safe_int(getattr(ds, "NumberOfFrames", pixels.shape[0]), pixels.shape[0])
            frame_count = max(1, min(declared, pixels.shape[0]))
            return [(idx, pixels[idx]) for idx in range(frame_count)]
        return []

    @staticmethod
    def _spatial_key(slice_pos: float, tolerance_mm: float = 0.01) -> int:
        return int(round(float(slice_pos) / tolerance_mm))

    @staticmethod
    def _frame_key_from_items(items: List[dict[str, Any]]) -> Tuple[Any, ...]:
        if not items:
            return (None, -1.0, -1, "")
        first = sorted(items, key=lambda item: item["temporal_sort"])[0]
        return DicomLoader._frame_key(first["dataset"], first.get("frame_number", 0))

    @staticmethod
    def _build_frame_item_groups(items: List[dict[str, Any]]) -> List[List[dict[str, Any]]]:
        spatial_groups: Dict[int, List[dict[str, Any]]] = defaultdict(list)
        for item in items:
            spatial_groups[DicomLoader._spatial_key(item["slice_pos"])].append(item)

        if not spatial_groups:
            return []

        ordered_spatial_keys = sorted(
            spatial_groups,
            key=lambda key: float(np.mean([item["slice_pos"] for item in spatial_groups[key]])),
        )

        for group in spatial_groups.values():
            group.sort(
                key=lambda item: (
                    item["temporal_sort"],
                    item["instance"],
                    item["file_index"],
                    item.get("frame_number", 0),
                )
            )

        frame_count = min(len(spatial_groups[key]) for key in ordered_spatial_keys)
        if frame_count <= 0:
            return []

        frame_groups: List[List[dict[str, Any]]] = []
        for frame_idx in range(frame_count):
            frame_items = [spatial_groups[key][frame_idx] for key in ordered_spatial_keys]
            frame_items.sort(
                key=lambda item: (
                    float(item["slice_pos"]),
                    item["instance"],
                    item["file_index"],
                    item.get("frame_number", 0),
                )
            )
            frame_groups.append(frame_items)
        return frame_groups

    @staticmethod
    def _make_volume(
        items: List[dict[str, Any]],
        component_label: str,
        component_role: str,
        velocity_axis: str | None,
        frame_key: Tuple[Any, ...],
        frame_index: int,
        frame_count: int,
    ) -> DicomVolume:
        items.sort(
            key=lambda x: (
                float(x["slice_pos"]),
                int(x["instance"]),
                int(x["file_index"]),
                int(x.get("frame_number", 0)),
            )
        )

        # 2. Extract Geometry from Lead Slice
        first_ds = items[0]["dataset"]
        first_frame = items[0].get("frame_number", 0)
        iop = DicomLoader._image_orientation(first_ds, first_frame)
        px_spacing = DicomLoader._pixel_spacing(first_ds, first_frame)
        sx = DicomLoader._safe_float(px_spacing[1], 1.0)
        sy = DicomLoader._safe_float(px_spacing[0], 1.0)

        # Calculate Physical Slice Spacing
        z_positions = sorted(float(item["slice_pos"]) for item in items)
        unique_positions: List[float] = []
        for pos in z_positions:
            if not unique_positions or abs(pos - unique_positions[-1]) > 1e-3:
                unique_positions.append(pos)
        if len(unique_positions) > 1:
            diffs = np.diff(np.array(unique_positions, dtype=np.float64))
            diffs = np.abs(diffs[np.abs(diffs) > 1e-6])
            sz = float(np.median(diffs)) if diffs.size else DicomLoader._slice_spacing_value(first_ds, first_frame)
        else:
            sz = DicomLoader._slice_spacing_value(first_ds, first_frame)

        # Keep spacing positive so affine transforms remain invertible.
        if sx <= 0: sx = 1.0
        if sy <= 0: sy = 1.0
        if sz <= 1e-6: sz = 1.0
        sz = abs(sz)

        # Stack pixel data after physical slice sorting.
        shapes = [item["pixels"].shape for item in items]
        if len(set(shapes)) != 1:
            raise ValueError("Inconsistent slice shapes detected")

        pixel_data = np.stack(
            [item["pixels"] for item in items],
            axis=0
        ).astype(np.float32, copy=False)

        # 4. Extract Orientation Vectors
        x_cos = np.array(iop[:3], dtype=np.float64)
        y_cos = np.array(iop[3:6], dtype=np.float64)

        x_norm = np.linalg.norm(x_cos)
        y_norm = np.linalg.norm(y_cos)
        if x_norm <= 1e-8 or y_norm <= 1e-8:
            x_cos = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            y_cos = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_norm = y_norm = 1.0

        x_cos = x_cos / x_norm
        y_cos = y_cos / y_norm

        z_cos = np.cross(x_cos, y_cos)
        z_norm = np.linalg.norm(z_cos)
        if z_norm <= 1e-8:
            z_cos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            z_cos = z_cos / z_norm

        # 5. Construct Image Data (Pure Index-Space Architecture)
        depth, height, width = pixel_data.shape
        image_data = vtk.vtkImageData()
        image_data.SetDimensions(width, height, depth)

        # Geometry is carried natively by vtkImageData when VTK supports direction matrices.
        origin = np.array(DicomLoader._image_position(first_ds, first_frame), dtype=np.float64)
        origin = tuple(origin.tolist())

        image_data.SetSpacing(sx, sy, sz)
        image_data.SetOrigin(0.0, 0.0, 0.0)

        # Copy memory to VTK safely (deep=True) to prevent lifetime crashes
        flat_pixels = np.ascontiguousarray(pixel_data, dtype=np.float32).ravel()
        vtk_array = numpy_to_vtk(flat_pixels, deep=True, array_type=vtk.VTK_FLOAT)
        image_data.GetPointData().SetScalars(vtk_array)

        uses_vtk_direction = False
        if hasattr(image_data, "SetDirectionMatrix"):
            direction = vtk.vtkMatrix3x3()
            for i in range(3):
                direction.SetElement(i, 0, float(x_cos[i]))
                direction.SetElement(i, 1, float(y_cos[i]))
                direction.SetElement(i, 2, float(z_cos[i]))
            try:
                image_data.SetOrigin(origin)
                image_data.SetDirectionMatrix(direction)
                uses_vtk_direction = True
            except Exception:
                image_data.SetOrigin(0.0, 0.0, 0.0)

        # 6. Build 4x4 Affine Matrix (Index -> World LPS)
        # Physical = Origin + Rotation * Spacing * Index
        affine = vtk.vtkMatrix4x4()
        affine.Identity()
        for i in range(3):
            affine.SetElement(i, 0, x_cos[i] * sx)
            affine.SetElement(i, 1, y_cos[i] * sy)
            affine.SetElement(i, 2, z_cos[i] * sz)
            affine.SetElement(i, 3, origin[i])

        image_data.Modified()
        image_data.GetPointData().Modified()

        frame_label = DicomLoader._frame_label(frame_key, frame_index, frame_count)
        return DicomVolume(
            image_data=image_data,
            spacing=(sx, sy, sz),
            origin=tuple(origin),
            dimensions=image_data.GetDimensions(),
            series_uid=str(getattr(first_ds, "SeriesInstanceUID", "unknown")),
            component_label=component_label,
            component_role=component_role,
            velocity_axis=velocity_axis,
            frame_label=frame_label,
            frame_index=frame_index,
            frame_count=frame_count,
            affine_matrix=affine,
            uses_vtk_direction=uses_vtk_direction,
        )

    @staticmethod
    def load_study(directory: str) -> StudyData:
        path = Path(directory)
        if not path.exists() or not path.is_dir():
            raise ValueError("Selected path is not a directory.")

        files = [
            file_path
            for file_path in path.rglob("*")
            if file_path.is_file() and not DicomLoader._should_skip_path(file_path, path)
        ]
        if not files:
            raise ValueError("No files were found in the selected folder.")

        candidates: List[dict[str, Any]] = []
        for idx, file_path in enumerate(files):
            try:
                ds = pydicom.dcmread(str(file_path), force=True)
            except Exception:
                continue

            if "PixelData" not in ds:
                continue

            try:
                pixels = DicomLoader._read_pixel_array(ds)
            except Exception:
                continue

            for frame_number, frame_pixels in DicomLoader._iter_pixel_frames(ds, pixels):
                if frame_pixels.ndim != 2:
                    continue
                candidates.append(
                    {
                        "dataset": ds,
                        "pixels": frame_pixels,
                        "shape": frame_pixels.shape,
                        "file_index": idx,
                        "frame_number": frame_number,
                        "instance": DicomLoader._safe_int(getattr(ds, "InstanceNumber", idx), idx),
                        "slice_pos": DicomLoader._compute_slice_position(ds, idx, frame_number),
                        "frame": DicomLoader._frame_key(ds, frame_number),
                        "temporal_sort": DicomLoader._temporal_sort_key(ds, frame_number, idx),
                        "component": DicomLoader._component_key(ds),
                    }
                )

        if not candidates:
            raise ValueError("No valid DICOM image slices found.")

        # Ensure every candidate has a numeric physical position fallback.
        for c in candidates:
            if np.isnan(c["slice_pos"]):
                c["slice_pos"] = float(c["instance"])

        comp_groups = defaultdict(list)
        for c in candidates:
            comp_groups[c["component"]].append(c)

        component_names: List[str] = []
        frames_by_component: Dict[str, List[DicomVolume]] = {}

        for comp_key, items in comp_groups.items():
            base_label = DicomLoader._component_label(comp_key)
            label = base_label
            if label in frames_by_component:
                suffix = 2
                while f"{base_label} #{suffix}" in frames_by_component:
                    suffix += 1
                label = f"{base_label} #{suffix}"
            component_role = DicomLoader._component_role(comp_key)
            velocity_axis = DicomLoader._component_velocity_axis(comp_key)

            frame_groups = DicomLoader._build_frame_item_groups(items)
            volumes: List[DicomVolume] = []
            for idx, frame_items in enumerate(frame_groups):
                f_key = DicomLoader._frame_key_from_items(frame_items)
                vol = DicomLoader._make_volume(
                    frame_items,
                    label,
                    component_role,
                    velocity_axis,
                    f_key,
                    idx,
                    len(frame_groups)
                )
                volumes.append(vol)
            if not volumes:
                continue
            component_names.append(label)
            frames_by_component[label] = volumes

        if not component_names:
            raise ValueError("No DICOM volumes could be reconstructed from the selected folder.")

        component_names.sort()
        default_comp = component_names[0] if component_names else ""
        for name in component_names:
            volumes = frames_by_component.get(name, [])
            role = volumes[0].component_role if volumes else "other"
            lowered = name.lower()
            if role == "magnitude" or "m_ffe" in lowered or "magnitude" in lowered or "mag" in lowered:
                default_comp = name
                break

        # Velocity vectors are assembled lazily for the active frame. This avoids
        # allocating every RL/AP/FH vector volume while loading large 4D studies.

        return StudyData(
            component_names=component_names,
            frames_by_component=frames_by_component,
            default_component=default_comp
        )


