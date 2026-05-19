# MRI Viewer: 4D Flow, MPR, and 3D Volume Rendering

This repository contains a desktop MRI viewer for DICOM folders, with emphasis on geometry-correct loading of multi-component and time-resolved MRI data. It uses Python, PySide6, VTK, pydicom, and NumPy.

## Features

- Load DICOM folders recursively, including extensionless clinical exports.
- Separate mixed components such as magnitude, phase/PCA, and velocity-like series.
- Sort slices by DICOM patient-space geometry using `ImageOrientationPatient`, `ImagePositionPatient`, and `PixelSpacing`.
- Reconstruct temporal frames for 4D Flow-style data using a spatial-temporal grouping strategy.
- Show synchronized axial, coronal, sagittal, and 3D volume views.
- Provide window/level controls, cine playback, distance measurement, and rectangular ROI statistics.

## Install and Run

Create and activate a Python 3.10+ environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the viewer:

```bash
python run.py
```

On Windows systems that use the Python launcher, `py -3` can be used in place of `python`.

## Sample Data

The repository does not include clinical DICOM data. To prepare small public MR DICOM examples for smoke testing:

```bash
python download_sample.py
```

The files are saved to `data/sample_series`. In the GUI, the **Prepare Sample Data** button runs the same script from the repository root and writes to the same folder.

These public files are lightweight MRI examples for verifying the load path. They are not a 4D Flow clinical dataset.

## Dataset Validation

Use the headless checker to validate a folder before opening it in the GUI:

```bash
python check_dataset_compat.py "D:/path/to/dicom/folder"
```

The checker reports each detected component, frame count, dimensions, spacing, origin, and whether VTK direction matrices are active.

## Repository Layout

- `run.py`: application entry point.
- `download_sample.py`: root-relative public MR sample preparation helper.
- `check_dataset_compat.py`: headless DICOM compatibility checker.
- `src/mri_viewer/dicom_loader.py`: DICOM scanning, grouping, sorting, spacing, affine, and VTK volume construction.
- `src/mri_viewer/roi.py`: ROI coordinate conversion and voxel statistics.
- `src/mri_viewer/main.py`: PySide6/VTK GUI, interaction, rendering views, and workflow state.
- `docs/technical_design.md`: technical design and DICOM algorithm notes.
- `docs/submission_email.md`: draft response with the requested technical explanation.

## Verification Checklist

Before submission, run from a clean clone:

```bash
python -m pip install -r requirements.txt
python -m compileall run.py download_sample.py check_dataset_compat.py src
python download_sample.py
python check_dataset_compat.py data/sample_series
python run.py
```

For large 4D Flow datasets, run `check_dataset_compat.py` on the extracted DICOM folder and confirm that the component count, frame count, slice count, spacing, and orientation match the expected dataset metadata.
