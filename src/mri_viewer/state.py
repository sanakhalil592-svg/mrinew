from dataclasses import dataclass, field
from typing import List
from mri_viewer.dicom_loader import DicomVolume

@dataclass
class AppState:
    volume: DicomVolume | None = None
    frames: List[DicomVolume] = field(default_factory=list)
    frame_index: int = 0
    component: str | None = None
    ijk: List[int] = field(default_factory=lambda: [0, 0, 0])
    ijk_f: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    window: float = 1000.0
    level: float = 0.0
