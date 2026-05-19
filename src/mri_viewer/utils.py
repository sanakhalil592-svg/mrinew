import vtk
from typing import Tuple

def set_vtk_input(obj, data):
    """Safe VTK input setter with explicit support for mappers and filters."""
    if obj is None:
        return
    try:
        if hasattr(obj, "SetInputData"):
            obj.SetInputData(data)
        elif hasattr(obj, "SetInputConnection") and data is not None:
            if hasattr(data, "GetProducerPort"):
                obj.SetInputConnection(data.GetProducerPort())
            elif hasattr(data, "GetOutputPort"):
                obj.SetInputConnection(data.GetOutputPort())
    except Exception:
        pass

def camera_view_up_for_slice_axis(axis: int) -> Tuple[float, float, float]:
    """Return a non-parallel camera up vector for VTK slice orientation axes."""
    if int(axis) == 2:
        return (0.0, 1.0, 0.0)
    return (0.0, 0.0, 1.0)

def get_reslice_axes(view):
    m = vtk.vtkMatrix4x4()
    m.Identity()

    if view == "axial":
        # XY plane (normal Z)
        m.DeepCopy((1,0,0,0,
                    0,1,0,0,
                    0,0,1,0,
                    0,0,0,1))

    elif view == "coronal":
        # XZ plane (normal Y)
        m.DeepCopy((1,0,0,0,
                    0,0,1,0,
                    0,-1,0,0,
                    0,0,0,1))

    elif view == "sagittal":
        # YZ plane (normal X)
        m.DeepCopy((0,0,-1,0,
                    1,0,0,0,
                    0,-1,0,0,
                    0,0,0,1))

    return m
