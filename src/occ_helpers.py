"""OpenCASCADE helpers for volume properties and minimum distances."""
import numpy as np
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps


def gprop_volume(solid):
    """
    Return volume properties from GProb
    """
    props = GProp_GProps()
    brepgprop.VolumeProperties(solid, props)
    return props


def cog_and_volume(solid):
    """
    Return CoG and volume from GProp
    """
    props = gprop_volume(solid)
    cog = props.CentreOfMass()
    cog = np.array([cog.X(), cog.Y(), cog.Z()], dtype=float)
    volume = float(props.Mass())
    
    return cog, volume


def inertia_tensor(solid):
    """
    Returns 3x3 inertia tensor I from GProp
    """
    props = gprop_volume(solid)
    M = props.MatrixOfInertia()
    I = np.array([[M.Value(r, c) for c in range(1, 4)]
                      for r in range(1, 4)], dtype=float)
    # force symmetry
    return 0.5 * (I + I.T)


def principal_axes(I):
    """
    Returns principal inertia axes from inertia tensor

    Sorted by ascending eigenvalue:
        v0: smallest moment (typically the long / rotation axis)
        v2" largest  moment (typically the thin axis)
    """
    w, v  = np.linalg.eigh(I)
    order = np.argsort(w)
    w, v  = w[order], v[:, order]
    axes  = [v[:, k] / np.linalg.norm(v[:, k]) for k in range(3)]
    
    return axes, w


def _occ(sa, sb):
    dss = BRepExtrema_DistShapeShape(sa, sb)
    dss.Perform()
    return float(dss.Value()) if dss.IsDone() else None
