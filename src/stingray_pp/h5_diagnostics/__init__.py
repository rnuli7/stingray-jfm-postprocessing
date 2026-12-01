"""HDF5 diagnostics for the frequency-modulation instability."""

from .calculus import compute_mac_fields, lambda2_from_gradients
from .grid import Grid, make_grid, read_grid_in
from .io import FrameInfo, IndexBox, discover_frames, inspect_frame

__all__ = [
    "FrameInfo",
    "Grid",
    "IndexBox",
    "compute_mac_fields",
    "discover_frames",
    "inspect_frame",
    "lambda2_from_gradients",
    "make_grid",
    "read_grid_in",
]
