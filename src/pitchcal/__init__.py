"""pitchcal  temporal field calibration engine.

Computes per-cluster homographies from calibration points spread across
multiple frames. Supports VEO (moving camera) and panoramic (fixed camera)
modes, with linear interpolation between clusters for per-frame homography.

Developed in-house by Smart Runners.
"""

from pitchcal.engine import (
    TemporalCalibration,
    CalibPoint,
    HomographyCluster,
    PITCH_W,
    PITCH_H,
)

__version__ = "0.1.0"
__all__ = [
    "TemporalCalibration",
    "CalibPoint",
    "HomographyCluster",
    "PITCH_W",
    "PITCH_H",
]
