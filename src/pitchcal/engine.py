"""Temporal homography interpolation from multi-frame calibration data.

Supports two camera modes:

VEO/Narrow: Points accumulated across many frames (1-2 per frame).
  Groups points by temporal proximity → computes per-cluster homography.
  For any timestamp, interpolates between nearest cluster homographies.

Pano/Wide: All points from a single frame → single global homography.

Usage:
    engine = TemporalCalibration.from_json("calibration.json")
    pitch_xy = engine.map_to_pitch(img_x, img_y, timestamp)
    H = engine.get_homography(timestamp)
"""

from __future__ import annotations

import cv2
import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# standard pitch dimensions
PITCH_W = 105.0
PITCH_H = 68.0


@dataclass
class CalibPoint:
    img_x: float
    img_y: float
    pitch_x: float
    pitch_y: float
    frame_id: int
    timestamp: float
    label: str = ""


@dataclass
class HomographyCluster:
    """A group of calibration points from nearby timestamps → one homography."""
    t_start: float
    t_end: float
    t_center: float
    points: list[CalibPoint]
    H: Optional[np.ndarray] = None  # 3×3 homography matrix

    @property
    def is_valid(self) -> bool:
        return self.H is not None


class TemporalCalibration:
    """Temporal homography engine.

    For VEO mode: builds time-clustered homographies and interpolates.
    For Pano mode: single global homography from all points.
    """

    def __init__(
        self,
        clusters: list[HomographyCluster],
        mode: str = "veo",
    ) -> None:
        self._clusters = sorted(clusters, key=lambda c: c.t_center)
        self._mode = mode

    @classmethod
    def from_json(cls, path: str) -> TemporalCalibration:
        """Load calibration from JSON file produced by VerioApp."""
        with open(path) as f:
            data = json.load(f)

        mode = data.get("mode", "veo")
        points = []
        for p in data.get("points", []):
            points.append(CalibPoint(
                img_x=p["img_x"], img_y=p["img_y"],
                pitch_x=p["pitch_x"], pitch_y=p["pitch_y"],
                frame_id=p.get("frame_id", 0),
                timestamp=p.get("timestamp", 0),
                label=p.get("label", ""),
            ))

        if not points:
            return cls([], mode)

        if mode == "pano":
            # single cluster from all points
            cluster = _build_cluster(points, 0, max(p.timestamp for p in points))
            return cls([cluster] if cluster.is_valid else [], mode)
        else:
            # VEO: group by temporal proximity
            clusters = _cluster_points(points, gap_threshold=5.0)
            return cls(clusters, mode)

    @classmethod
    def from_dict(cls, data: dict) -> TemporalCalibration:
        """Load from dict (e.g. from API request body)."""
        # write to temp, reuse from_json logic
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
        json.dump(data, tmp)
        tmp.close()
        try:
            return cls.from_json(tmp.name)
        finally:
            os.unlink(tmp.name)

    def get_homography(self, timestamp: float) -> Optional[np.ndarray]:
        """Get the best homography matrix for a given timestamp.

        For Pano: returns the single global homography.
        For VEO: interpolates between nearest clusters.
        """
        if not self._clusters:
            return None

        if len(self._clusters) == 1:
            return self._clusters[0].H

        # find the two nearest clusters
        before = None
        after = None
        for c in self._clusters:
            if c.t_center <= timestamp:
                before = c
            if c.t_center >= timestamp and after is None:
                after = c

        if before is None:
            return after.H if after else None
        if after is None or before is after:
            return before.H

        # interpolate: weighted blend based on timestamp distance
        dt = after.t_center - before.t_center
        if dt < 0.01:
            return before.H

        t = (timestamp - before.t_center) / dt  # 0-1

        if before.H is not None and after.H is not None:
            # linear interpolation of homography matrices
            # (works well for small camera movements)
            H = (1 - t) * before.H + t * after.H
            # re-normalize
            if abs(H[2, 2]) > 1e-10:
                H = H / H[2, 2]
            return H

        return before.H if before.H is not None else after.H

    def map_to_pitch(
        self, img_x: float, img_y: float, timestamp: float,
    ) -> Optional[tuple[float, float]]:
        """Map image pixel coordinates to pitch coordinates (meters)."""
        H = self.get_homography(timestamp)
        if H is None:
            return None

        pt = np.array([img_x, img_y, 1.0], dtype=np.float64)
        mapped = H @ pt
        if abs(mapped[2]) < 1e-10:
            return None

        px = mapped[0] / mapped[2]
        py = mapped[1] / mapped[2]

        # clamp to pitch with margin
        if px < -5 or px > PITCH_W + 5 or py < -5 or py > PITCH_H + 5:
            return None

        return (float(np.clip(px, 0, PITCH_W)), float(np.clip(py, 0, PITCH_H)))

    @property
    def cluster_count(self) -> int:
        return len(self._clusters)

    @property
    def total_points(self) -> int:
        return sum(len(c.points) for c in self._clusters)

    @property
    def is_valid(self) -> bool:
        return any(c.is_valid for c in self._clusters)

    def to_dict(self) -> dict:
        """Serialize for API response."""
        return {
            "mode": self._mode,
            "cluster_count": self.cluster_count,
            "total_points": self.total_points,
            "is_valid": self.is_valid,
            "clusters": [
                {
                    "t_start": c.t_start,
                    "t_end": c.t_end,
                    "t_center": c.t_center,
                    "point_count": len(c.points),
                    "has_homography": c.is_valid,
                }
                for c in self._clusters
            ],
        }


# ── Clustering helpers ─────────────────────────────────────────────

def _cluster_points(
    points: list[CalibPoint],
    gap_threshold: float = 5.0,
) -> list[HomographyCluster]:
    """Group calibration points by temporal proximity.

    Points within `gap_threshold` seconds of each other belong to
    the same cluster (same camera position).
    """
    if not points:
        return []

    sorted_pts = sorted(points, key=lambda p: p.timestamp)
    clusters: list[HomographyCluster] = []
    current_group: list[CalibPoint] = [sorted_pts[0]]

    for i in range(1, len(sorted_pts)):
        if sorted_pts[i].timestamp - sorted_pts[i - 1].timestamp > gap_threshold:
            # gap → close current cluster, start new one
            cluster = _build_cluster(
                current_group,
                current_group[0].timestamp,
                current_group[-1].timestamp,
            )
            if cluster.is_valid:
                clusters.append(cluster)
            current_group = []
        current_group.append(sorted_pts[i])

    # close last cluster
    if current_group:
        cluster = _build_cluster(
            current_group,
            current_group[0].timestamp,
            current_group[-1].timestamp,
        )
        if cluster.is_valid:
            clusters.append(cluster)

    # if individual clusters don't have enough points,
    # try accumulating from neighbors
    if not clusters and len(points) >= 4:
        # fallback: treat all points as one cluster
        cluster = _build_cluster(points, points[0].timestamp, points[-1].timestamp)
        if cluster.is_valid:
            clusters.append(cluster)

    return clusters


def _build_cluster(
    points: list[CalibPoint],
    t_start: float,
    t_end: float,
) -> HomographyCluster:
    """Build a homography cluster from a set of calibration points."""
    # need at least 4 unique pitch locations for homography
    unique_pitch = set()
    for p in points:
        unique_pitch.add((round(p.pitch_x, 1), round(p.pitch_y, 1)))

    H = None
    if len(unique_pitch) >= 4:
        src = np.array([[p.img_x, p.img_y] for p in points], dtype=np.float64)
        dst = np.array([[p.pitch_x, p.pitch_y] for p in points], dtype=np.float64)

        H_raw, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H_raw is not None:
            H = H_raw

    t_center = (t_start + t_end) / 2 if t_end > t_start else t_start

    return HomographyCluster(
        t_start=t_start,
        t_end=t_end,
        t_center=t_center,
        points=list(points),
        H=H,
    )
