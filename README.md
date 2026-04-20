# pitchcal

Temporal field calibration engine for moving-camera football footage.

Computes per-cluster homographies from calibration points spread across
multiple frames, then interpolates between clusters for accurate per-frame
image-to-pitch coordinate mapping  even when the camera pans during the match.

Developed in-house at [Smart Runners](https://smartrunners.ai).

## Why this exists

Standard camera-to-pitch mapping assumes the camera does not move much.
In real football footage  especially on VEO-style cameras that follow the
ball  the camera moves constantly. A single homography computed from one
frame breaks the moment the camera pans ten meters to the left.

`pitchcal` treats calibration as a time-indexed problem:

- User marks pitch landmarks across multiple frames (1-2 per frame is fine)
- Engine groups points into temporal clusters by timestamp proximity
- Computes a separate homography per cluster via RANSAC
- For any arbitrary frame timestamp, interpolates between nearest clusters

## Install

```bash
pip install pitchcal
```

## Usage

```python
from pitchcal import TemporalCalibration

# from a JSON file produced by your calibration UI
engine = TemporalCalibration.from_json("calibration.json")

# map an image pixel to pitch coordinates at a specific timestamp
pitch_xy = engine.map_to_pitch(img_x=960, img_y=540, timestamp=3.4)
# → (52.5, 34.0)  # meters on 105×68 pitch

# or get the raw homography matrix
H = engine.get_homography(timestamp=3.4)  # 3×3 numpy array
```

## JSON input format

```json
{
  "mode": "veo",
  "fps": 30.0,
  "points": [
    {
      "img_x": 960, "img_y": 540,
      "pitch_x": 52.5, "pitch_y": 34.0,
      "frame_id": 100, "timestamp": 3.3,
      "label": "Center spot"
    },
    ...
  ]
}
```

## Modes

- **`veo`**  VEO / broadcast / moving camera. Points accumulated across
  many frames. Engine builds temporal clusters and interpolates.
- **`pano`**  Fixed panoramic or tactical camera. All points from one frame
  → single global homography.

## How the clustering works

Points are grouped by timestamp  any two consecutive points within
`gap_threshold` seconds (default: 5.0s) belong to the same cluster. Each
cluster must contain at least 4 unique pitch locations for a homography to
be computed.

For frames between two calibrated clusters, `get_homography(t)` interpolates
the nine matrix elements linearly, then renormalizes by dividing by `H[2,2]`.

## Limitations

- Assumes a pinhole camera model  does not correct for lens distortion
- Linear matrix interpolation (not Lie-group / rotation-aware)
- No Kalman smoothing across clusters

These are conscious trade-offs. See the source code comments for details.

## License

See `LICENSE`.
