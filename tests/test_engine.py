"""Basic smoke tests for pitchcal."""

from pitchcal import TemporalCalibration
from pitchcal.engine import CalibPoint, _cluster_points, _build_cluster


def test_pano_single_cluster():
    """Pano mode: all points from one frame → single homography."""
    points = [
        CalibPoint(960, 540, 52.5, 34.0, 100, 3.3, "Center"),
        CalibPoint(480, 540, 26.25, 34.0, 101, 3.4, "B"),
        CalibPoint(960, 270, 52.5, 17.0, 102, 3.5, "C"),
        CalibPoint(480, 270, 26.25, 17.0, 103, 3.5, "D"),
    ]
    clusters = _cluster_points(points, gap_threshold=5.0)
    assert len(clusters) == 1
    assert clusters[0].is_valid


def test_mapping_center_spot():
    """Center spot at pixel (960, 540) should map to pitch (52.5, 34.0)."""
    points = [
        CalibPoint(960, 540, 52.5, 34.0, 100, 3.3, "A"),
        CalibPoint(480, 540, 26.25, 34.0, 101, 3.4, "B"),
        CalibPoint(960, 270, 52.5, 17.0, 102, 3.5, "C"),
        CalibPoint(480, 270, 26.25, 17.0, 103, 3.5, "D"),
    ]
    clusters = _cluster_points(points, gap_threshold=5.0)
    engine = TemporalCalibration(clusters, "veo")

    result = engine.map_to_pitch(960, 540, 3.4)
    assert result is not None
    x, y = result
    assert abs(x - 52.5) < 0.01
    assert abs(y - 34.0) < 0.01


def test_veo_multi_cluster_interpolation():
    """VEO mode: two temporal clusters, interpolate between them."""
    points_cluster_a = [
        CalibPoint(960, 540, 52.5, 34.0, 100, 3.3, "A"),
        CalibPoint(480, 540, 26.25, 34.0, 101, 3.4, "B"),
        CalibPoint(960, 270, 52.5, 17.0, 102, 3.5, "C"),
        CalibPoint(480, 270, 26.25, 17.0, 103, 3.5, "D"),
    ]
    points_cluster_b = [
        CalibPoint(200, 400, 11.0, 34.0, 1800, 60.0, "E"),
        CalibPoint(100, 200, 0.0, 0.0, 1801, 60.03, "F"),
        CalibPoint(100, 600, 0.0, 68.0, 1802, 60.06, "G"),
        CalibPoint(300, 400, 16.5, 34.0, 1803, 60.1, "H"),
    ]
    all_points = points_cluster_a + points_cluster_b
    clusters = _cluster_points(all_points, gap_threshold=5.0)
    assert len(clusters) == 2

    engine = TemporalCalibration(clusters, "veo")
    # homography at middle timestamp should be defined
    H = engine.get_homography(30.0)
    assert H is not None
    assert H.shape == (3, 3)
