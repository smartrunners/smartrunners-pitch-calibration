"""Basic pitchcal usage example."""

from pitchcal import TemporalCalibration, CalibPoint


def main():
    # Normally loaded from a JSON file produced by your calibration UI:
    #   engine = TemporalCalibration.from_json("calibration.json")
    #
    # Here we build it manually:
    points = [
        # Cluster 1: around t=3s (camera showing center area)
        CalibPoint(img_x=960, img_y=540, pitch_x=52.5, pitch_y=34.0,
                   frame_id=100, timestamp=3.3, label="Center spot"),
        CalibPoint(img_x=480, img_y=540, pitch_x=26.25, pitch_y=34.0,
                   frame_id=101, timestamp=3.4, label="Left-center"),
        CalibPoint(img_x=960, img_y=270, pitch_x=52.5, pitch_y=17.0,
                   frame_id=102, timestamp=3.5, label="Center top"),
        CalibPoint(img_x=480, img_y=270, pitch_x=26.25, pitch_y=17.0,
                   frame_id=103, timestamp=3.5, label="Top-left half"),

        # Cluster 2: around t=60s (camera panned left)
        CalibPoint(img_x=200, img_y=400, pitch_x=11.0, pitch_y=34.0,
                   frame_id=1800, timestamp=60.0, label="Left penalty"),
        CalibPoint(img_x=100, img_y=200, pitch_x=0.0, pitch_y=0.0,
                   frame_id=1801, timestamp=60.03, label="Top-left corner"),
        CalibPoint(img_x=100, img_y=600, pitch_x=0.0, pitch_y=68.0,
                   frame_id=1802, timestamp=60.06, label="Bottom-left corner"),
        CalibPoint(img_x=300, img_y=400, pitch_x=16.5, pitch_y=34.0,
                   frame_id=1803, timestamp=60.1, label="Left box center"),
    ]

    # Build the engine manually with clusters
    from pitchcal.engine import _cluster_points
    clusters = _cluster_points(points, gap_threshold=5.0)
    engine = TemporalCalibration(clusters, mode="veo")

    print(f"Engine: {engine.cluster_count} clusters, "
          f"{engine.total_points} points, valid={engine.is_valid}")

    # Map image points at different timestamps
    for t in [3.4, 15.0, 30.0, 45.0, 60.0]:
        xy = engine.map_to_pitch(960, 540, t)
        print(f"  t={t:5.1f}s → pitch={xy}")


if __name__ == "__main__":
    main()
