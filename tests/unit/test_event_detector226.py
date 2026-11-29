"""Verify the native event detector's box transform and polarity raster."""

import numpy as np
import torch

from operational.event_detector226.data import raster
from operational.event_detector226.train import decode, targets


def test_asymmetric_box_round_trip_and_mirror() -> None:
    boxes = np.array([[[51, 63, 216, 279]]], np.float32)
    for mirror, expected in ((False, boxes[0, 0]), (True, [1063, 63, 1228, 279])):
        encoded = torch.from_numpy(targets(boxes, mirror))
        encoded[:, 0] = 20 * encoded[:, 0] - 10
        highest = decode(encoded)[0][0]
        np.testing.assert_allclose(highest[:4], expected, atol=1e-4)


def test_raster_tracks_native_coordinates_and_polarities() -> None:
    image = raster(
        dict(x=np.array([0, 1279, 1279]), y=np.array([0, 719, 719]), p=np.array([-1, 1, 1]))
    )
    assert image.shape == (2, 180, 320)
    assert np.count_nonzero(image) == 2
    assert image[1, -1, -1] > image[0, 0, 0] > 0


def test_scalar_tracker_reproduces_assignments() -> None:
    from e_jepa_ttc.detection.causal_tracker import DetectionObservation
    from operational.detector.track_followup.tracker import PersistentCausalTracker
    from operational.event_detector226.fast_tracker import ScalarCostTracker

    rng = np.random.default_rng(266)
    trackers = PersistentCausalTracker(), ScalarCostTracker()
    centers = rng.uniform(20, 900, (32, 2))
    sizes = rng.uniform(15, 150, (32, 2))
    for i in range(24):
        centers += rng.normal(0, 6, centers.shape)
        frame = [
            DetectionObservation(str(j), "object", 0.5, tuple([*c, *(c + s)]))
            for j, (c, s) in enumerate(zip(centers, sizes, strict=True))
            if rng.random() > 0.10
        ]
        base, fast = (t.update(i * 100000, frame) for t in trackers)
        for a, b in zip(base.assignments, fast.assignments, strict=True):
            assert a.track.object_id == b.track.object_id
            assert a.phase_admissible == b.phase_admissible
            if a.association_cost is None:
                assert b.association_cost is None
            else:
                np.testing.assert_allclose(
                    a.association_cost, b.association_cost, rtol=0, atol=1e-12
                )


def test_batched_features_cover_partial_and_truncated_histories() -> None:
    from operational.event_detector226.batch_geometry import batch_geometry
    from operational.phase_geometry import geometry as geo

    rng = np.random.default_rng(227)
    histories = []
    reference = []
    now = 1000000
    for size in [1, 2, 3, 4, 6, 7]:
        times = np.sort(
            rng.choice(np.arange(now - 600000, now + 1, 100000), size=size, replace=False)
        )
        xy = rng.uniform(0, 100, (size, 2))
        boxes = np.column_stack([xy, xy + rng.uniform(20, 130, (size, 2))])
        boxes[-1, 0] = 0
        histories.append(list(zip(times, boxes, strict=True)))
        feat = geo.window_features(times, boxes, now)
        reference.append([feat[k] for k in geo.RAW_FIELDS])
    inputs, anchor = batch_geometry(histories, now)
    np.testing.assert_allclose(
        inputs, geo.learned_inputs(np.array(reference)), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        anchor,
        np.clip(
            np.array(reference)[:, geo.RAW_FIELDS.index("phi_area")],
            -geo.LEARNED_PHASE_CLIP,
            geo.LEARNED_PHASE_CLIP,
        ),
        rtol=1e-6,
        atol=1e-6,
    )


def test_graph_decoder_reproduces_training_proposals() -> None:
    from operational.event_detector226.cuda_graph import proposal_tensor

    pred = torch.randn(3, 5, 45, 80, generator=torch.Generator().manual_seed(55))
    np.testing.assert_array_equal(proposal_tensor(pred).numpy(), np.array(decode(pred)))


def test_hybrid_adds_at_most_eight_event_proposals() -> None:
    from operational.event_detector226.evaluate import _hybrid_rows

    mono = [({"score": 0.9}, (0.0, 0.0, 10.0, 10.0))]
    event = [[20.0 * i, 20.0, 20.0 * i + 5.0, 25.0, 0.8] for i in range(20)]
    selected = _hybrid_rows(mono, event)
    assert len(selected) == 9
    assert selected[0] == [0.0, 0.0, 10.0, 10.0, 0.9]
