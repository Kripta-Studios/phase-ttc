"""Causal global association with center/scale motion and lost-track persistence."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from e_jepa_ttc.detection.causal_tracker import (
    DetectionObservation,
    Square,
    Track,
    TrackAssignment,
    TrackerUpdate,
    TrackState,
    box_iou,
)


class PersistentCausalTracker:
    """Globally associate measured detections to causally predicted track boxes."""

    def __init__(
        self,
        *,
        confirm_hits: int = 2,
        lost_ttl_frames: int = 2,
        max_gap_us: int = 150_000,
        prediction_horizon_steps: int = 2,
        minimum_iou: float = 0.05,
        maximum_center_distance: float = 0.75,
        maximum_cost: float = 0.85,
        iou_weight: float = 0.50,
        center_weight: float = 0.35,
        scale_weight: float = 0.15,
    ) -> None:
        if confirm_hits < 1 or lost_ttl_frames < 0 or max_gap_us < 1:
            raise ValueError("lifecycle thresholds must be valid")
        if prediction_horizon_steps < 1:
            raise ValueError("prediction horizon must be positive")
        if not 0 <= minimum_iou <= 1 or maximum_center_distance <= 0:
            raise ValueError("spatial gates must be valid")
        if not 0 <= maximum_cost <= 1:
            raise ValueError("maximum cost must be in [0,1]")
        if not math.isclose(iou_weight + center_weight + scale_weight, 1.0):
            raise ValueError("association weights must sum to one")
        self.confirm_hits = confirm_hits
        self.lost_ttl_frames = lost_ttl_frames
        self.max_gap_us = max_gap_us
        self.prediction_horizon_steps = prediction_horizon_steps
        self.minimum_iou = minimum_iou
        self.maximum_center_distance = maximum_center_distance
        self.maximum_cost = maximum_cost
        self.iou_weight = iou_weight
        self.center_weight = center_weight
        self.scale_weight = scale_weight
        self._last_timestamp_us: int | None = None
        self._tracks: dict[str, Track] = {}
        self._history: dict[str, list[tuple[int, Square]]] = {}
        self._serial = 0
        self._generation = 0

    @property
    def tracks(self) -> tuple[Track, ...]:
        """Return every lifecycle generation in stable identity order."""
        return tuple(self._tracks[key] for key in sorted(self._tracks))

    def _new_track(self, detection: DetectionObservation, timestamp_us: int) -> Track:
        self._serial += 1
        self._generation += 1
        track = Track(
            track_id=f"persistent_{self._serial:06d}",
            generation=self._generation,
            class_name=detection.class_name,
            state=TrackState.CONFIRMED if self.confirm_hits == 1 else TrackState.TENTATIVE,
            hits=1,
            missed=0,
            first_timestamp_us=timestamp_us,
            last_timestamp_us=timestamp_us,
            event_square=detection.event_square,
            rgb_square=detection.rgb_square,
        )
        self._tracks[track.object_id] = track
        self._history[track.object_id] = [(timestamp_us, detection.event_square)]
        return track

    @staticmethod
    def _state(square: Square) -> np.ndarray:
        width, height = square[2] - square[0], square[3] - square[1]
        return np.asarray(
            [
                (square[0] + square[2]) / 2,
                (square[1] + square[3]) / 2,
                math.log(width),
                math.log(height),
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _square(state: np.ndarray) -> Square:
        width, height = math.exp(float(state[2])), math.exp(float(state[3]))
        return (
            float(state[0] - width / 2),
            float(state[1] - height / 2),
            float(state[0] + width / 2),
            float(state[1] + height / 2),
        )

    def _predict(self, track: Track, timestamp_us: int) -> Square:
        history = self._history[track.object_id]
        if len(history) < 2:
            return history[-1][1]
        (earlier_time, earlier_box), (last_time, last_box) = history[-2:]
        elapsed = last_time - earlier_time
        if elapsed <= 0:
            return last_box
        horizon = min(timestamp_us - last_time, self.prediction_horizon_steps * elapsed)
        velocity = (self._state(last_box) - self._state(earlier_box)) / elapsed
        return self._square(self._state(last_box) + velocity * horizon)

    def _cost(self, predicted: Square, detection: Square) -> float | None:
        overlap = box_iou(predicted, detection)
        predicted_state, detected_state = self._state(predicted), self._state(detection)
        diagonal = math.hypot(predicted[2] - predicted[0], predicted[3] - predicted[1])
        center = float(np.linalg.norm(predicted_state[:2] - detected_state[:2])) / diagonal
        if overlap < self.minimum_iou and center > self.maximum_center_distance:
            return None
        scale = float(np.abs(predicted_state[2:] - detected_state[2:]).mean()) / math.log(2)
        value = (
            self.iou_weight * (1 - overlap)
            + self.center_weight * min(center, 1.0)
            + self.scale_weight * min(scale, 1.0)
        )
        return value if value <= self.maximum_cost else None

    def update(self, timestamp_us: int, detections: list[DetectionObservation]) -> TrackerUpdate:
        """Consume one strictly newer frame and assign every measured detection once."""
        if isinstance(timestamp_us, bool) or not isinstance(timestamp_us, int):
            raise ValueError("timestamp_us must be integer microseconds")
        if self._last_timestamp_us is not None and timestamp_us <= self._last_timestamp_us:
            raise ValueError("tracker timestamps must increase strictly")
        identifiers = [item.detection_id for item in detections]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("detection IDs must be unique within a frame")
        if (
            self._last_timestamp_us is not None
            and timestamp_us - self._last_timestamp_us > self.max_gap_us
        ):
            self._tracks = {
                key: replace(track, state=TrackState.CLOSED)
                if track.state != TrackState.CLOSED
                else track
                for key, track in self._tracks.items()
            }

        candidates = [
            track
            for track in self.tracks
            if track.state in (TrackState.TENTATIVE, TrackState.CONFIRMED, TrackState.LOST)
            and track.missed <= self.lost_ttl_frames
        ]
        costs = np.full((len(candidates), len(detections)), np.inf, dtype=np.float64)
        for track_index, track in enumerate(candidates):
            predicted = self._predict(track, timestamp_us)
            for detection_index, detection in enumerate(detections):
                if track.class_name != detection.class_name:
                    continue
                value = self._cost(predicted, detection.event_square)
                if value is not None:
                    costs[track_index, detection_index] = value

        accepted: dict[int, tuple[int, float]] = {}
        if costs.size and np.isfinite(costs).any():
            safe = np.where(np.isfinite(costs), costs, 1e6)
            rows, columns = linear_sum_assignment(safe)
            for track_index, detection_index in zip(rows.tolist(), columns.tolist(), strict=True):
                if np.isfinite(costs[track_index, detection_index]):
                    accepted[detection_index] = (
                        track_index,
                        float(costs[track_index, detection_index]),
                    )

        matched: set[str] = set()
        assignments = []
        for detection_index, detection in enumerate(detections):
            if detection_index not in accepted:
                track = self._new_track(detection, timestamp_us)
                assignments.append(TrackAssignment(detection, track, "new", None, ""))
                matched.add(track.object_id)
                continue
            track_index, value = accepted[detection_index]
            old = candidates[track_index]
            hits = old.hits + 1
            track = replace(
                old,
                state=TrackState.CONFIRMED if hits >= self.confirm_hits else TrackState.TENTATIVE,
                hits=hits,
                missed=0,
                last_timestamp_us=timestamp_us,
                event_square=detection.event_square,
                rgb_square=detection.rgb_square,
            )
            self._tracks[track.object_id] = track
            history = self._history[track.object_id]
            history.append((timestamp_us, detection.event_square))
            del history[:-2]
            matched.add(track.object_id)
            assignments.append(TrackAssignment(detection, track, "matched", value, ""))

        for key, track in tuple(self._tracks.items()):
            if key in matched or track.state == TrackState.CLOSED:
                continue
            missed = track.missed + 1
            self._tracks[key] = replace(
                track,
                state=TrackState.CLOSED if missed > self.lost_ttl_frames else TrackState.LOST,
                missed=missed,
            )
        self._last_timestamp_us = timestamp_us
        return TrackerUpdate(timestamp_us, tuple(assignments), self.tracks)
