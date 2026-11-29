# Persistent Causal Tracker Follow-up Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate a frozen, causal center/scale motion tracker on the existing learned-detector proposals without changing spatial localization.

**Architecture:** A focused tracker module owns prediction and Hungarian association. A separate replay runner reconstructs the already sealed boxes, applies the new tracker, seals label-free TTC predictions, and only then scores against the original tracker on identical observations.

**Tech Stack:** Python 3.11, NumPy, SciPy Hungarian assignment, Pytest.

**Spec:** `docs/sota_20261121/detector/track_followup/DESIGN.md`

## Global Constraints

- Reuse the 192 frozen inference records and exact top-32 projection; never run the detector again.
- Never open the eight reserved sequences.
- No GT may select, tune, propagate, or associate boxes.
- Freeze and seal code/config/protocol before loading references.
- No Git writes.

## Review Focus

- Lost tracks must be eligible for causal reattachment until TTL and close immediately after it.
- Timestamp rollback or gaps over 150 ms must fail closed.
- Class mismatch and pairs outside both spatial gates must never associate.
- Every current detection appears exactly once; no predicted-only box may enter output.
- Reordering detections must not change the geometric assignment.

---

### Task 1: Persistent tracker

**Files:**
- Create: `operational/detector/track_followup/tracker.py`
- Test: `tests/unit/test_detector_track_followup.py`

**Interfaces:**
- Consumes: `DetectionObservation` and tracker lifecycle types from the production tracker.
- Produces: `PersistentCausalTracker.update(timestamp_us, detections) -> TrackerUpdate`.

- [ ] Write tests for constant-velocity crossing, lost-track reattachment, class/gate rejection,
  timestamp gaps, one-output-per-detection, and detection-order invariance.
- [ ] Run the focused test and confirm failure because the module does not exist.
- [ ] Implement the frozen state, cost, gates, lifecycle, and Hungarian assignment.
- [ ] Run the focused tests and existing causal tracker tests until green.

### Task 2: Label-free replay and scientific seal

**Files:**
- Create: `operational/detector/track_followup/run.py`
- Extend test: `tests/unit/test_detector_track_followup.py`

**Interfaces:**
- Consumes: existing `tokens.json`, `inference.json`, event streams, TTC checkpoints and calendar.
- Produces: `predictions.json`, `seal.json`, and a verifier that runs before reference loading.

- [ ] Write failing tests that protocol/code/config mutation rejects the seal before the supplied
  reference loader is called, and that replay preserves exact box multisets.
- [ ] Implement deterministic replay, per-sequence receipts, global seal and pre-label verifier.
- [ ] Run focused tests and confirm green.

### Task 3: Paired scoring and report

**Files:**
- Modify: `operational/detector/track_followup/run.py`
- Create: `docs/sota_20261121/detector/track_followup/PROTOCOL.md`
- Generate: `docs/sota_20261121/detector/track_followup/RESULTS.json`
- Generate: `docs/sota_20261121/detector/track_followup/REPORT.md`

**Interfaces:**
- Consumes: sealed follow-up and original learned-control predictions, references after verification.
- Produces: whole-population metrics, common/new support MAE, paired sequence bootstrap and success gates.

- [ ] Write failing scorer tests for exact localization equality, support partitioning and paired
  sequence bootstrap.
- [ ] Implement scoring and report generation.
- [ ] Execute label-free replay, verify the seal, then score once.
- [ ] Run focused detector tests, Ruff, Pyright and `git diff --check`.
