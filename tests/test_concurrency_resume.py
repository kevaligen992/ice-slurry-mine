"""Unit tests for multi-shift concurrency isolation, restart-resume decay, and O(1) rollups."""

from __future__ import annotations

from dataclasses import asdict
import os
import tempfile
import threading
import unittest

from ice_slurry_mine.chill_parity_check import generate_shift_readings
from ice_slurry_mine.cooling_ckpt_repo import BatchCommitCommand, CoolingCheckpointRepo, EpochConflictError
from ice_slurry_mine.drift_tunnel_sum.service import fold_tunnel_rollups
from ice_slurry_mine.pipeline import CoolingAlignmentPipeline


def _payload(readings, policy, shift_id, batch_key, expected_epoch):
    return {
        "shift_id": shift_id,
        "batch_key": batch_key,
        "expected_epoch": expected_epoch,
        "microbatch_size": 2,
        "window_start_ts": policy.window_start_ts,
        "window_cutoff_ts": policy.window_cutoff_ts,
        "readings": [asdict(r) for r in readings],
    }


class TestConcurrencyAndResume(unittest.TestCase):
    def test_repository_commits_from_many_threads_are_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = CoolingCheckpointRepo(os.path.join(tmp, "concurrent.sqlite3"))
            failures = []
            try:
                def worker(shift: str) -> None:
                    for idx in range(25):
                        try:
                            repo.commit_batch(
                                BatchCommitCommand(
                                    f"{shift}-{idx}", shift, idx, "east", ("r",),
                                    "1.0", (18.0, 1.0, 2.0, -0.8), 1,
                                )
                            )
                        except Exception as exc:  # pragma: no cover - failure capture
                            failures.append(exc)

                threads = [threading.Thread(target=worker, args=(f"S{i}",)) for i in range(5)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                self.assertEqual(failures, [])
                for idx in range(5):
                    epochs = repo.list_epochs(f"S{idx}")
                    self.assertEqual([e.calibration_epoch for e in epochs], list(range(1, 26)))
                    self.assertEqual(epochs[-1].active_segment_count, 25)
            finally:
                repo.close()

    def test_competing_writers_same_shift_keep_single_owner_per_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = CoolingCheckpointRepo(os.path.join(tmp, "race.sqlite3"))
            wins = []
            losses = []
            try:
                def attempt(idx: int) -> None:
                    try:
                        repo.commit_batch(
                            BatchCommitCommand(
                                f"k{idx}", "SHARED", 0, "east", ("r",),
                                "1.0", (18.0, 1.0, 2.0, -0.8), 1,
                            )
                        )
                        wins.append(idx)
                    except EpochConflictError:
                        losses.append(idx)

                threads = [threading.Thread(target=attempt, args=(i,)) for i in range(16)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                self.assertEqual(len(wins), 1)
                self.assertEqual(len(losses), 15)
                head = repo.active_head("SHARED")
                self.assertEqual(head.calibration_epoch, 1)
                self.assertEqual(head.active_segment_count, 1)
            finally:
                repo.close()

    def test_parallel_multishift_pipeline_commits_without_interleaving(self) -> None:
        readings, policy = generate_shift_readings(count=24, seed=4242)
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = CoolingAlignmentPipeline(os.path.join(tmp, "levels.sqlite3"))
            failures = []
            try:
                def worker(level: int) -> None:
                    for idx in range(6):
                        try:
                            pipeline.commit_shift_payload(
                                _payload(
                                    readings[(idx * 3) % 18 : (idx * 3) % 18 + 3],
                                    policy,
                                    f"level-{level}",
                                    f"level-{level}-b{idx}",
                                    idx,
                                )
                            )
                        except Exception as exc:  # pragma: no cover - failure capture
                            failures.append(exc)

                threads = [threading.Thread(target=worker, args=(lvl,)) for lvl in (950, 1040, 1120, 1200)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                self.assertEqual(failures, [])
                for lvl in (950, 1040, 1120, 1200):
                    epochs = pipeline.list_epochs(f"level-{lvl}")
                    self.assertEqual([e["calibration_epoch"] for e in epochs], [1, 2, 3, 4, 5, 6])
                    self.assertEqual(epochs[-1]["active_segment_count"], 18)
            finally:
                pipeline.close()

    def test_restart_resumes_weights_totals_and_decay_cursor(self) -> None:
        readings, policy = generate_shift_readings(count=18, seed=8)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "resume.sqlite3")
            first = CoolingAlignmentPipeline(db_path)
            try:
                for idx in range(4):
                    first.commit_shift_payload(
                        _payload(readings[idx * 3 : idx * 3 + 3], policy, policy.shift_id, f"b{idx}", idx)
                    )
                pre = first.list_epochs(policy.shift_id)[-1]
            finally:
                first.close()

            second = CoolingAlignmentPipeline(db_path)
            try:
                resumed = second.commit_shift_payload(
                    _payload(readings[12:15], policy, policy.shift_id, "b4", 4)
                )["step"]
            finally:
                second.close()

            fresh = CoolingAlignmentPipeline(":memory:")
            try:
                reference = None
                for idx in range(5):
                    reference = fresh.commit_shift_payload(
                        _payload(readings[idx * 3 : idx * 3 + 3], policy, policy.shift_id, f"b{idx}", idx)
                    )["step"]
            finally:
                fresh.close()

        self.assertEqual(resumed["weights_before"], pre["model_weights"])
        self.assertEqual(resumed["weights_after"], reference["weights_after"])
        self.assertEqual(resumed["step_index"], reference["step_index"])
        self.assertEqual(resumed["effective_lr"], reference["effective_lr"])

    def test_empty_batches_do_not_consume_decay_step(self) -> None:
        readings, policy = generate_shift_readings(count=9, seed=17)
        pipeline = CoolingAlignmentPipeline(":memory:")
        try:
            step_a = pipeline.commit_shift_payload(
                _payload(readings[:3], policy, policy.shift_id, "a", 0)
            )["step"]
            step_empty = pipeline.commit_shift_payload(
                _payload([], policy, policy.shift_id, "empty", 1)
            )["step"]
            step_c = pipeline.commit_shift_payload(
                _payload(readings[3:6], policy, policy.shift_id, "c", 2)
            )["step"]
        finally:
            pipeline.close()
        self.assertEqual(step_empty["step_index"], step_a["step_index"])
        self.assertEqual(step_empty["weights_after"], step_a["weights_after"])
        self.assertEqual(step_c["step_index"], step_a["step_index"] + 1)

    def test_incremental_rollup_matches_exact_refold_after_retraction_and_rollback(self) -> None:
        readings, policy = generate_shift_readings(count=30, seed=11)
        pipeline = CoolingAlignmentPipeline(":memory:")
        try:
            for idx in range(8):
                pipeline.commit_shift_payload(
                    _payload(readings[idx * 3 : idx * 3 + 3], policy, "S-roll", f"r{idx}", idx)
                )
            pipeline.retract_batch("r2")
            pipeline.retract_batch("r5")
            rb = pipeline.rollback_shift("S-roll", target_epoch=4)
            self.assertEqual(rb["rollback"]["invalidated_batches"], 3)

            head = pipeline._repo.active_head("S-roll")
            ref = fold_tunnel_rollups("S-roll", pipeline._repo.active_contributions("S-roll"))
            self.assertEqual(head.total_heat_loss_dec, ref.total_heat_loss_dec)
            self.assertEqual(head.active_segment_count, ref.active_count)
            self.assertEqual(head.applied_steps, 4)
        finally:
            pipeline.close()

    def test_failed_commit_does_not_mutate_live_runtime_state(self) -> None:
        readings, policy = generate_shift_readings(count=6, seed=5)
        pipeline = CoolingAlignmentPipeline(":memory:")
        try:
            first = pipeline.commit_shift_payload(
                _payload(readings[:3], policy, policy.shift_id, "ok-1", 0)
            )
            before = pipeline._bundles[policy.shift_id].accumulator.weights
            with self.assertRaises(EpochConflictError):
                pipeline.commit_shift_payload(
                    _payload(readings[3:], policy, policy.shift_id, "stale", 0)
                )
            after_bundle = pipeline._bundles[policy.shift_id].accumulator
            self.assertEqual(after_bundle.weights, first["step"]["weights_after"])
            self.assertEqual(after_bundle.weights, before)
            self.assertEqual(after_bundle.calibration_epoch, 1)
        finally:
            pipeline.close()

    def test_stale_epoch_after_restart_raises_epoch_conflict(self) -> None:
        readings, policy = generate_shift_readings(count=6, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "stale.sqlite3")
            first = CoolingAlignmentPipeline(db_path)
            try:
                first.commit_shift_payload(_payload(readings[:3], policy, policy.shift_id, "s1", 0))
            finally:
                first.close()

            second = CoolingAlignmentPipeline(db_path)
            try:
                with self.assertRaises(EpochConflictError):
                    second.commit_shift_payload(
                        _payload(readings[3:], policy, policy.shift_id, "s-stale", 0)
                    )
                # Live runtime must still be usable at the committed head.
                resumed = second.commit_shift_payload(
                    _payload(readings[3:], policy, policy.shift_id, "s2", 1)
                )
                self.assertEqual(resumed["receipt"]["calibration_epoch"], 2)
                self.assertEqual(resumed["step"]["step_index"], 2)
            finally:
                second.close()

    def test_guard_holds_survive_restart_and_next_commit(self) -> None:
        from ice_slurry_mine.shaft_pipe_frames import PipeSegmentReading

        readings, policy = generate_shift_readings(count=4, seed=3)
        plug = PipeSegmentReading(
            "plug-1", 1120, "south-face", "seg-plug", policy.window_start_ts + 60.0,
            0.52, 48.0, 4.1, 460.0, 42.5,
        )
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "guard.sqlite3")
            first = CoolingAlignmentPipeline(db_path)
            try:
                out = first.commit_shift_payload(
                    _payload(list(readings[:2]) + [plug], policy, "G", "g1", 0)
                )
                self.assertEqual(
                    [h["reading_id"] for h in out["quarantined_holds"]], ["plug-1"]
                )
            finally:
                first.close()

            second = CoolingAlignmentPipeline(db_path)
            try:
                bundle = second._ensure_bundle("G")
                self.assertEqual([h.reading_id for h in bundle.guard.active_holds], ["plug-1"])
                second.commit_shift_payload(_payload(readings[2:], policy, "G", "g2", 1))
                self.assertEqual([h.reading_id for h in second._bundles["G"].guard.active_holds], ["plug-1"])
            finally:
                second.close()


if __name__ == "__main__":
    unittest.main()
