"""Phase 2: instrumentation, evidence persistence and store reliability.

These tests run without a GPU. The one test that needs Triton and CUDA is
skipped with an explicit reason instead of being reported as passing.
"""

from __future__ import annotations

import gc
import json
import sqlite3
import tempfile
import unittest
import uuid
import warnings
from contextlib import closing
from pathlib import Path
from unittest import mock

from fable import store
from fable.benchmark import evidence
from fable.benchmark.harness import (
    BenchmarkResult,
    environment_snapshot,
    summarize_ms,
)
from fable.config import settings
from fable.core import identity
from fable.kernels.triton_ops import TRITON_AVAILABLE

LEGACY_SCHEMA = """
CREATE TABLE experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    kernel TEXT,
    strategy TEXT,
    workload_json TEXT,
    config_json TEXT,
    result_json TEXT,
    correctness_json TEXT,
    environment_json TEXT,
    notes TEXT
)
"""

WORKLOAD = {
    "dims": {"M": 8, "K": 2048, "H": 2048, "N": 1024},
    "dtype": "float32",
    "activation": "gelu",
    "gated": False,
}


class TempDataDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._previous_data_dir = settings.data_dir
        settings.data_dir = Path(self._tmp.name)
        settings.ensure_dirs()
        store.reset_state_for_tests()
        identity.reset_identity_cache()
        environment_snapshot.cache_clear()

    def tearDown(self):
        store.reset_state_for_tests()
        settings.data_dir = self._previous_data_dir
        identity.reset_identity_cache()
        environment_snapshot.cache_clear()
        self._tmp.cleanup()

    def populate_legacy(self, baselines: list[float]) -> None:
        with closing(sqlite3.connect(store.db_path())) as conn:
            conn.execute(LEGACY_SCHEMA)
            for baseline in baselines:
                conn.execute(
                    "INSERT INTO experiments (created_at, kind, kernel, strategy, workload_json, "
                    "config_json, result_json, correctness_json, environment_json, notes) "
                    "VALUES (?, 'optimize', 'fused_mlp', 'grid', ?, '{}', ?, '{}', ?, NULL)",
                    (
                        "2026-11-13T00:00:00+00:00",
                        json.dumps(WORKLOAD),
                        json.dumps({"baseline_median_ms": baseline, "strategies": {}}),
                        json.dumps({"gpu_name": "NVIDIA GeForce RTX 2050"}),
                    ),
                )
            conn.commit()


class TestInstallationIdentity(TempDataDir):
    def test_identity_is_generated_and_persists(self):
        first = identity.installation_identity(refresh=True)
        self.assertEqual(first["source"], "generated")
        uuid.UUID(first["installation_id"])
        self.assertTrue(identity.installation_path().exists())

        second = identity.installation_identity(refresh=True)
        self.assertEqual(second["installation_id"], first["installation_id"])
        self.assertEqual(second["source"], "file")

    def test_invalid_file_is_preserved_and_replaced(self):
        path = identity.installation_path()
        path.write_text("{ this is not json", encoding="utf-8")
        result = identity.installation_identity(refresh=True)
        self.assertIsNotNone(result["installation_id"])
        uuid.UUID(result["installation_id"])
        self.assertIn("preserved_as", result)
        self.assertTrue(Path(result["preserved_as"]).exists())
        self.assertIn("unreadable", result["reason"])


class TestEnvironmentSnapshot(TempDataDir):
    def test_snapshot_carries_identity_and_fingerprint(self):
        snapshot = environment_snapshot()
        self.assertEqual(snapshot["schema"], "fable.benchmark.environment/1")
        self.assertEqual(snapshot["revision"], 3)
        self.assertIn("fable_version", snapshot)
        self.assertEqual(snapshot["installation_id"], identity.installation_identity()["installation_id"])
        self.assertIn("gpu_multiprocessor_count", snapshot)
        self.assertIn("gpu_architecture", snapshot)
        fingerprint = snapshot["hardware_fingerprint"]
        if fingerprint is None:
            self.assertIn("gpu_name", snapshot["hardware_fingerprint_inputs"])
        else:
            self.assertEqual(len(fingerprint), 64)

    def test_fingerprint_ignores_installation_identity(self):
        base = {
            "gpu_name": "NVIDIA GeForce RTX 2050",
            "gpu_vendor": "NVIDIA",
            "compute_capability": "8.6",
            "gpu_multiprocessor_count": 16,
            "gpu_total_memory_bytes": 4_294_443_008,
            "installation_id": "one",
        }
        other_installation = dict(base, installation_id="two")
        self.assertEqual(
            identity.hardware_fingerprint(base)["hash"],
            identity.hardware_fingerprint(other_installation)["hash"],
        )
        other_gpu = dict(base, gpu_name="NVIDIA H100")
        self.assertNotEqual(
            identity.hardware_fingerprint(base)["hash"],
            identity.hardware_fingerprint(other_gpu)["hash"],
        )

    def test_fingerprint_reports_absence_instead_of_inventing_one(self):
        result = identity.hardware_fingerprint({"installation_id": "x"})
        self.assertIsNone(result["hash"])
        self.assertIn("reason", result)


class TestTimingRecords(unittest.TestCase):
    def _bench(self) -> BenchmarkResult:
        samples = [1.0, 1.2, 0.9, 1.1, 1.3]
        return BenchmarkResult(
            label="fused",
            device="cpu",
            stats=summarize_ms(samples),
            warmup=2,
            reps=5,
            notes=["CPU execution timed with time.perf_counter; no GPU timing is implied."],
        )

    def test_percentiles_are_recorded_and_ordered(self):
        stats = summarize_ms([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertLessEqual(stats["p10_ms"], stats["median_ms"])
        self.assertLessEqual(stats["median_ms"], stats["p90_ms"])
        self.assertLessEqual(stats["p90_ms"], stats["p95_ms"])

    def test_first_call_is_not_labelled_compile_only(self):
        record = evidence.first_call_timing(250.0)
        self.assertEqual(record["first_call_ms"], 250.0)
        self.assertIn("triton_compilation", record["includes"])
        self.assertIsNone(record["compile_only_ms"])
        self.assertIsNone(record["launch_overhead_ms"])

    def test_steady_state_keeps_raw_samples_and_marks_cache_unknown(self):
        record = evidence.steady_state_timing(self._bench())
        self.assertEqual(record["tool"], "wall_clock")
        self.assertEqual(record["samples_n"], 5)
        self.assertEqual(len(record["samples_ms"]), 5)
        self.assertEqual(record["cache_state"], "unknown")
        self.assertIn("warm-up", record["cache_state_reason"])

    def test_geometry_is_derived_and_traceable(self):
        geometry = evidence.mlp_launch_geometry(
            {"M": 8, "N": 1024}, {"BLOCK_M": 16, "BLOCK_N": 256}, 16
        )
        self.assertTrue(geometry["available"])
        self.assertEqual(geometry["grid"], [1, 4])
        self.assertEqual(geometry["programs"], 4)
        self.assertEqual(geometry["n_tiles"], 4)
        self.assertAlmostEqual(geometry["programs_per_sm"], 0.25)
        self.assertIn("ceil(8/16) x ceil(1024/256) = 1 x 4", geometry["derivation"])

    def test_geometry_reports_missing_configuration(self):
        geometry = evidence.mlp_launch_geometry({"M": 8, "N": 1024}, None, 16)
        self.assertFalse(geometry["available"])
        self.assertIn("configuration", geometry["reason"])

    def test_geometry_reports_missing_sm_count(self):
        geometry = evidence.mlp_launch_geometry(
            {"M": 8, "N": 1024}, {"BLOCK_M": 16, "BLOCK_N": 256}, None
        )
        self.assertTrue(geometry["available"])
        self.assertIsNone(geometry["programs_per_sm"])
        self.assertIn("multiprocessor", geometry["programs_per_sm_reason"])

    def test_kernel_snapshot_is_honest_without_triton(self):
        if TRITON_AVAILABLE:
            self.skipTest("This asserts the no-Triton behaviour.")
        record = evidence.kernel_snapshot("fused_mlp")
        self.assertFalse(record["source_available"])
        self.assertIsNone(record["metadata"])
        self.assertEqual(record["config_correspondence"], "unverified")
        self.assertIn("reason", record)


class TestStrategyEvidenceIsolation(unittest.TestCase):
    def _payload(self, strategy: str, path: str, kernel: str, config: dict) -> dict:
        bench = BenchmarkResult(
            label=strategy,
            device="cuda:0",
            stats=summarize_ms([0.5, 0.6, 0.55]),
            warmup=2,
            reps=3,
        )
        return evidence.strategy_evidence(
            strategy=strategy,
            path=path,
            device="cuda:0",
            config=config,
            first_call=evidence.first_call_timing(100.0),
            bench=bench,
            correctness={"allclose": True},
            kernels=[evidence.kernel_snapshot(kernel)],
            geometry=evidence.mlp_launch_geometry({"M": 8, "N": 1024}, config, 16),
        )

    def test_two_strategies_keep_their_own_kernel_and_config(self):
        with mock.patch.object(
            evidence,
            "kernel_snapshot",
            side_effect=lambda name: {
                "kernel": name,
                "source_sha256": f"sha256-{name}",
                "metadata": {"n_regs": 1 if name == "fused_mlp" else 2},
            },
        ):
            single = self._payload(
                "single_kernel", "fused_single", "fused_mlp", {"BLOCK_M": 16, "BLOCK_N": 256}
            )
            block = self._payload(
                "block_pipeline", "block_pipeline", "matmul", {"strategy": "block_pipeline"}
            )

        self.assertEqual(single["kernels"][0]["kernel"], "fused_mlp")
        self.assertEqual(block["kernels"][0]["kernel"], "matmul")
        self.assertEqual(single["kernels"][0]["source_sha256"], "sha256-fused_mlp")
        self.assertEqual(block["kernels"][0]["source_sha256"], "sha256-matmul")
        self.assertEqual(single["config"]["BLOCK_M"], 16)
        self.assertNotIn("BLOCK_M", block["config"])
        self.assertTrue(single["geometry"]["available"])
        self.assertFalse(block["geometry"]["available"])

    def test_block_pipeline_geometry_is_marked_unavailable_in_the_engine(self):
        # The engine does not pass a block configuration, so it records the
        # reason instead of re-deriving the kernel's internal defaults.
        payload = evidence.strategy_evidence(
            strategy="block_pipeline",
            path="block_pipeline",
            device="cuda:0",
            config={"strategy": "block_pipeline"},
            first_call=evidence.first_call_timing(100.0),
            bench=None,
            correctness=None,
            kernels=[],
            geometry={"available": False, "reason": "internal defaults not recorded"},
        )
        self.assertFalse(payload["geometry"]["available"])
        self.assertIsNone(payload["steady_state"])


class TestStoreMigrations(TempDataDir):
    def test_legacy_database_is_migrated_once_with_backup(self):
        self.populate_legacy([0.30, 0.31, 0.29, 0.30, 4.00])
        rows = store.list_experiments()
        self.assertEqual(len(rows), 5)
        self.assertIn("quality_flags", rows[0])

        missing = [path for path in (store.backups_dir().glob("*.db"))]
        self.assertEqual(len(missing), 1, "a populated database is backed up before migration")

        report = store.integrity_report()
        self.assertEqual(report["schema_versions"], [1, 2, 3, 4])
        self.assertEqual(report["pending_migrations"], [])

        store.reset_state_for_tests()
        store.list_experiments()
        self.assertEqual(store.integrity_report()["schema_versions"], [1, 2, 3, 4])
        self.assertEqual(len(list(store.backups_dir().glob("*.db"))), 1, "migration must not re-run")

    def test_outlier_baseline_is_flagged_without_changing_measurements(self):
        self.populate_legacy([0.30, 0.31, 0.29, 0.30, 4.00])
        rows = {row["id"]: row for row in store.list_experiments()}
        flagged = [row for row in rows.values() if row["quality_flags"]]
        self.assertEqual(len(flagged), 1)
        flag = flagged[0]["quality_flags"][0]
        self.assertEqual(flag["code"], "baseline_suspect")
        self.assertEqual(flag["rule"], store.BASELINE_SUSPECT_RULE)
        self.assertEqual(flagged[0]["result"]["baseline_median_ms"], 4.00)
        self.assertEqual(store.integrity_report()["baseline_suspect_records"], 1)

    def test_small_group_is_not_flagged(self):
        self.populate_legacy([0.30, 4.00])
        rows = store.list_experiments()
        self.assertTrue(all(not row["quality_flags"] for row in rows))


class TestEvidencePersistence(TempDataDir):
    def test_evidence_round_trips_through_the_store(self):
        experiment_id = store.save_experiment(
            kind="optimize",
            kernel="fused_mlp",
            workload=WORKLOAD,
            result={"baseline_median_ms": 0.30},
            evidence=[
                {"schema": evidence.EVIDENCE_SCHEMA, "strategy": "baseline", "kernels": []},
                {"schema": evidence.EVIDENCE_SCHEMA, "strategy": "single_kernel", "kernels": []},
            ],
        )
        row = store.get_experiment(experiment_id)
        self.assertEqual([item["strategy"] for item in row["evidence"]], ["baseline", "single_kernel"])
        self.assertEqual(row["result"]["baseline_median_ms"], 0.30)
        self.assertIn("quality_flags", row)

    def test_no_connection_is_left_open(self):
        experiment_id = store.save_experiment(kind="optimize", workload=WORKLOAD)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            store.list_experiments()
            store.get_experiment(experiment_id)
            store.count_experiments()
            store.integrity_report()
            gc.collect()
        resource = [item for item in caught if issubclass(item.category, ResourceWarning)]
        self.assertEqual(resource, [], [str(item.message) for item in resource])


class TestBackupAndRestore(TempDataDir):
    def test_restore_returns_to_the_backup_and_keeps_flags(self):
        first = store.save_experiment(
            kind="optimize",
            kernel="fused_mlp",
            workload=WORKLOAD,
            result={"baseline_median_ms": 4.00},
            evidence=[{"strategy": "single_kernel", "kernels": []}],
        )
        store.save_experiment(kind="optimize", kernel="fused_mlp", workload=WORKLOAD, result={"baseline_median_ms": 0.3})
        for baseline in (0.30, 0.29, 0.31):
            store.save_experiment(
                kind="optimize", kernel="fused_mlp", workload=WORKLOAD, result={"baseline_median_ms": baseline}
            )
        self.assertEqual(store.integrity_report()["baseline_suspect_records"], 1)

        backup = store.backup_database()
        store.save_experiment(kind="optimize", kernel="fused_mlp", workload=WORKLOAD)
        self.assertEqual(store.count_experiments(), 6)

        result = store.restore_database(backup, confirm=True)
        self.assertEqual(result["experiments"], 5)
        self.assertIsNotNone(result["previous_database_backup"])
        self.assertTrue(Path(result["previous_database_backup"]).exists())
        self.assertEqual(store.count_experiments(), 5)
        restored = store.get_experiment(first)
        self.assertEqual(len(restored["evidence"]), 1)
        self.assertEqual(store.integrity_report()["baseline_suspect_records"], 1)

    def test_restore_requires_confirmation(self):
        backup = store.backup_database()
        with self.assertRaises(ValueError):
            store.restore_database(backup)

    def test_corrupt_backup_is_rejected(self):
        bad = Path(self._tmp.name) / "broken.db"
        bad.write_bytes(b"not a database")
        with self.assertRaises((ValueError, sqlite3.DatabaseError)):
            store.restore_database(bad, confirm=True)


class TestEnginePersistedTiming(TempDataDir):
    def test_timing_semantics_and_baseline_evidence(self):
        import torch

        from fable.benchmark.harness import measure
        from fable.engine import OptimizationResult, _persist, analyze_model

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(32, 64)
                self.fc2 = torch.nn.Linear(64, 32)
                self.act = torch.nn.GELU()

            def forward(self, x):
                return self.fc2(self.act(self.fc1(x)))

        model = Model()
        analysis = analyze_model(model, (2, 32), device="cpu")
        result = OptimizationResult(analysis=analysis)
        result.baseline = measure(
            lambda: model(torch.randn(2, 32)),
            label="pytorch_reference",
            device="cpu",
            warmup=1,
            reps=3,
        )
        result.optimized = result.baseline
        result.execution_strategy = "cpu_fallback"
        result.experiment_id = _persist(result)

        row = store.get_experiment(result.experiment_id)
        timing = row["result"]["timing"]
        self.assertEqual(timing["compile_time_ms_semantics"], "first_call_including_compilation")
        self.assertIsNone(timing["compile_only_ms"])
        self.assertIsNone(timing["launch_overhead_ms"])
        self.assertEqual([item["strategy"] for item in row["evidence"]], ["baseline"])
        self.assertEqual(row["evidence"][0]["steady_state"]["tool"], "wall_clock")
        self.assertEqual(row["evidence"][0]["steady_state"]["samples_n"], 3)


@unittest.skipUnless(TRITON_AVAILABLE, "requires Triton and a CUDA device to compile kernels")
class TestGpuStrategyCapture(unittest.TestCase):
    def test_two_strategies_receive_separate_evidence(self):
        import torch

        from fable.engine import optimize_model

        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable.")
        model = torch.nn.Sequential(
            torch.nn.Linear(256, 512),
            torch.nn.GELU(),
            torch.nn.Linear(512, 256),
        ).cuda()
        result = optimize_model(
            model,
            (4, 256),
            device="cuda:0",
            autotune=False,
            warmup=2,
            reps=5,
            persist=False,
        )
        strategies = {item["strategy"] for item in result.strategy_evidence or []}
        self.assertEqual(strategies, {"baseline", "single_kernel", "block_pipeline"})
        single = next(item for item in result.strategy_evidence if item["strategy"] == "single_kernel")
        self.assertIsNotNone(single["first_call"]["first_call_ms"])
        self.assertEqual(single["kernels"][0]["config_correspondence"], "unverified")
        self.assertGreater(single["geometry"]["programs"], 0)


if __name__ == "__main__":
    unittest.main()
