"""Phase 8: packaging diagnostics, manifests, archives and reproduction.

Everything runs against temporary data directories. The tests assert what the
system refuses to do as much as what it does: missing provenance stays missing,
archives with bad hashes are rejected before any write, and duplicate ids are
never overwritten.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path

from fable import store
from fable.benchmark.harness import environment_snapshot
from fable.capture.templates import TEMPLATES, build_template
from fable.config import settings
from fable.core import identity
from fable.doctor import diagnose
from fable.repro.archive import (
    ARCHIVE_SCHEMA,
    EXPERIMENT_SCHEMA,
    SUPPORTED_SCHEMA_VERSIONS,
    export_archive,
    import_archive,
    inspect_archive,
)
from fable.repro.manifest import build_manifest
from fable.repro.reproduce import (
    _reconstruct_model,
    compare_environment,
    reproduce,
)

DIMS = {"M": 8, "K": 2048, "H": 2048, "N": 1024}
CONFIG = {"BLOCK_M": 16, "BLOCK_N": 256, "BLOCK_H": 64, "BLOCK_K": 16, "num_warps": 4, "num_stages": 3}
MODEL = build_template("gelu_mlp")
MODEL_SOURCE = TEMPLATES["gelu_mlp"].source
PARAM_SHAPES = {name: list(param.shape) for name, param in MODEL.named_parameters()}
FINGERPRINT = "a" * 64
ENV = {
    "schema": "fable.benchmark.environment/1",
    "revision": 3,
    "fable_version": "3.0.0",
    "torch_version": "2.9.1+cu128",
    "torch_cuda_build": "12.8",
    "triton_version": "3.9.0",
    "gpu_name": "NVIDIA GeForce RTX 2050",
    "gpu_vendor": "NVIDIA",
    "gpu_device_id": "cuda:0",
    "gpu_multiprocessor_count": 16,
    "compute_capability": "8.6",
    "driver_version": "610.91",
    "cuda_available": True,
    "python_version": "3.12.0",
    "os": "Windows",
    "os_release": "11",
    "hardware_fingerprint": FINGERPRINT,
    "installation_id": "11111111-1111-1111-1111-111111111111",
}


def _evidence(median=0.29, source_hash="ab" * 32):
    return {
        "schema": "fable.experiment.strategy_evidence/1",
        "strategy": "single_kernel",
        "path": "fused_single",
        "config": CONFIG,
        "kernels": [{"kernel": "fused_mlp", "source_sha256": source_hash, "source_available": True}],
        "bench": {"samples_ms": [median] * 20, "median_ms": median},
        "correctness": {"allclose": True},
    }


def _result():
    return {
        "baseline_median_ms": 0.28,
        "optimized_median_ms": 0.29,
        "speedup": 0.9655,
        "execution_strategy": "single_kernel",
        "execution_plan_mode": "triton_cuda",
        "device": "cuda:0",
        "comparison": {"speedup": 0.9655, "baseline_median_ms": 0.28, "optimized_median_ms": 0.29},
        "compile_time_ms": 120.0,
    }


class TempDataDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._previous_data_dir = settings.data_dir
        self._enter_dir(Path(self._tmp.name))

    def tearDown(self):
        store.reset_state_for_tests()
        settings.data_dir = self._previous_data_dir
        identity.reset_identity_cache()
        environment_snapshot.cache_clear()
        self._tmp.cleanup()

    def _enter_dir(self, path: Path):
        settings.data_dir = path
        settings.ensure_dirs()
        store.reset_state_for_tests()
        identity.reset_identity_cache()
        environment_snapshot.cache_clear()

    def seed(self, *, provenance=True, quality_flags=None, environment=None, kernel="fused_mlp"):
        workload = {
            "model_class": "GeluMLP",
            "dims": dict(DIMS),
            "dtype": "float32",
            "activation": "gelu",
            "gated": False,
            "example_shapes": [[8, 1024]],
        }
        if provenance:
            workload["model_source"] = MODEL_SOURCE
            workload["param_shapes"] = PARAM_SHAPES
        experiment_id = store.save_experiment(
            kind="optimize",
            kernel=kernel,
            strategy="grid",
            workload=workload,
            config=CONFIG,
            result=_result(),
            correctness={"allclose": True, "max_abs_error": 1e-6},
            environment=dict(environment or ENV),
            evidence=[_evidence()] if provenance else [],
            notes="seeded",
        )
        if quality_flags:
            with closing(sqlite3.connect(store.db_path())) as conn:
                conn.execute(
                    "UPDATE experiments SET quality_flags = ? WHERE id = ?",
                    (json.dumps(quality_flags), experiment_id),
                )
                conn.commit()
        return experiment_id


class MigrationTests(TempDataDir):
    def test_schema_versions_include_provenance_migration(self):
        report = store.integrity_report()
        self.assertEqual(report["schema_versions"], list(SUPPORTED_SCHEMA_VERSIONS))
        self.assertEqual(report["pending_migrations"], [])
        self.assertEqual(report["integrity"], "ok")
        self.assertEqual(report["imported_experiments"], 0)

    def test_upgrade_from_v3_backs_up_before_altering(self):
        path = store.db_path()
        with closing(sqlite3.connect(path)) as conn:
            conn.execute(
                """
                CREATE TABLE experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL, kind TEXT NOT NULL, kernel TEXT, strategy TEXT,
                    workload_json TEXT, config_json TEXT, result_json TEXT, correctness_json TEXT,
                    environment_json TEXT, notes TEXT, quality_flags TEXT
                )
                """
            )
            conn.execute(
                "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL, detail TEXT)"
            )
            for version in (1, 2, 3):
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, detail) VALUES (?, ?, ?)",
                    (version, "2026-01-01T00:00:00+00:00", "seed"),
                )
            conn.execute(
                "INSERT INTO experiments (created_at, kind) VALUES (?, ?)",
                ("2026-01-01T00:00:00+00:00", "optimize"),
            )
            conn.commit()
        store.reset_state_for_tests()
        report = store.integrity_report()
        self.assertIn(4, report["schema_versions"])
        backups = sorted((settings.data_dir / "backups").glob("fable-pre-migration-v4-*.db"))
        self.assertTrue(backups, "a populated database must be backed up before migration 4")
        record = store.get_experiment(1)
        self.assertEqual(record["origin"], "local")


class DoctorTests(TempDataDir):
    def test_doctor_reports_modes_without_claiming_support(self):
        report = diagnose()
        statuses = {check["check"]: check for check in report["checks"]}
        self.assertIn(statuses["kernel_execution"]["status"],
                      {"supported", "available_unverified", "missing_optional", "unsupported", "unavailable"})
        self.assertIn(report["summary"]["mode"], {"history_only", "cuda_execution"})
        self.assertEqual(statuses["database"]["status"], "ok")
        if not report["summary"]["execution_ready"]:
            self.assertTrue(report["summary"]["notes"])
        for check in report["checks"]:
            self.assertNotEqual(check["status"], "failed")

    def test_doctor_gpu_detection_is_not_a_support_claim(self):
        report = diagnose()
        statuses = {check["check"]: check for check in report["checks"]}
        if statuses.get("gpu_identity", {}).get("status") == "available_unverified":
            self.assertIn("not a support claim", statuses["gpu_identity"]["detail"])


class ManifestTests(TempDataDir):
    def test_legacy_record_keeps_missing_provenance_missing(self):
        experiment_id = self.seed(provenance=False)
        manifest = build_manifest(experiment_id)
        self.assertIn("workload.model_source", manifest["missing"])
        self.assertIn("kernel.source_sha256", manifest["missing"])
        self.assertIsNone(manifest["workload"]["model_source_sha256"])
        self.assertFalse(manifest["workload"]["model_source_available"])
        self.assertEqual(manifest["kernel"]["source_sha256"], [])
        self.assertFalse(manifest["reproduction_ready"])

    def test_complete_record_is_reproduction_ready(self):
        experiment_id = self.seed()
        manifest = build_manifest(experiment_id)
        self.assertTrue(manifest["reproduction_ready"])
        self.assertEqual(manifest["kernel"]["source_sha256"], ["ab" * 32])
        self.assertIsNotNone(manifest["workload"]["model_source_sha256"])
        self.assertEqual(manifest["identity"]["hardware_fingerprint"], FINGERPRINT)
        self.assertEqual(manifest["identity"]["origin"], "local")
        self.assertEqual(manifest["benchmark"]["baseline_median_ms"], 0.28)

    def test_manifest_does_not_invent_environment_identity(self):
        environment = dict(ENV)
        environment.pop("hardware_fingerprint")
        environment.pop("installation_id")
        experiment_id = self.seed(environment=environment)
        manifest = build_manifest(experiment_id)
        self.assertIsNone(manifest["identity"]["hardware_fingerprint"])
        self.assertIsNone(manifest["identity"]["installation_id"])
        self.assertIn("identity.hardware_fingerprint", manifest["missing"])


class ArchiveTests(TempDataDir):
    def _add_prediction(self, experiment_id):
        store.save_prediction(
            {
                "prediction": {
                    "prediction_id": "pred-0001",
                    "registered_at": "2026-01-01T00:00:00+00:00",
                },
                "context": {"method": "rules"},
            },
            target_key="fused_mlp:M=8",
        )
        store.save_evaluation(
            {
                "evaluation_id": "eval-0001",
                "prediction_id": "pred-0001",
                "experiment_id": experiment_id,
                "evaluated_at": "2026-01-02T00:00:00+00:00",
                "temporal_classification": "pre_run",
            }
        )

    def test_export_import_roundtrip_preserves_identity_and_tags_imports(self):
        flags = [{"code": "baseline_suspect", "rule": "baseline_suspect_v1", "reason": "seed"}]
        experiment_id = self.seed(quality_flags=flags)
        created_at = store.get_experiment(experiment_id)["created_at"]
        self._add_prediction(experiment_id)
        archive = Path(self._tmp.name) / "archive.zip"
        exported = export_archive(archive, experiment_ids=[experiment_id])
        self.assertEqual(exported["counts"]["predictions"], 1)
        self.assertTrue(Path(exported["path"]).exists())

        inspected = inspect_archive(archive)
        self.assertEqual(inspected["experiment_ids"], [experiment_id])
        self.assertEqual(inspected["counts"]["evaluations"], 1)

        second = Path(self._tmp.name) / "second"
        second.mkdir()
        self._enter_dir(second)
        report = import_archive(archive)
        self.assertEqual(report["experiments"]["imported"], [experiment_id])
        self.assertEqual(report["integrity_after"]["integrity"], "ok")
        self.assertEqual(report["integrity_after"]["imported_experiments"], 1)
        record = store.get_experiment(experiment_id)
        self.assertEqual(record["origin"], "imported")
        self.assertEqual(record["created_at"], created_at)
        self.assertEqual(record["quality_flags"], flags)
        self.assertTrue(record["source_installation_id"])
        self.assertEqual(Path(record["source_archive"]).name, "archive.zip")
        prediction = store.get_prediction("pred-0001")
        self.assertEqual(prediction["origin"], "imported")
        self.assertIsNotNone(store.get_evaluation("pred-0001"))

        duplicate = import_archive(archive)
        self.assertEqual(duplicate["experiments"]["imported"], [])
        self.assertEqual(duplicate["experiments"]["skipped_duplicates"], [experiment_id])
        self.assertEqual(duplicate["predictions"]["skipped_duplicates"], ["pred-0001"])

    def test_dry_run_writes_nothing(self):
        experiment_id = self.seed()
        archive = Path(self._tmp.name) / "archive.zip"
        export_archive(archive, experiment_ids=[experiment_id])
        second = Path(self._tmp.name) / "dry"
        second.mkdir()
        self._enter_dir(second)
        report = import_archive(archive, dry_run=True)
        self.assertEqual(report["experiments"]["planned"], [experiment_id])
        self.assertEqual(report["experiments"]["imported"], [])
        self.assertEqual(store.integrity_report()["experiments"], 0)

    def test_tampered_member_is_rejected_before_writing(self):
        experiment_id = self.seed()
        archive = Path(self._tmp.name) / "archive.zip"
        export_archive(archive, experiment_ids=[experiment_id])
        tampered = Path(self._tmp.name) / "tampered.zip"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(tampered, "w") as target:
            for name in source.namelist():
                data = source.read(name)
                if name.startswith("experiments/"):
                    data = data.replace(b'"kernel": "fused_mlp"', b'"kernel": "matmul"')
                target.writestr(name, data)
        with self.assertRaises(ValueError) as context:
            import_archive(tampered)
        self.assertIn("hash mismatch", str(context.exception).lower())
        self.assertEqual(store.integrity_report()["experiments"], 1)

    def test_unsupported_schema_is_rejected(self):
        archive = Path(self._tmp.name) / "future.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr(
                "archive.json",
                json.dumps(
                    {
                        "schema": ARCHIVE_SCHEMA,
                        "schema_versions": [store.SCHEMA_VERSION + 1],
                        "experiment_ids": [],
                        "counts": {"experiments": 0},
                        "members": {},
                    }
                ),
            )
        with self.assertRaises(ValueError) as context:
            inspect_archive(archive)
        self.assertIn("schema", str(context.exception).lower())

    def test_malformed_experiment_is_rejected(self):
        archive = Path(self._tmp.name) / "bad.zip"
        payload = {
            "schema": EXPERIMENT_SCHEMA,
            "experiment": {"id": 1, "kind": "optimize"},
            "manifest": {},
        }
        data = json.dumps(payload, sort_keys=True, indent=2).encode("utf-8")
        import hashlib

        meta = {
            "schema": ARCHIVE_SCHEMA,
            "created_at": "2026-01-01T00:00:00+00:00",
            "schema_versions": [store.SCHEMA_VERSION],
            "experiment_ids": [],
            "counts": {"experiments": 0},
            "members": {"experiments/000001.json": hashlib.sha256(data).hexdigest()},
        }
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("archive.json", json.dumps(meta))
            bundle.writestr("experiments/000001.json", data)
        with self.assertRaises(ValueError) as context:
            import_archive(archive)
        self.assertIn("created_at", str(context.exception))
        self.assertEqual(store.integrity_report()["experiments"], 0)

    def test_export_refuses_overwrite(self):
        experiment_id = self.seed()
        archive = Path(self._tmp.name) / "archive.zip"
        export_archive(archive, experiment_ids=[experiment_id])
        with self.assertRaises(FileExistsError):
            export_archive(archive, experiment_ids=[experiment_id])


class ReproductionTests(TempDataDir):
    def test_legacy_record_is_insufficient_evidence(self):
        experiment_id = self.seed(provenance=False)
        result = reproduce(experiment_id, execute=False)
        self.assertEqual(result["outcome"], "insufficient_evidence")
        self.assertFalse(result["executed"])
        self.assertIn("workload.model_source", result["missing"])

    def test_complete_record_on_cpu_reports_execution_unavailable(self):
        if environment_snapshot().get("cuda_available"):
            self.skipTest("this host has CUDA; the CPU-only branch is not applicable")
        experiment_id = self.seed()
        result = reproduce(experiment_id)
        self.assertEqual(result["outcome"], "execution_unavailable")
        self.assertFalse(result["executed"])
        self.assertIn("no CUDA device", result["reason"])
        self.assertEqual(result["environment"]["reproduction_class"], "cross_environment")

    def test_comparison_only_is_not_a_reproduction_result(self):
        if environment_snapshot().get("cuda_available"):
            self.skipTest("this host has CUDA; preflight would allow execution")
        experiment_id = self.seed()
        result = reproduce(experiment_id, execute=False)
        self.assertEqual(result["outcome"], "execution_unavailable")

    def test_environment_classification(self):
        experiment_id = self.seed()
        manifest = build_manifest(experiment_id)
        current = {
            "fable_version": "3.0.0",
            "torch_version": "2.9.1+cu128",
            "torch_cuda_build": "12.8",
            "triton_version": "3.9.0",
            "driver_version": "610.91",
            "gpu_name": "NVIDIA GeForce RTX 2050",
            "compute_capability": "8.6",
            "python_version": "3.12.0",
            "os": "Windows",
            "cuda_available": True,
            "hardware_fingerprint": FINGERPRINT,
            "installation_id": ENV["installation_id"],
        }
        same = compare_environment(manifest, current)
        self.assertEqual(same["reproduction_class"], "same_environment")
        other_install = dict(current, installation_id="22222222-2222-2222-2222-222222222222")
        self.assertEqual(
            compare_environment(manifest, other_install)["reproduction_class"],
            "same_hardware_different_installation",
        )
        different = dict(current, hardware_fingerprint="b" * 64)
        self.assertEqual(compare_environment(manifest, different)["reproduction_class"], "cross_environment")
        unknown = dict(current, hardware_fingerprint=None)
        self.assertEqual(compare_environment(manifest, unknown)["reproduction_class"], "undetermined")

    def test_reconstruction_validates_parameter_shapes(self):
        experiment_id = self.seed()
        record = store.get_experiment(experiment_id)
        model, problem = _reconstruct_model(record)
        self.assertIsNotNone(model)
        self.assertIsNone(problem)
        self.assertEqual(
            {name: list(param.shape) for name, param in model.named_parameters()},
            PARAM_SHAPES,
        )
        broken = dict(record)
        broken["workload"] = dict(record["workload"], param_shapes={"fc1.weight": [1, 1]})
        model, problem = _reconstruct_model(broken)
        self.assertIsNone(model)
        self.assertIn("parameter shapes", problem)


class CliSurfaceTests(unittest.TestCase):
    def test_phase_eight_commands_are_exposed(self):
        from fable.cli import build_parser

        help_text = build_parser().format_help()
        for command in ("doctor", "explain", "reproduce", "export", "import", "predict", "report"):
            self.assertIn(command, help_text)

    def test_explain_reports_undefined_explanations_without_a_traceback(self):
        import io
        from contextlib import redirect_stderr
        from unittest import mock

        from fable.cli import cmd_explain
        from fable.explanation.validate import ExplanationError

        args = mock.Mock(experiment=5, json=False)
        error = ExplanationError("kind", "explanation records are defined for optimization experiments, not 'autotune'")
        buffer = io.StringIO()
        with mock.patch("fable.research.why.why", side_effect=error):
            with redirect_stderr(buffer):
                code = cmd_explain(args)
        self.assertEqual(code, 2)
        self.assertIn("explanation unavailable", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
