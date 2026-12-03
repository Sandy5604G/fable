"""Phase 3: the automated explanation engine.

Live-mode fixtures are synthetic records written through ``store.save_experiment``
with the same payload shape Phase 2 persists. They are test fixtures, not
reported measurements: the real store's experiments are all historical-mode and
are exercised separately in ``TestHistoricalRegression``.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from fable import store
from fable.benchmark.harness import environment_snapshot
from fable.config import settings
from fable.core import identity
from fable.explanation import (
    ExplanationError,
    build_historical_explanation,
    explain_experiment,
    load_experiment,
    validate_record,
)
from fable.explanation.comparison import classify_ratio
from fable.explanation.facts import build_facts
from fable.explanation.schema import CAUSE_IDS

DIMS = {"M": 8, "K": 2048, "H": 2048, "N": 1024}
CONFIG = {"BLOCK_M": 16, "BLOCK_N": 256, "BLOCK_H": 64, "BLOCK_K": 16, "num_warps": 4, "num_stages": 3}
WORKLOAD = {"model_class": "GeluMLP", "dims": DIMS, "dtype": "float32", "activation": "gelu", "gated": False}
ENVIRONMENT = {
    "schema": "fable.benchmark.environment/1",
    "revision": 2,
    "gpu_name": "NVIDIA GeForce RTX 2050",
    "gpu_vendor": "NVIDIA",
    "compute_capability": "8.6",
    "driver_version": "581.29",
    "gpu_multiprocessor_count": 16,
    "cuda_available": True,
    "hardware_fingerprint": "f" * 64,
    "installation_id": "0b3bdcbb-7a1a-4b62-9d7f-1a4f3f9f2c11",
}


def _steady(median, p10, p90, n):
    return {
        "schema": "fable.experiment.timing/1",
        "kind": "steady_state",
        "available": True,
        "tool": "cuda_events",
        "device": "cuda:0",
        "warmup": 10,
        "reps": n,
        "samples_n": n,
        "samples_ms": [median] * n,
        "median_ms": median,
        "mean_ms": median,
        "p10_ms": p10,
        "p90_ms": p90,
        "p95_ms": p90,
        "min_ms": p10,
        "max_ms": p90,
        "stdev_ms": 0.001,
        "cache_state": "unknown",
        "cache_state_reason": "cache state is not inspected",
        "notes": [],
    }


def _first_call(ms):
    return {
        "schema": "fable.experiment.timing/1",
        "kind": "first_call",
        "available": True,
        "first_call_ms": ms,
        "includes": ["triton_compilation", "kernel_execution"],
        "compile_only_ms": None,
        "compile_only_reason": "compilation is not separated from the first execution",
        "launch_overhead_ms": None,
        "launch_overhead_reason": "no launch-overhead measurement exists",
    }


def _kernel(name, *, source_hash, metadata):
    return {
        "kernel": name,
        "capture_point": "immediately after this strategy's first execution",
        "source_sha256": source_hash,
        "source_chars": 4096,
        "source_available": source_hash is not None,
        "metadata": metadata,
        "metadata_source": "triton_last_compiled_variant_for_kernel_name",
        "config_correspondence": "unverified",
        "config_correspondence_reason": "Triton reports the last compiled variant per kernel name",
    }


def _evidence(
    strategy, path, *, median, p10, p90, n, first_call, correctness,
    kernels, geometry, config=None,
):
    return {
        "schema": "fable.experiment.strategy_evidence/1",
        "strategy": strategy,
        "path": path,
        "device": "cuda:0",
        "config": config,
        "first_call": _first_call(first_call) if first_call is not None else None,
        "steady_state": _steady(median, p10, p90, n),
        "correctness": correctness,
        "kernels": kernels,
        "geometry": geometry,
        "notes": [],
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


class LiveRecordBase(TempDataDir):
    def save_live(
        self,
        *,
        baseline_median=0.29,
        single_median=0.90,
        single_p10=0.88,
        single_p90=0.93,
        block_median=0.95,
        block_p10=0.92,
        block_p90=0.99,
        n=20,
        allclose=True,
        include_block=True,
        sm_count=16,
        metadata=True,
        source_hash="ab" * 32,
    ):
        environment = dict(ENVIRONMENT)
        if sm_count is None:
            environment.pop("gpu_multiprocessor_count")
        correctness = {"allclose": allclose, "max_abs_error": 1.4e-06}
        rows = [
            _evidence(
                "baseline", "pytorch_eager",
                median=baseline_median, p10=baseline_median * 0.97, p90=baseline_median * 1.03,
                n=n, first_call=None, correctness=None, kernels=[],
                geometry={"available": False, "reason": "PyTorch eager has no FABLE launch configuration."},
            ),
            _evidence(
                "single_kernel", "fused_single",
                median=single_median, p10=single_p10, p90=single_p90, n=n,
                first_call=245.0, correctness=dict(correctness),
                kernels=[_kernel(
                    "fused_mlp",
                    source_hash=source_hash,
                    metadata={"n_regs": 83, "n_spills": 0, "shared_memory_bytes": 16384,
                              "num_warps": 4, "num_stages": 3} if metadata else None,
                )],
                geometry={
                    "available": True,
                    "grid": [1, 4],
                    "programs": 4,
                    "n_tiles": 4,
                    "block_m": 16,
                    "block_n": 256,
                    "derivation": "ceil(8/16) x ceil(1024/256) = 1 x 4",
                    "source": "derived from the grid lambda",
                },
                config=CONFIG,
            ),
        ]
        strategies = {"single_kernel": single_median}
        if include_block:
            strategies["block_pipeline"] = block_median
            rows.append(
                _evidence(
                    "block_pipeline", "block_pipeline",
                    median=block_median, p10=block_p10, p90=block_p90, n=n,
                    first_call=300.0, correctness=dict(correctness),
                    kernels=[_kernel("matmul", source_hash=None, metadata=None)],
                    geometry={"available": False, "reason": "Launch-grid derivation covers fused_mlp only."},
                    config=CONFIG,
                )
            )
        result = {
            "speedup": baseline_median / single_median,
            "baseline_median_ms": baseline_median,
            "optimized_median_ms": single_median,
            "execution_strategy": "single_kernel",
            "device": "cuda:0",
            "strategies": strategies,
            "first_call_ms": 245.0,
            "block_first_call_ms": 300.0 if include_block else None,
            "timing": {
                "first_call_ms": 245.0,
                "compile_time_ms_semantics": "first_call_including_compilation",
                "compile_only_ms": None,
                "launch_overhead_ms": None,
            },
        }
        return store.save_experiment(
            kind="optimize", kernel="fused_mlp", strategy="grid", workload=WORKLOAD,
            config=CONFIG, result=result, correctness=correctness,
            environment=environment, evidence=rows,
        )


def _cause(record, cause_id, path):
    return next(
        c for c in record["causes"]
        if c["cause_id"] == cause_id and c["subject_path"] == path
    )


def _fact(record, key):
    return next(f for f in record["facts"] if f["key"] == key)


class TestLiveRecord(LiveRecordBase):
    def setUp(self):
        super().setUp()
        self.experiment_id = self.save_live()
        self.record = explain_experiment(self.experiment_id)

    def test_record_passes_the_phase1_validator(self):
        validate_record(self.record)
        self.assertEqual(self.record["generation_mode"], "live")
        self.assertEqual(self.record["experiment_id"], self.experiment_id)

    def test_all_four_statuses_appear_in_one_record(self):
        statuses = {c["status"] for c in self.record["causes"]}
        self.assertEqual(statuses, {"verified", "inferred", "suspected", "unknown"})
        launch = _cause(self.record, "launch_geometry", "fused_single")
        self.assertEqual(launch["status"], "verified")
        self.assertEqual(launch["attribution"], "not_isolated")
        self.assertEqual(_cause(self.record, "projection_recomputation", "fused_single")["status"], "suspected")
        self.assertEqual(_cause(self.record, "resource_pressure", "fused_single")["status"], "unknown")
        self.assertEqual(_cause(self.record, "cache_behaviour", "fused_single")["status"], "unknown")

    def test_compiled_metadata_alone_cannot_verify_resource_pressure(self):
        cause = _cause(self.record, "resource_pressure", "fused_single")
        self.assertEqual(cause["status"], "unknown")
        self.assertIn("compiled metadata matched to the measured configuration", cause["missing_evidence"])
        self.assertNotEqual(_fact(self.record, "n_regs")["value"], None)

    def test_verified_launch_geometry_cites_only_measured_or_derived_facts(self):
        cause = _cause(self.record, "launch_geometry", "fused_single")
        for key in cause["evidence"]:
            self.assertIn(_fact(self.record, key)["label"], ("measured", "derived"))
        self.assertEqual(_fact(self.record, "sm_count")["value"], 16)
        self.assertEqual(_fact(self.record, "grid_programs")["value"], 4)
        self.assertAlmostEqual(self.record["comparisons"][0]["ratio"], 0.29 / 0.90)

    def test_facts_carry_provenance(self):
        for fact in self.record["facts"]:
            self.assertTrue(fact["source"], fact["key"])
            if fact["label"] == "derived":
                self.assertTrue(fact["inputs"], fact["key"])
                for input_key in fact["inputs"]:
                    _fact(self.record, input_key)
            if fact["label"] == "estimated":
                self.assertTrue(fact["model"], fact["key"])
                self.assertTrue(fact["method"], fact["key"])
            elif fact["label"] == "unavailable":
                self.assertTrue(fact["reason"], fact["key"])
            else:
                self.assertTrue(fact["method"], fact["key"])
                self.assertTrue(fact["evidence_ref"], fact["key"])

    def test_every_cause_proposes_an_unexecuted_counter_test(self):
        for cause in self.record["causes"]:
            self.assertIsNotNone(cause["counter_test"], cause["cause_id"])
            self.assertEqual(cause["counter_test"]["status"], "not_run")
            if cause["status"] == "suspected":
                self.assertTrue(cause["hypothesis"])
                self.assertTrue(cause["missing_evidence"])

    def test_output_is_deterministic_apart_from_generated_at(self):
        again = explain_experiment(self.experiment_id)
        first = copy.deepcopy(self.record)
        second = copy.deepcopy(again)
        first.pop("generated_at")
        second.pop("generated_at")
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_normalized_evidence_is_stable(self):
        one = load_experiment(self.experiment_id)
        two = load_experiment(self.experiment_id)
        facts_one, _ = build_facts(one)
        facts_two, _ = build_facts(two)
        self.assertEqual([f.as_dict() for f in facts_one], [f.as_dict() for f in facts_two])

    def test_same_run_requirement_is_enforced(self):
        tampered = copy.deepcopy(self.record)
        _fact(tampered, "grid_x")["same_run"] = False
        with self.assertRaises(ExplanationError):
            validate_record(tampered)

    def test_verified_cause_without_required_facts_is_rejected(self):
        tampered = copy.deepcopy(self.record)
        cause = _cause(tampered, "launch_geometry", "fused_single")
        cause["evidence"] = [key for key in cause["evidence"] if key != "sm_count"]
        with self.assertRaises(ExplanationError):
            validate_record(tampered)

    def test_all_eight_analyzers_cover_both_measured_paths(self):
        fused = {c["cause_id"] for c in self.record["causes"] if c["subject_path"] == "fused_single"}
        block = {c["cause_id"] for c in self.record["causes"] if c["subject_path"] == "block_pipeline"}
        self.assertEqual(fused, set(CAUSE_IDS))
        self.assertEqual(block, set(CAUSE_IDS) - {"projection_recomputation"})

    def test_omitted_cause_is_not_evaluated(self):
        omitted = {(o["cause_id"], o["subject_path"]) for o in self.record["omitted_causes"]}
        self.assertIn(("projection_recomputation", "block_pipeline"), omitted)


class TestMissingMetadata(LiveRecordBase):
    def test_missing_sm_count_keeps_launch_geometry_unknown(self):
        experiment_id = self.save_live(sm_count=None, metadata=False, source_hash=None)
        record = explain_experiment(experiment_id)
        validate_record(record)
        launch = _cause(record, "launch_geometry", "fused_single")
        self.assertEqual(launch["status"], "unknown")
        self.assertIn("GPU multiprocessor count", launch["missing_evidence"][0])
        self.assertEqual(_fact(record, "sm_count")["label"], "unavailable")
        self.assertEqual(record["evidence_completeness"]["verified"], 0)
        flags = set(record["data_quality"]["flags"])
        self.assertIn("sm_count_not_recorded", flags)
        self.assertIn("compiler_metadata_not_persisted", flags)
        self.assertIn("kernel_source_not_hashed", flags)

    def test_missing_metadata_records_correspondence_gap(self):
        record = explain_experiment(self.save_live(metadata=False))
        flags = set(record["data_quality"]["flags"])
        self.assertIn("compiler_metadata_not_persisted", flags)
        cause = _cause(record, "resource_pressure", "fused_single")
        self.assertEqual(cause["status"], "unknown")


class TestCorrectnessFailure(LiveRecordBase):
    def test_failed_correctness_blocks_verified_and_the_claim(self):
        record = explain_experiment(self.save_live(allclose=False))
        validate_record(record)
        self.assertEqual(_cause(record, "launch_geometry", "fused_single")["status"], "unknown")
        self.assertEqual(record["evidence_completeness"]["verified"], 0)
        self.assertEqual(record["verdict"]["class"], "inconclusive")
        for comparison in record["comparisons"]:
            self.assertEqual(comparison["class"], "inconclusive")
        self.assertIn("Correctness failed", record["verdict"]["text"])


class TestSingleStrategy(LiveRecordBase):
    def test_single_strategy_record_has_no_block_causes(self):
        record = explain_experiment(self.save_live(include_block=False))
        validate_record(record)
        paths = {row["path"] for row in record["strategy_rows"]}
        self.assertEqual(paths, {"pytorch_eager", "fused_single"})
        self.assertEqual(
            {c["subject_path"] for c in record["causes"]}, {"fused_single"}
        )
        self.assertEqual(len(record["causes"]), 8)


class TestComparisonRule(unittest.TestCase):
    def test_overlapping_intervals_are_parity_even_with_a_large_median_ratio(self):
        baseline = {"median_ms": 1.0, "p10_ms": 0.9, "p90_ms": 1.1, "n": 20}
        candidate = {"median_ms": 0.8, "p10_ms": 1.0, "p90_ms": 1.2, "n": 20}
        cls, spread, dispersion = classify_ratio(1.25, baseline, candidate)
        self.assertEqual(cls, "parity")
        self.assertEqual(dispersion, "p10_p90_interval")
        self.assertEqual(len(spread), 2)

    def test_disjoint_intervals_follow_the_median(self):
        baseline = {"median_ms": 1.0, "p10_ms": 0.9, "p90_ms": 1.1, "n": 20}
        faster = {"median_ms": 0.5, "p10_ms": 0.45, "p90_ms": 0.55, "n": 20}
        slower = {"median_ms": 2.0, "p10_ms": 1.8, "p90_ms": 2.2, "n": 20}
        self.assertEqual(classify_ratio(2.0, baseline, faster)[0], "candidate_faster")
        self.assertEqual(classify_ratio(0.5, baseline, slower)[0], "candidate_slower")

    def test_few_samples_fall_back_to_the_declared_median_band(self):
        baseline = {"median_ms": 1.0, "p10_ms": None, "p90_ms": None, "n": 5}
        candidate = {"median_ms": 0.99, "p10_ms": None, "p90_ms": None, "n": 5}
        cls, spread, dispersion = classify_ratio(1.01, baseline, candidate)
        self.assertEqual(cls, "parity")
        self.assertIsNone(spread)
        self.assertEqual(dispersion, "insufficient_samples")
        self.assertEqual(classify_ratio(1.021, baseline, candidate)[0], "candidate_faster")
        self.assertEqual(classify_ratio(0.979, baseline, candidate)[0], "candidate_slower")

    def test_band_edges_are_parity(self):
        baseline = {"median_ms": 1.0, "p10_ms": None, "p90_ms": None, "n": 2}
        candidate = {"median_ms": 1.0, "p10_ms": None, "p90_ms": None, "n": 2}
        self.assertEqual(classify_ratio(1.02, baseline, candidate)[0], "parity")
        self.assertEqual(classify_ratio(0.98, baseline, candidate)[0], "parity")


class TestHistoricalRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if store.get_experiment(12) is None:
            raise unittest.SkipTest("experiment 12 is not present in the store")

    def test_experiment_12_matches_the_expected_table(self):
        record = explain_experiment(12)
        validate_record(record)
        expected = {
            "launch_geometry": "unknown",
            "projection_recomputation": "suspected",
            "intermediate_traffic": "inferred",
            "resource_pressure": "unknown",
            "achieved_occupancy": "unknown",
            "launch_overhead": "unknown",
            "precision_mode": "unknown",
            "cache_behaviour": "unknown",
        }
        for cause_id, status in expected.items():
            self.assertEqual(
                _cause(record, cause_id, "fused_single")["status"], status, cause_id
            )
        self.assertEqual(record["generation_mode"], "historical")
        self.assertEqual(record["evidence_completeness"]["verified"], 0)
        self.assertEqual(record["verdict"]["class"], "parity")

    def test_repeat_experiments_are_separate_records(self):
        records = {experiment_id: explain_experiment(experiment_id) for experiment_id in (12, 13, 14)}
        self.assertEqual(len({r["explanation_id"] for r in records.values()}), 3)
        self.assertEqual(records[12]["verdict"]["class"], "parity")
        self.assertEqual(records[13]["verdict"]["class"], "candidate_slower")
        self.assertEqual(records[14]["verdict"]["class"], "parity")
        for experiment_id, record in records.items():
            self.assertEqual(record["experiment_id"], experiment_id)

    def test_flagged_baselines_make_no_performance_claim(self):
        for experiment_id in (7, 8, 11):
            record = explain_experiment(experiment_id)
            validate_record(record)
            self.assertEqual(record["data_quality"]["baseline_stability"], "anomalous")
            self.assertIn("baseline_suspect", record["data_quality"]["flags"])
            self.assertEqual(record["verdict"]["class"], "inconclusive")
            self.assertIn("flagged anomalous", record["verdict"]["text"])

    def test_non_optimization_records_are_out_of_scope(self):
        if store.get_experiment(4) is None:
            self.skipTest("experiment 4 is not present in the store")
        with self.assertRaises(ExplanationError):
            explain_experiment(4)

    def test_engine_and_phase1_builder_agree_on_experiment_12(self):
        phase1 = build_historical_explanation(12)
        phase3 = explain_experiment(12)
        phase1_status = {
            (c["cause_id"], c["subject_path"]): c["status"] for c in phase1["causes"]
        }
        phase3_status = {
            (c["cause_id"], c["subject_path"]): c["status"] for c in phase3["causes"]
        }
        self.assertEqual(phase1_status, phase3_status)
        self.assertEqual(phase1["verdict"]["class"], phase3["verdict"]["class"])


if __name__ == "__main__":
    unittest.main()
