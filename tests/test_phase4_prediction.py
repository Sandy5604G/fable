"""Phase 4: prediction registration, evaluation and reliability metrics.

Live-mode fixtures are synthetic records written through ``store.save_experiment``
with the Phase 2 evidence shape, exactly as in the Phase 3 suite. They are test
fixtures, not reported measurements. The real store is never touched.
"""

from __future__ import annotations

import inspect
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

from fable import store
from fable.benchmark.harness import environment_snapshot
from fable.config import settings
from fable.core import identity
from fable.explanation import explain_experiment, validate_record
from fable.explanation.schema import prediction_hash
from fable.prediction import (
    LEARNED_MODEL,
    PredictionError,
    classify_temporal,
    evaluate_prediction,
    explanation_entries,
    list_predictions,
    predict_historical,
    predict_learned,
    predict_rules,
    prediction_metrics,
    register_prediction,
)

DIMS = {"M": 8, "K": 2048, "H": 2048, "N": 1024}
CONFIG = {"BLOCK_M": 16, "BLOCK_N": 256, "BLOCK_H": 64, "BLOCK_K": 16, "num_warps": 4, "num_stages": 3}
WORKLOAD = {"model_class": "GeluMLP", "dims": DIMS, "dtype": "float32", "activation": "gelu", "gated": False}
FINGERPRINT = "f" * 64
ENVIRONMENT = {
    "schema": "fable.benchmark.environment/1",
    "revision": 2,
    "gpu_name": "NVIDIA GeForce RTX 2050",
    "gpu_vendor": "NVIDIA",
    "compute_capability": "8.6",
    "driver_version": "581.29",
    "gpu_multiprocessor_count": 16,
    "cuda_available": True,
    "hardware_fingerprint": FINGERPRINT,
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


def _evidence(strategy, path, *, median, p10, p90, n, first_call, correctness, kernels, geometry, config=None):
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


def _target(**overrides):
    target = {
        "M": 8, "K": 2048, "H": 2048, "N": 1024,
        "dtype": "float32", "kernel": "fused_mlp",
        "strategy": "fused_single", "config": dict(CONFIG),
        "hardware_fingerprint": FINGERPRINT,
    }
    target.update(overrides)
    return target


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
                    "fused_mlp", source_hash=source_hash,
                    metadata={"n_regs": 83, "n_spills": 0, "shared_memory_bytes": 16384,
                              "num_warps": 4, "num_stages": 3} if metadata else None,
                )],
                geometry={
                    "available": True, "grid": [1, 4], "programs": 4, "n_tiles": 4,
                    "block_m": 16, "block_n": 256,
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
        return store.save_experiment(
            kind="optimize", kernel="fused_mlp", strategy="grid", workload=WORKLOAD,
            config=CONFIG,
            result={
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
            },
            correctness=correctness,
            environment=environment,
            evidence=rows,
        )

    def register(self, *, direction="slower", mechanisms=None, method="manual",
                 predicted_ms=None, historical=False, target=None, confidence="low",
                 registered_by="test", registered_at=None):
        return register_prediction(
            target=target or _target(),
            predicted_direction=direction,
            predicted_mechanisms=dict(mechanisms or {}),
            confidence=confidence,
            confidence_basis="test basis",
            registered_by=registered_by,
            method=method,
            predicted_steady_ms=predicted_ms,
            registered_at=registered_at,
            historical=historical,
        )


class TestTemporalClassification(unittest.TestCase):
    def test_boundaries_and_unverified_inputs(self):
        self.assertEqual(classify_temporal("2026-11-24T05:00:00+00:00", "2026-11-24T06:00:00+00:00"), "pre_run")
        self.assertEqual(classify_temporal("2026-11-24T06:00:00+00:00", "2026-11-24T06:00:00+00:00"), "post_hoc")
        self.assertEqual(classify_temporal("2026-11-24T07:00:00+00:00", "2026-11-24T06:00:00+00:00"), "post_hoc")
        self.assertEqual(classify_temporal(None, "2026-11-24T06:00:00+00:00"), "timing_unverified")
        self.assertEqual(classify_temporal("not-a-time", "2026-11-24T06:00:00+00:00"), "timing_unverified")
        self.assertEqual(classify_temporal("2026-11-24T05:00:00", "2026-11-24T06:00:00+00:00"), "timing_unverified")


class TestRegistration(LiveRecordBase):
    def test_registration_is_sealed_and_persisted(self):
        registration = self.register(mechanisms={"projection_recomputation": "four N-tiles"})
        prediction = registration["prediction"]
        self.assertEqual(prediction["hash"], prediction_hash(prediction))
        stored = store.get_prediction(prediction["prediction_id"])
        self.assertIsNotNone(stored)
        self.assertEqual(stored["registration"]["prediction"]["hash"], prediction["hash"])
        self.assertEqual(stored["registration"]["context"]["method"], "manual")
        self.assertIn("rules_hash", stored["registration"]["context"])

    def test_rows_are_append_only(self):
        prediction_id = self.register()["prediction"]["prediction_id"]
        with closing(sqlite3.connect(store.db_path())) as conn:
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("UPDATE predictions SET payload_json = '{}' WHERE prediction_id = ?", (prediction_id,))
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("DELETE FROM predictions WHERE prediction_id = ?", (prediction_id,))

    def test_invalid_fields_are_refused(self):
        with self.assertRaises(PredictionError):
            self.register(direction="much_faster")
        with self.assertRaises(PredictionError):
            self.register(confidence="certain")
        with self.assertRaises(PredictionError):
            self.register(method="oracle")
        with self.assertRaises(PredictionError):
            self.register(predicted_ms=-1.0)
        with self.assertRaises(PredictionError):
            self.register(historical=True)
        with self.assertRaises(PredictionError):
            self.register(target=_target(strategy="pytorch_eager"))
        with self.assertRaises(PredictionError):
            self.register(target=_target(M=0))
        with self.assertRaises(PredictionError):
            self.register(target={**_target(), "experiment_id": 3})

    def test_duplicate_unevaluated_registration_is_refused(self):
        first = self.register()
        with self.assertRaises(PredictionError):
            self.register()
        self.assertEqual(len(list_predictions()), 1)
        self.assertIsNotNone(first["prediction"]["prediction_id"])

    def test_registration_has_no_measurement_or_explanation_inputs(self):
        parameters = set(inspect.signature(register_prediction).parameters)
        for forbidden in ("result", "measurements", "samples", "explanation", "record", "verdict"):
            self.assertNotIn(forbidden, parameters)


class TestEvaluation(LiveRecordBase):
    def test_matching_pre_run_prediction_is_scored(self):
        registration = self.register(direction="slower",
                                     mechanisms={"launch_geometry": "four programs"})
        experiment_id = self.save_live()
        evaluation = evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)

        self.assertEqual(evaluation["temporal_classification"], "pre_run")
        self.assertTrue(evaluation["scorable"])
        self.assertEqual(evaluation["direction"]["actual"], "slower")
        self.assertEqual(evaluation["direction"]["agreement"], "match")
        self.assertEqual(evaluation["mechanisms"][0]["cause_status"], "verified")
        self.assertTrue(evaluation["mechanisms"][0]["supported"])
        self.assertEqual(evaluation["cause_agreement"], "supported")
        self.assertIsNotNone(evaluation["phase1_evaluation"])

        metrics = prediction_metrics()
        self.assertEqual(metrics["direction"]["scored"], 1)
        self.assertEqual(metrics["direction"]["matches"], 1)
        self.assertEqual(metrics["direction"]["accuracy"], 1.0)
        self.assertEqual(metrics["direction"]["prediction_ids"], [registration["prediction"]["prediction_id"]])
        self.assertEqual(metrics["reliability"]["status"], "insufficient_sample")

    def test_mismatch_is_counted_as_a_miss(self):
        registration = self.register(direction="faster")
        evaluation = evaluate_prediction(registration["prediction"]["prediction_id"], self.save_live())
        self.assertEqual(evaluation["direction"]["agreement"], "mismatch")
        self.assertTrue(evaluation["scorable"])
        self.assertEqual(prediction_metrics()["direction"]["accuracy"], 0.0)

    def test_uncertain_prediction_abstains_instead_of_scoring(self):
        registration = self.register(direction="uncertain")
        evaluation = evaluate_prediction(registration["prediction"]["prediction_id"], self.save_live())
        self.assertEqual(evaluation["excluded_reason"], "uncertain_prediction")
        self.assertEqual(evaluation["unknown_handling"], "correctly_abstained")
        self.assertFalse(evaluation["scorable"])
        metrics = prediction_metrics()
        self.assertEqual(metrics["direction"]["scored"], 0)
        self.assertIsNone(metrics["direction"]["accuracy"])
        self.assertIn(registration["prediction"]["prediction_id"], metrics["direction"]["abstentions"])

    def test_failed_correctness_invalidates_the_comparison(self):
        registration = self.register(direction="slower")
        evaluation = evaluate_prediction(registration["prediction"]["prediction_id"], self.save_live(allclose=False))
        self.assertEqual(evaluation["excluded_reason"], "correctness_failed")
        self.assertFalse(evaluation["correctness_ok"])
        self.assertEqual(prediction_metrics()["direction"]["scored"], 0)

    def test_post_hoc_registration_is_excluded(self):
        experiment_id = self.save_live()
        registration = self.register(direction="slower")
        evaluation = evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)
        self.assertEqual(evaluation["temporal_classification"], "post_hoc")
        self.assertEqual(evaluation["excluded_reason"], "post_hoc")
        self.assertTrue(evaluation["phase1_evaluation"]["post_hoc"])
        metrics = prediction_metrics()
        self.assertEqual(metrics["sample"]["post_hoc"], 1)
        self.assertEqual(metrics["exclusions"]["post_hoc"]["n"], 1)
        self.assertEqual(metrics["direction"]["scored"], 0)

    def test_historical_fixture_is_labelled_and_excluded(self):
        experiment_id = self.save_live()
        registration = self.register(historical=True, method="historical_fixture")
        self.assertTrue(registration["context"]["historical_label"])
        evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)
        metrics = prediction_metrics()
        self.assertEqual(metrics["sample"]["historical_label"], 1)
        self.assertEqual(metrics["direction"]["scored"], 0)

    def test_mechanism_without_evidence_is_not_supported(self):
        registration = self.register(
            mechanisms={"launch_geometry": "four programs", "resource_pressure": "registers"}
        )
        evaluation = evaluate_prediction(registration["prediction"]["prediction_id"], self.save_live())
        by_id = {item["mechanism_id"]: item for item in evaluation["mechanisms"]}
        self.assertTrue(by_id["launch_geometry"]["supported"])
        self.assertFalse(by_id["resource_pressure"]["supported"])
        self.assertIn(by_id["resource_pressure"]["cause_status"], ("unknown", "not_present"))
        self.assertEqual(evaluation["cause_agreement"], "not_evaluable")

    def test_magnitude_error_is_reported_separately(self):
        registration = self.register(direction="slower", predicted_ms=0.45)
        evaluation = evaluate_prediction(registration["prediction"]["prediction_id"], self.save_live(single_median=0.90))
        magnitude = evaluation["magnitude"]
        self.assertTrue(magnitude["evaluated"])
        self.assertAlmostEqual(magnitude["ratio_error"], 0.5)
        self.assertEqual(prediction_metrics()["magnitude"]["n"], 1)

    def test_missing_latency_prediction_is_not_an_error(self):
        registration = self.register()
        evaluation = evaluate_prediction(registration["prediction"]["prediction_id"], self.save_live())
        self.assertFalse(evaluation["magnitude"]["evaluated"])
        self.assertIsNone(evaluation["magnitude"]["ratio_error"])
        self.assertIn("no steady-state latency", evaluation["magnitude"]["reason"])

    def test_evaluation_is_single_use(self):
        registration = self.register()
        experiment_id = self.save_live()
        evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)
        with self.assertRaises(PredictionError):
            evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)

    def test_hardware_mismatch_is_refused(self):
        registration = self.register(target=_target(hardware_fingerprint="a" * 64))
        experiment_id = self.save_live()
        with self.assertRaises(PredictionError):
            evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)

    def test_unmeasured_strategy_is_refused(self):
        registration = self.register(target=_target(strategy="block_pipeline"))
        experiment_id = self.save_live(include_block=False)
        with self.assertRaises(PredictionError):
            evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)

    def test_workload_mismatch_is_refused(self):
        registration = self.register(target=_target(M=16))
        experiment_id = self.save_live()
        with self.assertRaises(PredictionError):
            evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)

    def test_unmeasured_experiment_is_refused(self):
        registration = self.register()
        experiment_id = store.save_experiment(
            kind="optimize", kernel="fused_mlp", workload=WORKLOAD,
            result={"speedup": None}, environment=ENVIRONMENT,
        )
        with self.assertRaises(PredictionError):
            evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)
        self.assertIsNone(store.get_evaluation(registration["prediction"]["prediction_id"]))

    def test_new_registration_is_allowed_after_evaluation(self):
        first = self.register()
        experiment_id = self.save_live()
        evaluate_prediction(first["prediction"]["prediction_id"], experiment_id)
        second = self.register()
        second_experiment = self.save_live()
        evaluation = evaluate_prediction(second["prediction"]["prediction_id"], second_experiment)
        self.assertEqual(evaluation["temporal_classification"], "pre_run")
        self.assertEqual(prediction_metrics()["direction"]["scored"], 2)


class TestLeakageAndCompatibility(LiveRecordBase):
    def test_predictions_attach_to_a_phase1_record(self):
        registration = self.register(direction="slower")
        experiment_id = self.save_live()
        evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)
        record = explain_experiment(experiment_id)
        record["predictions"] = explanation_entries(experiment_id)
        validate_record(record)
        self.assertEqual(len(record["predictions"]), 1)
        self.assertFalse(record["predictions"][0]["evaluation"]["post_hoc"])

    def test_timing_unverified_evaluations_are_not_attached(self):
        # A registration with an unparsable timestamp is refused, but a naive
        # timestamp is accepted and cannot be ordered against the run's aware
        # timestamp: the evaluation exists yet stays out of the record.
        registration = self.register(registered_at="2020-01-01T00:00:00")
        experiment_id = self.save_live()
        evaluation = evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)
        self.assertEqual(evaluation["temporal_classification"], "timing_unverified")
        self.assertEqual(evaluation["excluded_reason"], "timing_unverified")
        self.assertIsNone(evaluation["phase1_evaluation"])
        self.assertEqual(explanation_entries(experiment_id), [])
        self.assertEqual(prediction_metrics()["sample"]["timing_unverified"], 1)

    def test_rules_predictor_cannot_read_the_store(self):
        with mock.patch("fable.prediction.rules.store.list_experiments", side_effect=AssertionError("leak")):
            spec = predict_rules(target=_target(), sm_count=16)
        self.assertEqual(spec["predicted_direction"], "slower")
        self.assertEqual(spec["rule_id"], "tile_recomputation")

    def test_evaluating_does_not_rewrite_the_prediction(self):
        registration = self.register()
        prediction_id = registration["prediction"]["prediction_id"]
        before = store.get_prediction(prediction_id)["registration"]
        evaluate_prediction(prediction_id, self.save_live())
        after = store.get_prediction(prediction_id)["registration"]
        self.assertEqual(json.dumps(before, sort_keys=True), json.dumps(after, sort_keys=True))

    def test_explanations_never_feed_a_registration(self):
        with self.assertRaises(TypeError):
            register_prediction(
                target=_target(),
                predicted_direction="slower",
                predicted_mechanisms={},
                confidence="low",
                confidence_basis="x",
                registered_by="test",
                method="manual",
                explanation={"verdict": "candidate_slower"},
            )


class TestRules(LiveRecordBase):
    def test_tile_recomputation_rule(self):
        spec = predict_rules(target=_target(), sm_count=None)
        self.assertEqual(spec["predicted_direction"], "slower")
        self.assertEqual(spec["rule_id"], "tile_recomputation")
        self.assertIn("projection_recomputation", spec["predicted_mechanisms"])
        self.assertTrue(spec["limitations"])

    def test_underfill_is_named_when_the_sm_count_is_known(self):
        spec = predict_rules(target=_target(M=8, N=256, config={"BLOCK_M": 16, "BLOCK_N": 256}), sm_count=16)
        self.assertEqual(spec["rule_id"], "grid_underfill")
        self.assertIn("launch_geometry", spec["predicted_mechanisms"])

    def test_block_pipeline_rule_abstains(self):
        spec = predict_rules(target=_target(strategy="block_pipeline"), sm_count=16)
        self.assertEqual(spec["predicted_direction"], "uncertain")
        self.assertEqual(spec["rule_id"], "materialised_traffic")

    def test_missing_configuration_abstains(self):
        spec = predict_rules(target=_target(config={}), sm_count=16)
        self.assertEqual(spec["predicted_direction"], "uncertain")
        self.assertIsNone(spec["rule_id"])

    def test_learned_stage_is_not_started(self):
        self.assertFalse(LEARNED_MODEL["available"])
        with self.assertRaises(PredictionError):
            predict_learned(target=_target())


class TestHistoricalPredictor(TempDataDir):
    def _seed(self, count, candidate):
        ids = []
        for _ in range(count):
            ids.append(
                store.save_experiment(
                    kind="optimize", kernel="fused_mlp", workload=WORKLOAD,
                    result={"baseline_median_ms": 0.30, "strategies": {"single_kernel": candidate}},
                    environment={"hardware_fingerprint": FINGERPRINT},
                )
            )
        return ids

    def test_insufficient_comparable_runs(self):
        self._seed(2, 0.30)
        result = predict_historical(target=_target())
        self.assertFalse(result["available"])
        self.assertEqual(result["n"], 2)
        self.assertIn("required", result["reason"])

    def test_median_direction_and_flagged_exclusion(self):
        self._seed(6, 0.30)
        store.save_experiment(
            kind="optimize", kernel="fused_mlp", workload=WORKLOAD,
            result={"baseline_median_ms": 4.00, "strategies": {"single_kernel": 4.00}},
            environment={"hardware_fingerprint": FINGERPRINT},
        )
        result = predict_historical(target=_target())
        self.assertTrue(result["available"])
        self.assertEqual(result["n"], 6, "the flagged baseline is excluded from the group")
        self.assertEqual(result["predicted_direction"], "parity")
        self.assertAlmostEqual(result["median_ratio"], 1.0)

    def test_unknown_hardware_target_does_not_borrow_known_group(self):
        self._seed(6, 0.30)
        result = predict_historical(target=_target(hardware_fingerprint=None))
        self.assertFalse(result["available"])
        self.assertEqual(result["n"], 0)


class TestStoreAndMetrics(LiveRecordBase):
    def test_integrity_report_counts_predictions(self):
        registration = self.register()
        evaluate_prediction(registration["prediction"]["prediction_id"], self.save_live())
        report = store.integrity_report()
        self.assertEqual(report["predictions"], 1)
        self.assertEqual(report["prediction_evaluations"], 1)
        self.assertEqual(report["schema_versions"], [1, 2, 3, 4])
        self.assertEqual(report["pending_migrations"], [])

    def test_metrics_trace_every_aggregate_to_ids(self):
        first = self.register()
        evaluate_prediction(first["prediction"]["prediction_id"], self.save_live())
        second = self.register()
        evaluate_prediction(second["prediction"]["prediction_id"], self.save_live())
        metrics = prediction_metrics()
        self.assertEqual(metrics["sample"]["registered"], 2)
        self.assertEqual(metrics["sample"]["evaluated"], 2)
        self.assertEqual(metrics["sample"]["unevaluated"], 0)
        self.assertEqual(len(metrics["direction"]["prediction_ids"]), 2)
        self.assertEqual(metrics["breakdowns"]["by_strategy"]["fused_single"]["n"], 2)
        self.assertEqual(metrics["breakdowns"]["by_method"]["manual"]["n"], 2)
        self.assertEqual(metrics["calibration"]["low"]["n"], 2)
        self.assertEqual(metrics["reliability"]["status"], "insufficient_sample")


if __name__ == "__main__":
    unittest.main()
