"""Contract tests for ``fable.explanation/1`` (Phase 1).

Run with either:
    python -m unittest discover -s tests -p "test_explanation_contract.py"
    pytest tests/test_explanation_contract.py
"""

from __future__ import annotations

import copy
import unittest
import uuid
from datetime import datetime, timedelta

from fable import store
from fable.explanation import (
    MODEL_VERSION,
    ExplanationError,
    build_historical_explanation,
    rules_hash,
    validate_record,
)
from fable.explanation.models import Prediction
from fable.explanation.schema import canonical_json, prediction_hash


def _cause(record, cause_id, path):
    return next(
        c for c in record["causes"]
        if c["cause_id"] == cause_id and c["subject_path"] == path
    )


def _fact(record, key):
    return next(f for f in record["facts"] if f["key"] == key)


def _attach_prediction(record, *, registered_at, post_hoc):
    target = {axis: _fact(record, axis.lower())["value"] for axis in ("M", "K", "H", "N")}
    prediction = Prediction(
        prediction_id=str(uuid.uuid4()),
        target={**target, "dtype": "float32", "strategy": "fused_single"},
        predicted_direction="slower",
        predicted_mechanisms={"grid_programs": 4},
        confidence="medium",
        confidence_basis="test fixture",
        registered_at=registered_at,
        registered_by="test",
    ).as_dict()
    record["predictions"].append({
        "prediction": prediction,
        "evaluation": {
            "evaluation_id": str(uuid.uuid4()),
            "prediction_id": prediction["prediction_id"],
            "experiment_id": record["experiment_id"],
            "direction_agreement": "match",
            "mechanism_agreement": [],
            "cause_agreement": "not_evaluable",
            "unknown_handling": "not_applicable",
            "post_hoc": post_hoc,
            "ratio_error": None,
            "evaluated_at": datetime.now().astimezone().isoformat(),
            "evaluator_version": MODEL_VERSION,
        },
    })
    return prediction["prediction_id"]


class ContractTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if store.get_experiment(12) is None:
            raise unittest.SkipTest("experiment 12 is not present in the store")
        cls.record = build_historical_explanation(12)

    def setUp(self):
        self.rec = copy.deepcopy(self.record)


class TestSchema(ContractTestCase):
    def test_rules_hash_is_stable_hex(self):
        value = rules_hash()
        self.assertEqual(value, rules_hash())
        self.assertRegex(value, r"^[0-9a-f]{64}$")

    def test_canonical_json_rejects_nan(self):
        with self.assertRaises(ValueError):
            canonical_json({"x": float("nan")})

    def test_prediction_hash_detects_tampering(self):
        sealed = Prediction(
            prediction_id=str(uuid.uuid4()),
            target={"M": 8, "K": 2048, "H": 2048, "N": 1024, "strategy": "fused_single"},
            predicted_direction="slower",
            predicted_mechanisms={"n_tiles": 4},
            confidence="medium",
            confidence_basis="fixture",
            registered_at="2026-11-13T00:00:00+00:00",
            registered_by="test",
        ).as_dict()
        self.assertEqual(sealed["hash"], prediction_hash(sealed))
        sealed["predicted_direction"] = "faster"
        self.assertNotEqual(sealed["hash"], prediction_hash(sealed))


class TestFixtureRecord(ContractTestCase):
    def test_record_validates(self):
        validate_record(self.rec)

    def test_geometry_and_ratios_match_the_stored_run(self):
        self.assertEqual(_fact(self.rec, "grid_x")["value"], 1)
        self.assertEqual(_fact(self.rec, "grid_y")["value"], 4)
        self.assertEqual(_fact(self.rec, "grid_programs")["value"], 4)
        self.assertEqual(_fact(self.rec, "n_tiles")["value"], 4)
        ratios = {c["candidate_path"]: c["ratio"] for c in self.rec["comparisons"]}
        self.assertAlmostEqual(ratios["fused_single"], 0.3130, places=3)
        self.assertAlmostEqual(ratios["block_pipeline"], 0.9912, places=3)

    def test_historical_record_claims_no_verified_cause(self):
        self.assertEqual(self.rec["evidence_completeness"]["verified"], 0)
        launch = _cause(self.rec, "launch_geometry", "fused_single")
        self.assertEqual(launch["status"], "unknown")
        recompute = _cause(self.rec, "projection_recomputation", "fused_single")
        self.assertEqual(recompute["status"], "suspected")
        traffic = _cause(self.rec, "intermediate_traffic", "fused_single")
        self.assertEqual(traffic["status"], "inferred")

    def test_missing_hardware_facts_stay_null(self):
        for key in ("sm_count", "kernel_source_hash", "n_regs", "launch_overhead_ms"):
            fact = _fact(self.rec, key)
            self.assertIsNone(fact["value"])
            self.assertEqual(fact["label"], "unavailable")
            self.assertTrue(fact["reason"])

    def test_block_pipeline_recomputation_is_omitted_not_unknown(self):
        omitted = {(o["cause_id"], o["subject_path"]) for o in self.rec["omitted_causes"]}
        self.assertIn(("projection_recomputation", "block_pipeline"), omitted)
        with self.assertRaises(StopIteration):
            _cause(self.rec, "projection_recomputation", "block_pipeline")

    def test_data_quality_flags_the_gaps(self):
        flags = set(self.rec["data_quality"]["flags"])
        self.assertIn("sm_count_not_recorded", flags)
        self.assertIn("compiler_metadata_not_persisted", flags)
        self.assertTrue(self.rec["data_quality"]["historical_record"])


class TestLabelGates(ContractTestCase):
    def test_verified_cannot_cite_unavailable_fact(self):
        launch = _cause(self.rec, "launch_geometry", "fused_single")
        launch["status"] = "verified"
        launch["attribution"] = "not_isolated"
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_verified_requires_every_required_fact(self):
        launch = _cause(self.rec, "launch_geometry", "fused_single")
        launch["status"] = "verified"
        launch["attribution"] = "not_isolated"
        launch["evidence"] = ["grid_x", "grid_y", "grid_programs", "block_m", "block_n"]
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_inferred_needs_an_estimated_fact(self):
        traffic = _cause(self.rec, "intermediate_traffic", "fused_single")
        traffic["evidence"] = ["m", "h"]
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_suspected_needs_hypothesis_and_counter_test(self):
        recompute = _cause(self.rec, "projection_recomputation", "fused_single")
        recompute["counter_test"] = None
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_unknown_needs_a_missing_evidence_reason(self):
        precision = _cause(self.rec, "precision_mode", "fused_single")
        precision["missing_evidence"] = []
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_contribution_is_forbidden_in_v1(self):
        _cause(self.rec, "projection_recomputation", "fused_single")["contribution"] = 0.6
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_verdict_cannot_reference_a_suspected_cause(self):
        self.rec["verdict"]["references"] = ["projection_recomputation"]
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)


class TestRecordRejection(ContractTestCase):
    def test_unknown_cause_id(self):
        _cause(self.rec, "precision_mode", "fused_single")["cause_id"] = "gpu_clock"
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_unknown_fact_label(self):
        _fact(self.rec, "m")["label"] = "guessed"
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_null_value_requires_unavailable_label(self):
        _fact(self.rec, "m")["value"] = None
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_ratio_must_equal_steady_state_medians(self):
        self.rec["comparisons"][0]["ratio"] = 5.0
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_ratio_cannot_come_from_first_call(self):
        self.rec["comparisons"][0]["ratio_source"] = "first_call"
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_block_pipeline_requires_fused_mlp(self):
        self.rec["kernel"] = "matmul_gelu"
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_unknown_top_level_key(self):
        self.rec["extra"] = 1
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_evidence_completeness_must_match(self):
        self.rec["evidence_completeness"]["unknown"] += 1
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)


class TestPredictionImmutability(ContractTestCase):
    def test_post_hoc_flag_is_computed_not_asserted(self):
        started = datetime.fromisoformat(self.rec["run_started_at"])
        late = (started + timedelta(days=1)).isoformat()
        _attach_prediction(self.rec, registered_at=late, post_hoc=True)
        validate_record(self.rec)

        self.rec["predictions"][0]["evaluation"]["post_hoc"] = False
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)

    def test_prediction_before_the_run_is_not_post_hoc(self):
        started = datetime.fromisoformat(self.rec["run_started_at"])
        early = (started - timedelta(hours=1)).isoformat()
        _attach_prediction(self.rec, registered_at=early, post_hoc=False)
        validate_record(self.rec)

    def test_tampered_prediction_hash_is_rejected(self):
        started = datetime.fromisoformat(self.rec["run_started_at"])
        early = (started - timedelta(hours=1)).isoformat()
        _attach_prediction(self.rec, registered_at=early, post_hoc=False)
        self.rec["predictions"][0]["prediction"]["predicted_direction"] = "faster"
        with self.assertRaises(ExplanationError):
            validate_record(self.rec)


if __name__ == "__main__":
    unittest.main()
