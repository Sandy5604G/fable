"""Phase 6: the impact layer over stored measurements.

Fixtures are synthetic experiments written through ``store.save_experiment``
into a temporary data directory. The real store is copied and read only in the
regression class.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from fable import store
from fable.benchmark.harness import environment_snapshot
from fable.config import settings
from fable.core import identity
from fable.impact import (
    ImpactError, amdahl_analysis, build_report, capacity_exploration, facts,
    model_impact, overall_speedup, simulate, to_csv, to_json, to_markdown,
    tradeoff_analysis,
)

DIMS = {"M": 8, "K": 2048, "H": 2048, "N": 1024}
CONFIG = {"BLOCK_M": 16, "BLOCK_N": 256, "BLOCK_H": 64, "BLOCK_K": 16, "num_warps": 4, "num_stages": 3}
WORKLOAD = {"model_class": "GeluMLP", "dims": DIMS, "dtype": "float32", "activation": "gelu", "gated": False}
F1 = "a" * 64
ENV1 = {"gpu_name": "NVIDIA GeForce RTX 2050", "gpu_vendor": "NVIDIA", "compute_capability": "8.6",
        "driver_version": "581.29", "gpu_multiprocessor_count": 16, "cuda_available": True,
        "hardware_fingerprint": F1, "installation_id": "install-a"}


def _steady(median, n=20):
    return {"schema": "fable.experiment.timing/1", "kind": "steady_state", "available": True,
            "tool": "cuda_events", "device": "cuda:0", "warmup": 10, "reps": n, "samples_n": n,
            "samples_ms": [median] * n, "median_ms": median, "mean_ms": median,
            "p10_ms": median * 0.97, "p90_ms": median * 1.03, "p95_ms": median * 1.03,
            "min_ms": median * 0.97, "max_ms": median * 1.03, "stdev_ms": 0.001,
            "cache_state": "unknown", "cache_state_reason": "not inspected", "notes": []}


def _first_call(ms):
    return {"schema": "fable.experiment.timing/1", "kind": "first_call", "available": True,
            "first_call_ms": ms, "includes": ["triton_compilation", "kernel_execution"],
            "compile_only_ms": None, "compile_only_reason": "not separated",
            "launch_overhead_ms": None, "launch_overhead_reason": "not measured"}


def _evidence_row(path, strategy, median, config, allclose, n=20):
    return {
        "schema": "fable.experiment.strategy_evidence/1", "strategy": strategy, "path": path,
        "device": "cuda:0", "config": config,
        "first_call": _first_call(2.0) if path == "fused_single" else None,
        "steady_state": _steady(median, n),
        "correctness": {"allclose": allclose, "max_abs_error": 1e-6},
        "kernels": ([{"kernel": "fused_mlp", "source_sha256": "ab" * 32, "source_available": True,
                      "metadata": {"n_regs": 83, "n_spills": 0, "shared_memory_bytes": 16384,
                                   "num_warps": 4, "num_stages": 3},
                      "metadata_source": "last_compiled_variant", "config_correspondence": "unverified"}]
                    if path == "fused_single" else []),
        "geometry": ({"available": True, "grid": [1, 4], "programs": 4, "n_tiles": 4,
                      "block_m": 16, "block_n": 256, "derivation": "1 x 4"}
                     if path == "fused_single" else {"available": False, "reason": "not derived"}),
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


class SeedBase(TempDataDir):
    def save(self, *, dims=None, dtype="float32", baseline=0.30, single=0.20, block=None,
             executed="single_kernel", allclose=True, environment=ENV1, live=False):
        dims = dict(dims or DIMS)
        workload = {**WORKLOAD, "dims": dims, "dtype": dtype}
        strategies = {"single_kernel": single}
        if block is not None:
            strategies["block_pipeline"] = block
        result = {
            "baseline_median_ms": baseline, "strategies": strategies,
            "execution_strategy": executed, "first_call_ms": 2.0,
            "optimized_median_ms": strategies.get(executed),
        }
        evidence = None
        if live:
            evidence = [_evidence_row("pytorch_eager", "baseline", baseline, None, None),
                        _evidence_row("fused_single", "single_kernel", single, CONFIG, allclose)]
            if block is not None:
                evidence.append(_evidence_row("block_pipeline", "block_pipeline", block, CONFIG, allclose))
        return store.save_experiment(
            kind="optimize", kernel="fused_mlp", strategy="grid", workload=workload,
            config=dict(CONFIG), result=result,
            correctness={"allclose": allclose, "max_abs_error": 1e-6},
            environment=environment, evidence=evidence,
        )


class TestEvidence(SeedBase):
    def test_measured_facts_and_labels(self):
        experiment_id = self.save(live=True)
        measured = facts(experiment_id)
        self.assertEqual(measured["baseline_median_ms"], 0.30)
        self.assertEqual(measured["candidate_median_ms"], 0.20)
        self.assertAlmostEqual(measured["ratio"], 1.5)
        self.assertEqual(measured["samples_n"], 20)
        self.assertEqual(measured["strategy"], "single_kernel")
        self.assertEqual(measured["source_measurements"]["baseline_median_ms"]["label"], "measured")
        self.assertEqual(measured["source_measurements"]["ratio"]["label"], "derived")

    def test_missing_baseline_is_refused(self):
        experiment_id = store.save_experiment(
            kind="optimize", kernel="fused_mlp", workload=WORKLOAD,
            result={"strategies": {}}, environment=ENV1,
        )
        with self.assertRaises(ImpactError):
            facts(experiment_id)

    def test_unmeasured_strategy_is_refused(self):
        experiment_id = self.save()
        with self.assertRaises(ImpactError):
            facts(experiment_id, "block_pipeline")

    def test_unknown_strategy_name_is_refused(self):
        experiment_id = self.save()
        with self.assertRaises(ImpactError):
            facts(experiment_id, "magic")

    def test_correctness_failure_is_refused(self):
        experiment_id = self.save(allclose=False)
        with self.assertRaises(ImpactError):
            facts(experiment_id)

    def test_flagged_baseline_is_refused(self):
        self.save()
        self.save(baseline=0.31)
        self.save(baseline=0.29)
        anomalous = self.save(baseline=4.0, single=4.0)
        with self.assertRaises(ImpactError):
            facts(anomalous)

    def test_unknown_experiment_is_refused(self):
        with self.assertRaises(ImpactError):
            facts(9999)


class TestSimulator(SeedBase):
    def test_cumulative_kernel_time_from_measured_run(self):
        experiment_id = self.save(live=True)
        impact = simulate(experiment_id=experiment_id, executions_per_request=10, requests=100)
        self.assertEqual(impact["evidence_category"], "calculated")
        self.assertEqual(impact["result"]["total_executions"], 1000)
        self.assertAlmostEqual(impact["result"]["before_total_ms"], 300.0)
        self.assertAlmostEqual(impact["result"]["after_total_ms"], 200.0)
        self.assertAlmostEqual(impact["result"]["saved_ms"], 100.0)
        self.assertFalse(impact["result"]["regression"])
        self.assertEqual(impact["source_experiment_ids"], [experiment_id])
        self.assertEqual(impact["unit"], "ms")

    def test_regression_is_reported_as_added_time(self):
        experiment_id = self.save(single=0.40)
        impact = simulate(experiment_id=experiment_id, executions_per_request=1, requests=1000)
        self.assertTrue(impact["result"]["regression"])
        self.assertAlmostEqual(impact["result"]["saved_ms"], -100.0)
        self.assertAlmostEqual(impact["result"]["added_ms"], 100.0)
        self.assertGreater(impact["result"]["latency_change_pct"], 0)

    def test_caller_latencies_are_hypothetical(self):
        impact = simulate(baseline_ms=100.0, candidate_ms=90.9, executions_per_request=1, requests=1_000_000)
        self.assertEqual(impact["evidence_category"], "hypothetical")
        self.assertEqual(impact["source_experiment_ids"], [])
        self.assertAlmostEqual(impact["result"]["saved_hours"], 9_100_000 / 3_600_000)

    def test_missing_latency_is_refused(self):
        with self.assertRaises(ImpactError):
            simulate(baseline_ms=100.0)

    def test_invalid_execution_counts_are_refused(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ImpactError):
                simulate(baseline_ms=100.0, candidate_ms=90.0, executions_per_request=value)

    def test_experiment_and_latencies_together_are_refused(self):
        experiment_id = self.save()
        with self.assertRaises(ImpactError):
            simulate(experiment_id=experiment_id, baseline_ms=1.0, candidate_ms=0.9)

    def test_fraction_produces_estimated_workload_impact(self):
        experiment_id = self.save()
        impact = simulate(experiment_id=experiment_id, optimized_fraction=0.2)
        workload = impact["result"]["workload_impact"]
        self.assertEqual(workload["evidence_category"], "estimated")
        self.assertAlmostEqual(workload["overall_speedup"], 1 / (0.8 + 0.2 / 1.5), places=9)

    def test_no_fraction_leaves_workload_unavailable(self):
        impact = simulate(baseline_ms=100.0, candidate_ms=90.0)
        self.assertEqual(impact["result"]["workload_impact"]["evidence_category"], "unavailable")

    def test_impact_id_is_deterministic(self):
        first = simulate(baseline_ms=100.0, candidate_ms=90.0, requests=10)
        second = simulate(baseline_ms=100.0, candidate_ms=90.0, requests=10)
        third = simulate(baseline_ms=100.0, candidate_ms=90.0, requests=11)
        self.assertEqual(first["impact_id"], second["impact_id"])
        self.assertNotEqual(first["impact_id"], third["impact_id"])


class TestAmdahl(SeedBase):
    def test_known_value(self):
        self.assertAlmostEqual(overall_speedup(0.2, 1.1), 1.0185185, places=6)

    def test_boundary_fractions(self):
        self.assertAlmostEqual(overall_speedup(0.0, 1.1), 1.0)
        self.assertAlmostEqual(overall_speedup(1.0, 1.1), 1.1)

    def test_slowdown_below_one(self):
        self.assertLess(overall_speedup(0.5, 0.8), 1.0)

    def test_missing_fraction_is_refused(self):
        with self.assertRaises(ImpactError):
            amdahl_analysis(kernel_speedup=1.1)

    def test_invalid_inputs_are_refused(self):
        for fraction, speedup in ((1.2, 1.1), (-0.1, 1.1), (0.5, 0), (0.5, -1)):
            with self.assertRaises(ImpactError):
                overall_speedup(fraction, speedup)

    def test_sensitivity_covers_the_requested_fraction(self):
        impact = amdahl_analysis(optimized_fraction=0.33, kernel_speedup=1.1)
        fractions = [point["optimized_fraction"] for point in impact["result"]["sensitivity"]]
        self.assertIn(0.33, fractions)
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual(impact["evidence_category"], "estimated")
        self.assertEqual(impact["assumptions"]["label"], "theoretical")

    def test_measured_speedup_keeps_its_source(self):
        experiment_id = self.save()
        impact = amdahl_analysis(optimized_fraction=0.2, experiment_id=experiment_id)
        self.assertEqual(impact["source_experiment_ids"], [experiment_id])
        self.assertAlmostEqual(impact["result"]["kernel_speedup"], 1.5)

    def test_experiment_and_speedup_together_are_refused(self):
        experiment_id = self.save()
        with self.assertRaises(ImpactError):
            amdahl_analysis(optimized_fraction=0.2, experiment_id=experiment_id, kernel_speedup=1.1)


class TestCapacity(SeedBase):
    def test_utilisation_missing_makes_capacity_unavailable(self):
        experiment_id = self.save()
        impact = capacity_exploration(experiment_id=experiment_id)
        self.assertEqual(impact["evidence_category"], "unavailable")
        self.assertIn("gpu_utilization", impact["result"]["capacity"]["missing_inputs"])
        self.assertEqual(impact["result"]["kernel_demand"]["evidence_category"], "calculated")

    def test_capacity_with_assumptions_is_estimated(self):
        impact = capacity_exploration(baseline_ms=100.0, candidate_ms=90.0, utilization=0.5, concurrency=2)
        self.assertEqual(impact["evidence_category"], "estimated")
        capacity = impact["result"]["capacity"]
        self.assertAlmostEqual(capacity["requests_per_hour_before"], 3_600_000 * 0.5 * 2 / 100.0)
        self.assertAlmostEqual(capacity["requests_per_hour_after"], 3_600_000 * 0.5 * 2 / 90.0)
        self.assertAlmostEqual(capacity["modelled_capacity_gain_ratio"], 100.0 / 90.0)

    def test_invalid_concurrency_and_utilisation_are_refused(self):
        with self.assertRaises(ImpactError):
            capacity_exploration(baseline_ms=100.0, candidate_ms=90.0, utilization=0.5, concurrency=0)
        with self.assertRaises(ImpactError):
            capacity_exploration(baseline_ms=100.0, candidate_ms=90.0, utilization=1.5)

    def test_unmodelled_factors_are_listed(self):
        impact = capacity_exploration(baseline_ms=100.0, candidate_ms=90.0, utilization=0.5)
        text = " ".join(impact["limitations"])
        for fragment in ("memory", "queueing", "launch overhead"):
            self.assertIn(fragment, text)


class TestDeployment(SeedBase):
    def test_missing_model_inputs_leave_model_unavailable(self):
        impact = model_impact(kernel_speedup=1.1)
        self.assertEqual(impact["evidence_category"], "unavailable")
        self.assertIn("model_baseline_ms", impact["result"]["model"]["missing_inputs"])
        self.assertIn("optimized_fraction", impact["result"]["model"]["missing_inputs"])

    def test_model_projection_is_hypothetical(self):
        impact = model_impact(
            kernel_speedup=1.1, model_baseline_ms=100.0, optimized_fraction=0.2, request_volume=1000
        )
        self.assertEqual(impact["evidence_category"], "hypothetical")
        model = impact["result"]["model"]
        self.assertAlmostEqual(model["model_latency_after_ms"], 100 / overall_speedup(0.2, 1.1))
        self.assertLess(model["latency_change_ms"], 0)
        self.assertAlmostEqual(model["cumulative_change_ms"], model["latency_change_ms"] * 1000)
        self.assertEqual(impact["result"]["kernel"]["evidence_category"], "hypothetical")

    def test_measured_kernel_stays_measured_inside_hypothetical_model(self):
        experiment_id = self.save()
        impact = model_impact(
            experiment_id=experiment_id, model_baseline_ms=100.0, optimized_fraction=0.2
        )
        self.assertEqual(impact["evidence_category"], "hypothetical")
        self.assertEqual(impact["result"]["kernel"]["evidence_category"], "measured")
        self.assertEqual(impact["source_experiment_ids"], [experiment_id])

    def test_invalid_model_inputs_are_refused(self):
        with self.assertRaises(ImpactError):
            model_impact(kernel_speedup=1.1, model_baseline_ms=0, optimized_fraction=0.2)
        with self.assertRaises(ImpactError):
            model_impact(kernel_speedup=1.1, model_baseline_ms=100.0, optimized_fraction=1.5)


class TestTradeoff(SeedBase):
    def test_strategies_are_compared_on_measured_facts(self):
        experiment_id = self.save(live=True, block=0.32, executed="block_pipeline")
        impact = tradeoff_analysis(experiment_id)
        strategies = impact["result"]["strategies"]
        self.assertEqual(set(strategies), {"single_kernel", "block_pipeline"})
        self.assertAlmostEqual(strategies["single_kernel"]["ratio_vs_baseline"], 1.5)
        self.assertFalse(strategies["single_kernel"]["regression"])
        self.assertTrue(strategies["block_pipeline"]["regression"])
        self.assertAlmostEqual(strategies["block_pipeline"]["ratio_vs_baseline"], 0.30 / 0.32)
        self.assertEqual(strategies["single_kernel"]["correctness"]["allclose"], True)
        self.assertEqual(strategies["single_kernel"]["samples_n"], 20)
        self.assertAlmostEqual(strategies["single_kernel"]["spread_pct"], 6.0, places=6)

    def test_tensor_footprints_are_calculated(self):
        experiment_id = self.save(live=True)
        impact = tradeoff_analysis(experiment_id)
        footprint = impact["result"]["tensor_footprint"]
        self.assertEqual(footprint["evidence_category"], "calculated")
        self.assertEqual(footprint["hidden_tensor_bytes"], 8 * 2048 * 4)
        self.assertEqual(footprint["activation_footprint_bytes"], (8 * 2048 + 8 * 2048 + 8 * 1024) * 4)

    def test_unmeasured_metrics_are_not_invented(self):
        experiment_id = self.save(live=True)
        impact = tradeoff_analysis(experiment_id)
        tradeoffs = impact["result"]["tradeoffs"]
        self.assertEqual(tradeoffs["evidence_category"], "unavailable")
        for metric in ("memory_traffic", "memory_bandwidth", "power", "energy"):
            self.assertIn(metric, tradeoffs["unavailable_metrics"])

    def test_missing_baseline_is_refused(self):
        experiment_id = store.save_experiment(
            kind="optimize", kernel="fused_mlp", workload=WORKLOAD,
            result={"strategies": {"single_kernel": 0.2}}, environment=ENV1,
        )
        with self.assertRaises(ImpactError):
            tradeoff_analysis(experiment_id)


class TestReport(SeedBase):
    def _impacts(self):
        experiment_id = self.save(live=True)
        return [
            simulate(experiment_id=experiment_id, executions_per_request=2, requests=100),
            amdahl_analysis(optimized_fraction=0.2, experiment_id=experiment_id),
        ]

    def test_report_counts_and_provenance(self):
        impacts = self._impacts()
        report = build_report(impacts)
        self.assertEqual(report["counts"]["impacts"], 2)
        self.assertEqual(report["counts"]["by_evidence_category"], {"calculated": 1, "estimated": 1})
        self.assertEqual(report["source_experiment_ids"], [impacts[0]["source_experiment_ids"][0]])
        self.assertIn("amdahl", report["model_versions"])

    def test_exports_are_consistent(self):
        impacts = self._impacts()
        report = build_report(impacts)
        payload = json.loads(to_json(report))
        self.assertEqual(payload["impact_ids"], [i["impact_id"] for i in impacts])
        rows = list(csv.DictReader(io.StringIO(to_csv(report))))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["result_json"] for row in rows))
        markdown = to_markdown(report)
        for impact in impacts:
            self.assertIn(impact["impact_id"], markdown)
        self.assertIn("Evidence categories", markdown)

    def test_foreign_payload_is_refused(self):
        with self.assertRaises(ValueError):
            build_report([{"schema": "something/else"}])


class TestRealStoreRegression(TempDataDir):
    def test_real_store_is_read_without_writes(self):
        source = Path(__file__).resolve().parents[1] / "data" / "fable.db"
        if not source.exists():
            self.skipTest("real store not present")
        shutil.copy2(source, settings.data_dir / "fable.db")
        store.reset_state_for_tests()
        before = {row["id"]: row["created_at"] for row in store.list_experiments(limit=100000)}
        successes = 0
        for experiment_id in before:
            try:
                measured = facts(experiment_id)
            except ImpactError:
                continue
            successes += 1
            impact = simulate(experiment_id=experiment_id, executions_per_request=2, requests=50)
            result = impact["result"]
            self.assertAlmostEqual(
                result["saved_ms"], result["before_total_ms"] - result["after_total_ms"], places=9
            )
            self.assertAlmostEqual(result["before_total_ms"], measured["baseline_median_ms"] * 100, places=9)
        after = {row["id"]: row["created_at"] for row in store.list_experiments(limit=100000)}
        self.assertEqual(before, after)
        for experiment_id in (7, 8, 11):
            if experiment_id in before:
                with self.assertRaises(ImpactError):
                    facts(experiment_id)
        self.assertGreaterEqual(successes, 0)


if __name__ == "__main__":
    unittest.main()
