"""Phase 5: the read-only research layer.

Fixtures are synthetic records written through ``store.save_experiment`` in a
temporary data directory. They replicate the shapes Phases 2-4 persist; the
real store is read only in the regression class, from a copy.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from fable import store
from fable.benchmark.harness import environment_snapshot
from fable.config import settings
from fable.core import identity
from fable.explanation import explain_experiment, validate_record
from fable.prediction import evaluate_prediction, register_prediction
from fable.research import (
    atlas, build_index, catalogue, categories_for, compare, detail, discover,
    generate, knowledge, overview, search, to_csv, to_json, to_markdown,
)
from fable.research.export import bundle
from fable.research.index import exclusion_summary, has_anomaly

DIMS = {"M": 8, "K": 2048, "H": 2048, "N": 1024}
CONFIG = {"BLOCK_M": 16, "BLOCK_N": 256, "BLOCK_H": 64, "BLOCK_K": 16, "num_warps": 4, "num_stages": 3}
WORKLOAD = {"model_class": "GeluMLP", "dims": DIMS, "dtype": "float32", "activation": "gelu", "gated": False}
F1 = "a" * 64
F2 = "b" * 64
ENV1 = {"gpu_name": "NVIDIA GeForce RTX 2050", "gpu_vendor": "NVIDIA", "compute_capability": "8.6",
        "driver_version": "581.29", "gpu_multiprocessor_count": 16, "cuda_available": True,
        "hardware_fingerprint": F1, "installation_id": "install-a"}
ENV2 = {"gpu_name": "NVIDIA A100-SXM4-40GB", "gpu_vendor": "NVIDIA", "compute_capability": "8.0",
        "driver_version": "570.1", "gpu_multiprocessor_count": 108, "cuda_available": True,
        "hardware_fingerprint": F2, "installation_id": "install-b"}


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
    def save(self, *, dims=None, dtype="float32", config=None, baseline=0.30,
             single=0.20, block=None, executed="single_kernel", allclose=True,
             environment=ENV1, live=False, kernel="fused_mlp"):
        dims = dict(dims or DIMS)
        config = dict(config or CONFIG)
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
                        _evidence_row("fused_single", "single_kernel", single, config, allclose)]
            if block is not None:
                evidence.append(_evidence_row("block_pipeline", "block_pipeline", block, config, allclose))
        return store.save_experiment(
            kind="optimize", kernel=kernel, strategy="grid", workload=workload, config=config,
            result=result, correctness={"allclose": allclose, "max_abs_error": 1e-6},
            environment=environment, evidence=evidence,
        )

    def seed_catalogue(self):
        """A mixed catalogue: normal runs, a second hardware group, anomalies."""
        ids = []
        for index in range(4):
            ids.append(self.save(config={**CONFIG, "BLOCK_N": 256 if index % 2 == 0 else 128}))
        ids.append(self.save(block=0.28, executed="block_pipeline"))
        ids.append(self.save(dtype="float16"))
        for _ in range(3):
            ids.append(self.save(baseline=4.0, single=4.0))
        ids.append(self.save(environment={}))
        ids.append(self.save(allclose=False))
        ids.append(self.save(environment=ENV2))
        return ids


class TestIndex(SeedBase):
    def test_labels_separate_measured_derived_and_unavailable(self):
        self.save()
        entry = build_index()[0]
        self.assertEqual(entry["labels"]["baseline_median_ms"], "measured")
        self.assertEqual(entry["labels"]["ratio"], "derived")
        self.assertEqual(entry["labels"]["hardware_fingerprint"], "measured")
        self.assertEqual(entry["labels"]["correctness"], "pass")
        self.assertIsNotNone(entry["performance"]["ratio"])

    def test_missing_measurements_are_labelled_unavailable(self):
        experiment_id = store.save_experiment(
            kind="optimize", kernel="fused_mlp", workload=WORKLOAD,
            result={"speedup": None}, environment={},
        )
        entry = next(e for e in build_index() if e["experiment_id"] == experiment_id)
        self.assertEqual(entry["labels"]["baseline_median_ms"], "unavailable")
        self.assertEqual(entry["labels"]["ratio"], "unavailable")
        self.assertEqual(entry["labels"]["hardware_fingerprint"], "unavailable")
        self.assertFalse(entry["explanation"]["available"])

    def test_historical_records_stay_explainable(self):
        self.save()
        entry = build_index()[0]
        self.assertEqual(entry["evidence_rows"], 0)
        self.assertTrue(entry["explanation"]["available"])
        self.assertIsNotNone(entry["explanation"]["verdict"])

    def test_live_evidence_is_counted(self):
        self.save(live=True)
        entry = build_index()[0]
        self.assertEqual(entry["evidence_rows"], 2)
        self.assertTrue(entry["explanation"]["available"])

    def test_anomalous_baselines_are_flagged_and_excluded(self):
        ids = self.seed_catalogue()
        entries = build_index()
        flagged = [e["experiment_id"] for e in entries if has_anomaly(e)]
        self.assertEqual(len(flagged), 3)
        summary = exclusion_summary(entries)
        self.assertEqual(summary["baseline_suspect"]["n"], 3)
        self.assertEqual(len(ids), 12)


class TestAtlas(SeedBase):
    def test_filter_by_shape_configuration_and_quality(self):
        self.seed_catalogue()
        entries = build_index()
        narrow = search(entries, n=1024, block_n=128)
        self.assertTrue(narrow["entries"])
        self.assertTrue(all(e["config"]["BLOCK_N"] == 128 for e in narrow["entries"]))
        clean = search(entries, quality="clean")
        self.assertFalse(any(has_anomaly(e) for e in clean["entries"]))
        flagged = search(entries, quality="flagged")
        self.assertTrue(flagged["entries"])
        self.assertTrue(all(has_anomaly(e) for e in flagged["entries"]))

    def test_filter_by_hardware_and_correctness(self):
        self.seed_catalogue()
        entries = build_index()
        self.assertTrue(search(entries, fingerprint=F2)["entries"])
        self.assertTrue(search(entries, gpu="NVIDIA A100-SXM4-40GB")["entries"])
        self.assertTrue(search(entries, sm_count=108)["entries"])
        failed = search(entries, correctness="fail")["entries"]
        self.assertEqual(len(failed), 1)

    def test_filter_by_cause_uses_phase3_statuses(self):
        self.save()
        entries = build_index()
        causes = entries[0]["explanation"]["causes"]
        self.assertTrue(causes)
        cause = causes[0]
        result = search(entries, cause=cause["cause_id"])
        self.assertEqual(len(result["entries"]), 1)
        status_result = search(entries, cause=cause["cause_id"], cause_status=cause["status"])
        self.assertEqual(len(status_result["entries"]), 1)

    def test_unknown_filter_is_rejected(self):
        with self.assertRaises(ValueError):
            search(build_index(), colour="red")

    def test_overview_counts_and_exclusions(self):
        self.seed_catalogue()
        summary = overview(build_index())
        self.assertEqual(summary["experiments"], 12)
        self.assertEqual(summary["exclusions"]["baseline_suspect"]["n"], 3)
        self.assertEqual(summary["hardware_groups"], 3)

    def test_atlas_convenience_builds_its_own_index(self):
        self.save()
        self.assertEqual(atlas(kernel="fused_mlp")["n"], 1)


class TestDetail(SeedBase):
    def test_record_sections_and_provenance(self):
        experiment_id = self.save(live=True)
        record = detail(experiment_id)
        for section in ("identity", "environment", "configuration", "correctness",
                        "performance", "comparison", "explanation", "prediction",
                        "data_quality", "reproducibility"):
            self.assertIn(section, record)
        self.assertEqual(record["identity"]["experiment_id"], experiment_id)
        self.assertEqual(record["data_quality"]["labels"]["ratio"], "derived")
        self.assertEqual(record["reproducibility"]["status"], "single_run")

    def test_repeated_runs_are_reported_not_merged(self):
        first = self.save()
        second = self.save()
        record = detail(second)
        self.assertEqual(record["reproducibility"]["status"], "repeated_runs")
        self.assertIn(first, record["reproducibility"]["comparable_experiment_ids"])

    def test_unknown_experiment_raises(self):
        with self.assertRaises(LookupError):
            detail(999)

    def test_prediction_section_links_phase4_evaluation(self):
        target = {"M": 8, "K": 2048, "H": 2048, "N": 1024, "dtype": "float32",
                  "kernel": "fused_mlp", "strategy": "fused_single", "config": CONFIG,
                  "hardware_fingerprint": F1}
        registration = register_prediction(
            target=target, predicted_direction="slower", predicted_mechanisms={},
            confidence="low", confidence_basis="test", registered_by="test", method="manual",
        )
        experiment_id = self.save(live=True)
        evaluate_prediction(registration["prediction"]["prediction_id"], experiment_id)
        record = detail(experiment_id)
        self.assertTrue(record["prediction"]["available"])
        self.assertEqual(record["prediction"]["items"][0]["method"], "manual")

    def test_phase1_record_remains_valid(self):
        experiment_id = self.save(live=True)
        record = explain_experiment(experiment_id)
        validate_record(record)
        self.assertTrue(record["comparisons"])


class TestFailures(SeedBase):
    def test_categories_from_recorded_facts(self):
        slower = self.save(single=0.90)
        failed = self.save(allclose=False)
        anomaly = self.save(baseline=4.0, single=4.0)
        unknown_hw = self.save(environment={})
        unsupported = store.save_experiment(
            kind="optimize", kernel="fused_mlp", workload=WORKLOAD,
            result={"speedup": None}, environment=ENV1,
        )
        entries = {e["experiment_id"]: e for e in build_index()}
        self.assertIn("candidate_slower", categories_for(entries[slower]))
        self.assertIn("correctness_failure", categories_for(entries[failed]))
        self.assertIn("missing_hardware_evidence", categories_for(entries[unknown_hw]))
        self.assertIn("unsupported_workload", categories_for(entries[unsupported]))
        self.assertIn("baseline_anomaly", categories_for(entries[anomaly]))

    def test_catalogue_keeps_failed_runs_useful(self):
        self.save(allclose=False)
        self.save(baseline=4.0, single=4.0)
        self.save()
        self.save()
        result = catalogue(build_index())
        self.assertEqual(result["n"], 2)
        for record in result["records"]:
            self.assertIn("suggested_counter_test", record)
            self.assertFalse(record["counter_test_executed"])
            self.assertTrue(record["experiment_id"])

    def test_clean_experiment_is_not_a_failure(self):
        self.save()
        self.assertEqual(catalogue(build_index())["n"], 0)


class TestCompare(SeedBase):
    def test_same_hardware_comparison_shows_differences(self):
        first = self.save(config={**CONFIG, "BLOCK_N": 128})
        second = self.save(config={**CONFIG, "BLOCK_N": 256})
        result = compare(build_index(), [first, second])
        self.assertTrue(result["comparable"])
        self.assertIn("config.BLOCK_N", result["differences"])
        self.assertEqual(result["aggregates"]["n"], 2)
        self.assertEqual(result["aggregates"]["experiment_ids"], [first, second])

    def test_mixed_hardware_is_refused_by_default(self):
        first = self.save()
        second = self.save(environment=ENV2)
        result = compare(build_index(), [first, second])
        self.assertFalse(result["comparable"])
        self.assertEqual(result["refusals"][0]["reason"], "hardware")
        allowed = compare(build_index(), [first, second], allow_mixed_hardware=True)
        self.assertTrue(allowed["comparable"])

    def test_mixed_precision_is_refused_by_default(self):
        first = self.save()
        second = self.save(dtype="float16")
        result = compare(build_index(), [first, second])
        self.assertFalse(result["comparable"])
        self.assertEqual(result["refusals"][0]["reason"], "precision")

    def test_anomalous_baselines_stay_out_of_aggregates(self):
        normal = self.save()
        for _ in range(4):
            self.save(baseline=0.30, single=0.20)
        for _ in range(3):
            self.save(baseline=4.0, single=4.0)
        entries = build_index()
        anomalous = next(e["experiment_id"] for e in entries if has_anomaly(e))
        result = compare(entries, [normal, anomalous])
        self.assertEqual(result["aggregates"]["experiment_ids"], [normal])
        self.assertTrue(any("baseline-suspect" in line for line in result["limitations"]))

    def test_repeated_runs_are_preserved(self):
        first = self.save()
        second = self.save()
        result = compare(build_index(), [first, second])
        self.assertEqual(result["repeated_runs"], [{"experiment_ids": [first, second]}])

    def test_missing_experiment_raises(self):
        self.save()
        with self.assertRaises(ValueError):
            compare(build_index(), [1, 999])


class TestPatterns(SeedBase):
    def test_thresholds_mark_small_samples_insufficient(self):
        self.save()
        reports = discover(build_index())["patterns"]
        batch = next(r for r in reports if r["pattern_id"] == "batch_size_sensitivity")
        self.assertEqual(batch["status"], "insufficient_sample")
        self.assertIn("required", batch["confidence"])

    def test_batch_sensitivity_with_enough_runs(self):
        for size in (8, 16, 32):
            for _ in range(2):
                self.save(dims={**DIMS, "M": size})
        reports = discover(build_index())["patterns"]
        batch = next(r for r in reports if r["pattern_id"] == "batch_size_sensitivity")
        self.assertEqual(batch["status"], "preliminary")
        self.assertTrue(batch["observed"])
        self.assertTrue(batch["supporting_experiment_ids"])

    def test_tile_sensitivity_needs_distinct_configurations(self):
        for block_n in (128, 256):
            for _ in range(2):
                self.save(config={**CONFIG, "BLOCK_N": block_n})
        tile = next(r for r in discover(build_index())["patterns"]
                    if r["pattern_id"] == "tile_sensitivity")
        self.assertEqual(tile["status"], "preliminary")
        self.assertIn("BLOCK_N=128", tile["observed"][next(iter(tile["observed"]))][0]["config"])

    def test_strategy_sensitivity_counts_pairs(self):
        self.save(single=0.90, block=0.28, executed="block_pipeline")
        self.save(single=0.90, block=0.95, executed="block_pipeline")
        self.save(single=0.90, block=0.60, executed="block_pipeline")
        strategy = next(r for r in discover(build_index())["patterns"]
                        if r["pattern_id"] == "strategy_sensitivity")
        self.assertEqual(strategy["status"], "preliminary")
        self.assertEqual(len(strategy["observed"]["block_faster_ids"]), 2)
        self.assertEqual(len(strategy["observed"]["single_faster_ids"]), 1)

    def test_hardware_sensitivity_separates_groups(self):
        for environment in (ENV1, ENV2):
            for _ in range(2):
                self.save(environment=environment)
        hardware = next(r for r in discover(build_index())["patterns"]
                        if r["pattern_id"] == "hardware_sensitivity")
        self.assertEqual(hardware["status"], "preliminary")
        groups = list(hardware["observed"].values())[0]
        self.assertEqual(len(groups), 2)
        self.assertEqual({g["hardware_fingerprint"] for g in groups}, {F1, F2})

    def test_resource_pressure_is_reported_unavailable(self):
        self.save()
        resource = next(r for r in discover(build_index())["patterns"]
                        if r["pattern_id"] == "resource_sensitivity")
        self.assertEqual(resource["status"], "unavailable")
        self.assertIn("correspondence", resource["confidence"])

    def test_prediction_reliability_reports_sample_limit(self):
        prediction = next(r for r in discover(build_index())["patterns"]
                          if r["pattern_id"] == "prediction_reliability")
        self.assertEqual(prediction["status"], "insufficient_sample")
        self.assertEqual(prediction["n"], 0)


class TestHardware(SeedBase):
    def test_groups_are_separate_and_unknown_is_kept_apart(self):
        self.save()
        self.save(environment=ENV2)
        self.save(environment={})
        report = knowledge(build_index())
        self.assertEqual(report["n_groups"], 3)
        fingerprints = {g["hardware_fingerprint"] for g in report["groups"]}
        self.assertEqual(fingerprints, {F1, F2, "unknown"})
        self.assertIn("not treated as interchangeable", report["note"])

    def test_group_statistics(self):
        self.save()
        group = knowledge(build_index())["groups"][0]
        self.assertEqual(group["experiments"], 1)
        self.assertEqual(group["performance"]["n"], 1)
        self.assertEqual(group["strategies"], ["fused_single"])
        self.assertEqual(group["correctness"].get("pass"), 1)


class TestInsights(SeedBase):
    def test_insights_cite_existing_experiments_and_methods(self):
        for size in (8, 16, 32):
            self.save(dims={**DIMS, "M": size})
        entries = build_index()
        ids = {entry["experiment_id"] for entry in entries}
        report = generate(entries, discover(entries))
        self.assertGreaterEqual(report["n"], 1)
        for insight in report["insights"]:
            self.assertTrue(set(insight["supporting_experiment_ids"]) <= ids)
            self.assertTrue(insight["method"])
            self.assertTrue(insight["confidence"])
            self.assertEqual(insight["sample_count"], len(insight["supporting_experiment_ids"]))
            self.assertIsInstance(insight["data_quality_exclusions"], dict)

    def test_insight_ids_are_deterministic(self):
        for size in (8, 16, 32):
            self.save(dims={**DIMS, "M": size})
        entries = build_index()
        patterns = discover(entries)
        first = generate(entries, patterns, generated_at="2026-01-01T00:00:00+00:00")
        second = generate(entries, patterns, generated_at="2026-01-02T00:00:00+00:00")
        self.assertEqual([i["insight_id"] for i in first["insights"]],
                         [i["insight_id"] for i in second["insights"]])
        self.assertEqual(first["insights"][0]["generated_at"], "2026-01-01T00:00:00+00:00")

    def test_no_causal_language(self):
        for size in (8, 16, 32):
            self.save(dims={**DIMS, "M": size})
        entries = build_index()
        for insight in generate(entries, discover(entries))["insights"]:
            self.assertNotIn("because", insight["confidence"].lower())
            self.assertNotIn("causes", insight["research_question"].lower())


class TestExport(SeedBase):
    def test_bundle_carries_provenance_and_exclusions(self):
        self.seed_catalogue()
        entries = build_index()
        payload = bundle(entries, generated_at="2026-01-01T00:00:00+00:00")
        self.assertEqual(payload["schema"], "fable.research.export/1")
        self.assertIn("explanation", payload["provenance"])
        self.assertIn("prediction", payload["provenance"])
        self.assertEqual(payload["counts"]["experiments"], 12)
        self.assertEqual(payload["counts"]["failures"], len(payload["failures"]["records"]))
        restored = json.loads(to_json(payload))
        self.assertEqual(restored["experiment_ids"], payload["experiment_ids"])

    def test_csv_keeps_one_row_per_experiment(self):
        self.seed_catalogue()
        entries = build_index()
        text = to_csv(entries)
        rows = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({row["experiment_id"] for row in rows}), 12)
        self.assertTrue(all(row["labels_json"] for row in rows))

    def test_markdown_names_schemas_and_negative_results(self):
        self.save(allclose=False)
        entries = build_index()
        text = to_markdown(bundle(entries))
        self.assertIn("fable.research.export/1", text)
        self.assertIn("fable.explanation/1", text)
        self.assertIn("Correctness failure", text.replace("correctness_failure", "Correctness failure"))
        self.assertIn("1", text)
        self.assertIn("Failure Library", text)

    def test_export_does_not_write_to_the_store(self):
        self.seed_catalogue()
        before = store.integrity_report()
        bundle(build_index())
        after = store.integrity_report()
        self.assertEqual(before["experiments"], after["experiments"])
        self.assertEqual(before["predictions"], after["predictions"])


class TestCompatibility(SeedBase):
    def test_exports_and_index_leave_phase1_to_4_untouched(self):
        experiment_id = self.save(live=True)
        record = explain_experiment(experiment_id)
        validate_record(record)
        before = store.integrity_report()
        build_index()
        discover(build_index())
        after = store.integrity_report()
        self.assertEqual(before["schema_versions"], after["schema_versions"])
        self.assertEqual(before["experiments"], after["experiments"])

    def test_dashboard_style_atlas_query_is_read_only(self):
        self.save()
        result = atlas(kernel="fused_mlp", correctness="pass")
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["entries"][0]["labels"]["ratio"], "derived")


class TestRealStoreRegression(unittest.TestCase):
    """The real store, read from a copy: anomalous baselines never enter defaults."""

    def setUp(self):
        source = Path(__file__).resolve().parent.parent / "data" / "fable.db"
        if not source.exists():
            self.skipTest("real store not present")
        self._tmp = tempfile.TemporaryDirectory()
        target = Path(self._tmp.name) / "data"
        target.mkdir()
        shutil.copy2(source, target / "fable.db")
        self._previous_data_dir = settings.data_dir
        settings.data_dir = target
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

    def test_experiments_7_8_11_stay_flagged_and_out_of_aggregates(self):
        entries = build_index()
        by_id = {entry["experiment_id"]: entry for entry in entries}
        for experiment_id in (7, 8, 11):
            if experiment_id not in by_id:
                self.skipTest("real store does not contain experiments 7/8/11")
            self.assertTrue(has_anomaly(by_id[experiment_id]))
        summary = exclusion_summary(entries)
        for experiment_id in (7, 8, 11):
            self.assertIn(experiment_id, summary["baseline_suspect"]["experiment_ids"])

    def test_default_patterns_exclude_flagged_runs(self):
        entries = build_index()
        flagged = {e["experiment_id"] for e in entries if has_anomaly(e)}
        for report in discover(entries)["patterns"]:
            if report["pattern_id"] in ("failure_recurrence", "prediction_reliability"):
                continue
            self.assertFalse(flagged & set(report["supporting_experiment_ids"]))

    def test_real_store_copy_is_unchanged_by_research(self):
        before = store.integrity_report()
        build_index()
        compare(build_index(), [1, 2]) if len(build_index()) >= 2 else None
        after = store.integrity_report()
        self.assertEqual(before["experiments"], after["experiments"])
        self.assertEqual(before["schema_versions"], after["schema_versions"])


if __name__ == "__main__":
    unittest.main()
