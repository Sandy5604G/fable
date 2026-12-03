"""Phase 7: dashboard-facing research and impact endpoints.

The app is exercised through FastAPI's TestClient against a temporary store.
Read-only routes must not change the experiment count. The real store is only
read, in one regression test.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import asyncio

import httpx

from fable import store
from fable.api.app import create_app
from fable.benchmark.harness import environment_snapshot
from fable.config import settings
from fable.core import identity
from fable.research import why

class SyncClient:
    """Minimal sync facade over httpx's async ASGI transport (httpx 0.28)."""

    def __init__(self, app):
        self.app = app

    def request(self, method: str, path: str, **kwargs):
        async def send():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(send())

    def get(self, path: str, **kwargs):
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs):
        return self.request("POST", path, **kwargs)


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
    def save(self, *, baseline=0.30, single=0.20, block=None, executed="single_kernel",
             allclose=True, environment=ENV1):
        strategies = {"single_kernel": single}
        if block is not None:
            strategies["block_pipeline"] = block
        result = {
            "baseline_median_ms": baseline, "strategies": strategies,
            "execution_strategy": executed, "first_call_ms": 2.0,
            "optimized_median_ms": strategies.get(executed),
        }
        evidence = [_evidence_row("pytorch_eager", "baseline", baseline, None, None),
                    _evidence_row("fused_single", "single_kernel", single, CONFIG, allclose)]
        if block is not None:
            evidence.append(_evidence_row("block_pipeline", "block_pipeline", block, CONFIG, allclose))
        return store.save_experiment(
            kind="optimize", kernel="fused_mlp", strategy="grid", workload=dict(WORKLOAD),
            config=dict(CONFIG), result=result,
            correctness={"allclose": allclose, "max_abs_error": 1e-6},
            environment=environment, evidence=evidence,
        )


class TestResearchApi(SeedBase):
    def setUp(self):
        super().setUp()
        self.experiment_id = self.save(block=0.28, executed="block_pipeline")
        self.client = SyncClient(create_app())

    def test_overview_reports_store_and_environment(self):
        response = self.client.get("/api/research/overview")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["counts"]["experiments"], 1)
        self.assertEqual(body["counts"]["explanations_available"], 1)
        self.assertEqual(body["recent"][0]["experiment_id"], self.experiment_id)
        self.assertIn("hardware_fingerprint", body["environment"])
        self.assertEqual(body["store"]["integrity"], "ok")

    def test_atlas_filters_and_unknown_filter(self):
        ok = self.client.get("/api/research/atlas", params={"n": 1024})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["n"], 1)
        missing = self.client.get("/api/research/atlas", params={"n": 4096})
        self.assertEqual(missing.json()["n"], 0)

    def test_experiment_record_includes_why(self):
        response = self.client.get(f"/api/research/experiments/{self.experiment_id}")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("detail", body)
        record = body["why"]
        self.assertEqual(record["schema"], "fable.research.why/1")
        self.assertIn(record["headline"]["class"], ("candidate_faster", "candidate_slower", "parity", "inconclusive"))
        self.assertEqual(set(record["causes"]), {"verified", "inferred", "suspected", "unknown"})
        self.assertTrue(record["counter_tests"])
        self.assertTrue(all(item["status"] == "not_run" for item in record["counter_tests"]))
        self.assertFalse(any(item["executed"] for item in record["counter_tests"]))
        self.assertEqual(record["reproducibility"]["hardware_fingerprint"], F1)
        self.assertEqual(record["reproducibility"]["dims"], DIMS)

    def test_missing_experiment_is_404(self):
        self.assertEqual(self.client.get("/api/research/experiments/9999").status_code, 404)

    def test_failures_and_predictions_endpoints(self):
        failures = self.client.get("/api/research/failures").json()
        self.assertIn("records", failures)
        predictions = self.client.get("/api/research/predictions").json()
        self.assertEqual(predictions["evaluations"], [])
        self.assertIn("Insufficient sample", predictions["note"])
        self.assertIsNone(predictions["metrics"]["direction"]["accuracy"])

    def test_read_only_routes_do_not_write(self):
        before = len(store.list_experiments(limit=100000))
        for path in ("/api/research/overview", "/api/research/atlas", "/api/research/failures",
                     "/api/research/predictions", "/api/research/hardware", "/api/research/insights",
                     f"/api/research/experiments/{self.experiment_id}"):
            self.assertEqual(self.client.get(path).status_code, 200, path)
        self.assertEqual(len(store.list_experiments(limit=100000)), before)


class TestImpactApi(SeedBase):
    def setUp(self):
        super().setUp()
        self.experiment_id = self.save()
        self.client = SyncClient(create_app())

    def test_candidates_list_usable_and_refused(self):
        body = self.client.get("/api/impact/candidates").json()
        self.assertEqual(body["usable"][0]["experiment_id"], self.experiment_id)
        self.assertEqual(body["refused"], [])

    def test_simulate_and_regression(self):
        ok = self.client.post(
            "/api/impact/simulate",
            json={"baseline_ms": 100.0, "candidate_ms": 90.9, "requests": 1000000},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["evidence_category"], "hypothetical")
        regression = self.client.post(
            "/api/impact/simulate",
            json={"experiment_id": self.experiment_id},
        )
        self.assertEqual(regression.status_code, 200)
        self.assertFalse(regression.json()["result"]["regression"])

    def test_invalid_requests_are_400(self):
        bad_count = self.client.post("/api/impact/simulate", json={"baseline_ms": 1.0, "candidate_ms": 0.9, "requests": 0})
        self.assertEqual(bad_count.status_code, 400)
        missing_fraction = self.client.post("/api/impact/amdahl", json={"kernel_speedup": 1.1})
        self.assertEqual(missing_fraction.status_code, 400)
        self.assertIn("optimized_fraction", missing_fraction.json()["detail"])

    def test_amdahl_capacity_deployment_and_tradeoff(self):
        amdahl = self.client.post("/api/impact/amdahl", json={"kernel_speedup": 1.1, "optimized_fraction": 0.2})
        self.assertEqual(amdahl.status_code, 200)
        self.assertAlmostEqual(amdahl.json()["result"]["overall_speedup"], 1.0185185, places=6)
        capacity = self.client.post("/api/impact/capacity", json={"baseline_ms": 100.0, "candidate_ms": 90.0})
        self.assertEqual(capacity.json()["evidence_category"], "unavailable")
        deployment = self.client.post("/api/impact/deployment", json={"kernel_speedup": 1.1})
        self.assertEqual(deployment.json()["evidence_category"], "unavailable")
        tradeoff = self.client.post("/api/impact/tradeoff", json={"experiment_id": self.experiment_id})
        self.assertEqual(tradeoff.status_code, 200)
        self.assertIn("single_kernel", tradeoff.json()["result"]["strategies"])

    def test_report_export(self):
        simulate = self.client.post("/api/impact/simulate", json={"experiment_id": self.experiment_id}).json()
        amdahl = self.client.post(
            "/api/impact/amdahl", json={"experiment_id": self.experiment_id, "optimized_fraction": 0.2}
        ).json()
        response = self.client.post("/api/impact/report", json={"impacts": [simulate, amdahl]})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["report"]["counts"]["impacts"], 2)
        self.assertIn(simulate["impact_id"], body["markdown"])
        self.assertTrue(body["csv"].splitlines()[0].startswith("impact_id"))
        foreign = self.client.post("/api/impact/report", json={"impacts": [{"schema": "nope/1"}]})
        self.assertEqual(foreign.status_code, 400)


class TestRealStoreThroughApi(TempDataDir):
    def test_real_store_reads_without_writes(self):
        source = Path(__file__).resolve().parents[1] / "data" / "fable.db"
        if not source.exists():
            self.skipTest("real store not present")
        shutil.copy2(source, settings.data_dir / "fable.db")
        store.reset_state_for_tests()
        client = SyncClient(create_app())
        before = store.integrity_report()
        overview = client.get("/api/research/overview")
        self.assertEqual(overview.status_code, 200)
        self.assertEqual(overview.json()["counts"]["experiments"], before["experiments"])
        if 14 in [row["id"] for row in store.list_experiments(limit=100000)]:
            record = client.get("/api/research/experiments/14").json()["why"]
            self.assertEqual(record["experiment_id"], 14)
            self.assertEqual(record["headline"]["candidate_strategy"], "block_pipeline")
            self.assertTrue(record["data_quality"]["historical_record"])
        after = store.integrity_report()
        self.assertEqual(before["experiments"], after["experiments"])
        self.assertEqual(before["schema_versions"], after["schema_versions"])


class TestWhyDirect(SeedBase):
    def test_why_refuses_unknown_experiment(self):
        with self.assertRaises(LookupError):
            why(9999)


if __name__ == "__main__":
    unittest.main()
