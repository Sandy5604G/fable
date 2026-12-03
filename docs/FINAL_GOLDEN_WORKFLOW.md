# Golden workflow validation — FABLE 3.0.0

Work Package 3 of the Final Integration & Capstone Validation milestone.

The workflow was run against the release candidate on the validation host
(Windows 11, Python 3.14.0, torch 2.9.1+cpu, no CUDA device, Triton absent).
Stages that require a GPU are marked **NOT EXECUTED — GPU unavailable**. No
measurement was substituted to complete the demonstration.

Two stores were used: the real development store (`data/fable.db`, 14
experiments) read-only, and a scratch store (`FABLE_DATA_DIR` under the temp
directory) for the new CPU-only workflow run.

---

## 1. Stage results

| # | Stage | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Capture the PyTorch model | executed | `fable analyze --template gelu_mlp --seq 512`: `Model: GeluMLP source=fx`, 3 ops, 0 unsupported |
| 2 | Detect the supported MLP pattern | executed | `pattern=linear_gelu_linear`, sequence `linear -> activation -> linear`; dims M=4096, K=2048, H=2048, N=1024, float32 |
| 3 | Compile the candidate Triton kernel | NOT EXECUTED — GPU unavailable | The plan declines first: `no feasible tile configuration was found for this device; keep the PyTorch path`, `executable=False`. No kernel was compiled or claimed compiled |
| 4 | Correctness verification | NOT EXECUTED — GPU unavailable | Nothing executed to verify |
| 5 | Benchmark the PyTorch baseline | NOT EXECUTED for this workflow | The optimize pipeline did not produce a measurement; no number was invented |
| 6 | Benchmark the candidate strategy | NOT EXECUTED — GPU unavailable | Same |
| 7 | Persist raw benchmark evidence | partial | The declined run persisted 1 experiment record (scratch store) with `executable=False`, `Verified: False`, 0 evidence rows. A record with no measurement is stored as a record with no measurement |
| 8 | Automated explanation | unavailable, reported | `fable explain 1` (scratch): `experiment 1: explanation unavailable - causes: must be a non-empty list`, exit 2. No cause was fabricated |
| 9 | Register a pre-run prediction; execute; evaluate | NOT EXECUTED | 0 predictions and 0 evaluations exist in either store; the mechanism is covered by 36 unit tests but has not been exercised on a real eligible experiment |
| 10 | Open the result in Experiment Atlas | executed on real store | `/api/research/atlas` returned `n=14, total=14` over the real records |
| 11 | Inspect Why It Won or Lost | executed on real store | Experiment 12: parity 0.99x, 0 verified / 2 inferred / 1 suspected / 12 unknown causes, 0 counter-tests executed |
| 12 | Impact Explorer report | executed | Simulation from experiment 14: `kernel_speedup 0.9804`, `regression: true`, `evidence_category: calculated`; report built with `schema fable.impact.report/1`, source experiments `[14]` |
| 13 | Export the experiment archive | executed | Real store export: 14 experiments, 0 predictions, sha256 `78a409d5…`; scratch store export: 1 experiment, manifest lists 7 missing fields |
| 14 | Identity continuity | verified | Experiment 12 keeps id 12 across `/api/research/experiments/12` (detail + why), the manifest, and the exported archive member `experiments/000012.json` |

---

## 2. What the golden path proves, and what it does not

Proves: capture, pattern detection, planning, persistence, explanation
reporting, Atlas listing, impact reporting, export and identity continuity work
end to end on this host, and each decline is stated with its reason.

Does not prove: kernel compilation, execution, numerical verification,
benchmarking or reproduction. Those need a CUDA device with Triton. The
`no_fusion` decision on the CPU host is the plan's honest answer, not a
stand-in for a GPU result.

---

## 3. Commands used

```text
FABLE_DATA_DIR=<scratch> python -m fable.cli analyze --template gelu_mlp --seq 512
FABLE_DATA_DIR=<scratch> python -m fable.cli optimize --template gelu_mlp --seq 512 --strategy grid
FABLE_DATA_DIR=<scratch> python -m fable.cli explain 1
FABLE_DATA_DIR=<scratch> python -m fable.cli export <scratch>/golden.zip
python -m fable.cli explain 12
curl /api/research/atlas
curl /api/research/experiments/12
curl /api/impact/candidates
POST /api/impact/simulate   {"experiment_id": 14, "executions_per_request": 1000, "requests": 100}
POST /api/impact/report     {"impacts": [<simulate result>]}
```

The scratch store is disposable; the real store was read only, and its record
count did not change (14 before and after).

---

## 4. Defect found and fixed during this work package

`fable explain` crashed with a traceback on records where the explanation
layer refuses to build a record: experiment 5 in the real store (an autotune
record; explanations are defined for optimize records) and experiment 6 (no
populated causes). The API already returned `{"available": false, "reason": …}`
for the same condition; the CLI did not.

Fix: `cmd_explain` now catches `ExplanationError` and returns exit code 2 with
`explanation unavailable - <reason>`, and `--json` returns the same
`available: false` object the API returns. Regression test added:
`tests/test_phase8_repro.py::CliSurfaceTests::test_explain_reports_undefined_explanations_without_a_traceback`.

This is a defect fix inside the frozen scope; no capability was added.
