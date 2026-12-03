# FABLE user guide

FABLE analyses PyTorch transformer MLPs, decides whether blocks can be fused,
generates and autotunes Triton kernels, verifies them numerically, and measures
the result on the machine that runs the request. Everything it reports comes
from the machine it is running on.

**FABLE does not currently establish a general performance advantage over
PyTorch.** On some workloads a fused kernel runs faster than the PyTorch
baseline; on others it does not, and FABLE reports the measured result either
way. Treat FABLE as a measurement and analysis tool, not as a drop-in speedup.

---

## 1. Install

Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e .                  # core: analysis, history, export/import, doctor
```

Optional extras:

| Install | Adds | Needed for |
| --- | --- | --- |
| `pip install -e .` | torch, fastapi, uvicorn, pydantic | Analysis, benchmarking against PyTorch, API server, history |
| `pip install -e ".[gpu]"` | Triton | Fused kernel generation and execution on an NVIDIA CUDA device |
| `pip install -e ".[ui]"` | transformers | The Qwen2.5-0.5B inference integration |
| `pip install -e ".[dev]"` | pytest, httpx | The pytest-only test modules |
| `pip install -e ".[all]"` | all of the above | |

On Windows with an NVIDIA GPU, install the CUDA build of PyTorch and
`triton-windows` per [INSTALL.md](INSTALL.md); the plain `pip install -e .`
resolves a CPU build of torch if no index is given.

The dashboard is a separate build:

```bash
cd frontend && npm install && npm run build && cd ..
```

The API and CLI work without the dashboard build; `/` explains how to build it.

---

## 2. First checks: `fable doctor`

```bash
python -m fable.cli doctor
```

`doctor` inspects the installation and reports one line per check. It never
claims support for something it did not execute. Useful facts:

* **Mode.** `cuda_execution` means a CUDA device with verified Triton is usable
  for kernel execution. `history_only` means the toolkit can analyse, store,
  export and import records, but cannot execute kernels here. A CPU-only
  history mode is a valid way to use FABLE, not an error.
* **States.** `ok`, `warning`, `supported`, `available_unverified` (hardware was
  detected but no kernel was executed on it), `unsupported`, `missing_optional`
  and `unavailable` are distinct on purpose. "Detected" is not "supported".
* **Exit code.** `--strict` exits 1 when kernel execution is unavailable. Use it
  in CI on GPU hosts; leave it off on laptops.

`--json` emits the same report as machine-readable data
(`schema: fable.doctor/1`).

---

## 3. Daily use

```bash
python -m fable.cli info                    # what this machine is
python -m fable.cli templates               # built-in model templates
python -m fable.cli analyze --template gelu_mlp --seq 512
python -m fable.cli optimize --template gelu_mlp --seq 512 --strategy grid
python -m fable.cli benchmark --kernel fused_mlp --M 512 --K 1024 --H 2048 --N 1024
python -m fable.cli serve                   # API + dashboard at :8000
```

Every optimize run is written to the local store
(`<data dir>/fable.db`, SQLite). `fable doctor` reports where the data
directory is and whether the database passes its integrity checks.

### Reading a result honestly

* Verify before trusting: a record is only a success after the kernel executed
  and passed the numerical comparison. `--report` writes the full result.
* Timing is split into compile, first-call and steady-state. Do not compare a
  first-call number with someone else's steady-state number.
* CPU and CUDA measurements are never mixed in one comparison.
* `null` means the value was not measured. It is not a default.

### History, reporting and explanation

```bash
python -m fable.cli explain <experiment_id>
python -m fable.cli report --format markdown     # writes to the reports dir
python -m fable.cli report --format json
python -m fable.cli predict list
```

`explain` states why an experiment won or lost using the recorded evidence and
names the record fields it relied on. When the record lacks evidence, it says
so instead of inventing a reason.

---

## 4. Moving records between machines

```bash
python -m fable.cli export fable-archive.zip               # all experiments
python -m fable.cli export one.zip --experiment 12          # selected ids
python -m fable.cli import one.zip --dry-run                # validate only
python -m fable.cli import one.zip
```

The archive is a zip with a manifest, one JSON file per experiment and one per
evaluated prediction. Import validates every member hash and every record
before writing, refuses archives from a newer schema than this install
supports, and skips ids that already exist locally. Imported records are
tagged `origin: imported` with the archive path; they are never overwritten by
or confused with locally produced records. Local baseline-suspect flagging only
runs on local records.

The full archive layout is documented in the
[researcher guide](RESEARCHER_GUIDE.md#4-archive-format).

---

## 5. Common situations

| Symptom | Meaning | Action |
| --- | --- | --- |
| `doctor` says `history_only` | No usable CUDA+Triton here | Expected on CPU-only hosts; execution commands will decline with a reason |
| `reproduce` exits 3 with `execution_unavailable` | The record is fine; this machine cannot run it | Use a CUDA host, or `--compare-only` to inspect the environment difference |
| `reproduce` exits 3 with `insufficient_evidence` | The stored record predates provenance capture | Nothing to fix retroactively; new runs record what is needed |
| `import` says duplicate skipped | The id already exists locally | Expected; imports never overwrite |
| `import` rejects with "hash mismatch" | The archive was modified after export | Obtain a fresh export |
| Dashboard shows a JSON message | Frontend not built | `cd frontend && npm run build` |

More error codes: [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

---

## 6. Where things are

| Path | Contents |
| --- | --- |
| Data directory (`doctor` prints it) | `fable.db`, `installation.json`, tuning cache, reports |
| `installation.json` | A random UUID identifying this installation; it is not derived from hardware |
| `backups/` next to the database | Automatic database copies taken before schema migrations |

The installation UUID is local bookkeeping. It is exported with records so a
researcher can tell "same installation" from "same hardware, different
installation", and it contains nothing personal.

---

## 7. Limitations

* Kernel execution requires an NVIDIA CUDA device with a Triton install.
  AMD, Intel XPU and Apple Metal have no backend and none is claimed.
* Records created before the provenance schema (database migration 4) lack the
  model source, parameter shapes and per-step evidence needed to rebuild them.
  `reproduce` reports `insufficient_evidence` for them; it does not guess.
* FABLE does not establish a general performance advantage over PyTorch (see
  the statement at the top).
* Benchmark numbers are only comparable within the same device, backend, dtype
  and software stack. The archive carries that context; it cannot create it.
