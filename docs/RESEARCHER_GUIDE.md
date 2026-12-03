# FABLE researcher guide

This guide covers the parts of FABLE a researcher uses to make a claim
checkable by someone else: provenance, the reproducibility manifest, portable
archives, and the reproduction workflow with its explicit outcome classes.

**FABLE does not currently establish a general performance advantage over
PyTorch.** What it offers is a documented, machine-specific measurement and a
record that another person can inspect, challenge and independently re-run.
Null results and losses are first-class outcomes.

---

## 1. Principles

1. **Report what is true on this machine.** No hardcoded hardware facts, no
   plausible defaults, no silent fallback. Unmeasured values are `null`.
2. **A success is an executed, verified kernel.** Not a planned fusion, not a
   compiled artifact.
3. **Every outcome is a named class.** "It did not reproduce" is never the
   whole answer; the record says which kind of failure occurred.
4. **The record is the evidence.** If a field was not captured, `reproduce`
   says so rather than reconstructing from the model name.

---

## 2. What a record contains (manifest)

`python -m fable.cli explain <id> --json` shows an explanation view; the full
manifest is produced by `fable.repro.manifest.build_manifest(experiment_id)`
(`schema: fable.repro.manifest/1`). Sections:

| Section | Contents |
| --- | --- |
| `identity` | experiment id, creation time, kind, `origin` (`local`/`imported`), source archive, installation id (with its source), hardware fingerprint |
| `hardware` | GPU name, vendor, compute capability, driver, plus the environment snapshot fields |
| `software` | FABLE version, torch, Triton, CUDA build, Python, OS, deployment mode |
| `workload` | dimensions, dtype, activation, gating, example shapes, parameter shapes, SHA-256 of the captured model source |
| `kernel` | kernel name, autotune strategy requested and executed, chosen config, SHA-256 list of the generated sources |
| `correctness` | the numerical comparison that gated the result |
| `benchmark` | medians and dispersion for baseline and candidate, under the recorded timing semantics |
| `explanation` | why the result came out as it did, fields used, and pre-run prediction with its evaluation |
| `impact` | `available: false` unless a measured end-to-end model context exists |
| `data_quality` | quality flags, baseline-suspect flag, origin, source archive |
| `missing` | every field that could not be populated, listed by name |
| `reproduction_ready` | true only when dimensions, kernel config, source hashes and both medians are present |

`missing` and `reproduction_ready` exist so a reader can tell the difference
between "no difference was found" and "there was not enough evidence to look".
The manifest never fills a gap with a value from a different run.

---

## 3. Reproduction workflow

```bash
python -m fable.cli reproduce <id>                    # compare, rebuild, re-execute
python -m fable.cli reproduce <id> --compare-only     # environment comparison only
python -m fable.cli reproduce <id> --warmup 25 --reps 100 --json
```

Steps, in order:

1. **Preflight.** Check that the record has the model source, parameter
   shapes, executed strategy, kernel source hashes, original medians and the
   original config. Anything absent is reported by name.
2. **Environment comparison.** Field-by-field comparison of torch, Triton,
   driver, CUDA build, GPU, compute capability, Python and OS, with three
   statuses per field: match, differ, unknown (split into unknown on the
   original side and unknown on the current side). The installation ids and
   hardware fingerprints produce a comparison class: `same_environment`,
   `same_hardware_different_installation`, `cross_environment` or
   `undetermined`.
3. **Reconstruction.** The stored model source is executed in a fresh namespace
   and the resulting parameter shapes are compared with the recorded ones. A
   mismatch stops the run; nothing is adapted.
4. **Re-execution.** Baseline and candidate are measured again with the same
   harness, warmup and repetition counts, then compared numerically.
5. **Verdict.** The measured ratio is compared with the original ratio.

### Outcome classes

| Outcome | Meaning |
| --- | --- |
| `reproduced` | Same environment class, correctness passes, ratio within 10% |
| `reproduced_with_variation` | Correctness passes but the ratio moved by more than 10%; both numbers are reported |
| `correctness_mismatch` | The re-executed kernel disagrees with its baseline within tolerance |
| `environment_incompatible` | The current machine differs in a way that makes the run meaningless (e.g. non-NVIDIA device, CPU-only original run) |
| `execution_unavailable` | The record is reproducible in principle, but this host cannot execute kernels |
| `insufficient_evidence` | The stored record lacks fields the workflow requires |
| `not_attempted` | `--compare-only` was requested |

Exit code is 0 for `reproduced` and `reproduced_with_variation`, 3 otherwise
(2 for an unknown experiment id). A variation result is not a pass and not a
failure; it is evidence that the machine or stack differs enough to change the
measurement, and the record keeps both ratios.

The 10% threshold is a fixed constant (`VARIATION_THRESHOLD` in
`fable/repro/reproduce.py`). It is a reporting convention, not a statistical
significance test; the raw medians and their dispersion are in the record.

---

## 4. Archive format

`python -m fable.cli export out.zip` writes a zip with this layout:

```text
archive.json                 fable.repro.archive/1
experiments/000012.json      fable.repro.experiment/1
predictions/ab12cd34ef56.json  fable.repro.prediction/1
```

`archive.json` carries:

* `schema` and `schema_versions` — the store migration versions the archive
  requires; an importer refuses archives requiring a newer store
* `members` — path → SHA-256 for every other member
* `counts` — experiment and prediction totals
* source installation id and creation time

Each experiment member is `{schema, experiment, manifest}`; the manifest is the
one described in section 2, so an archive is self-describing outside FABLE.
Each prediction member is `{schema, prediction, evaluation}` and is included
only if its evaluation is linked to an exported experiment.

Guarantees on import:

* Every member is hashed and validated before the first write.
* Record fields are validated by type; a malformed record rejects the archive.
* Duplicate ids are skipped, never merged or overwritten.
* An evaluation targeting an experiment present in neither the archive nor the
  local store rejects the archive (no orphan evaluations).
* Imported rows are marked `origin: imported` with the archive path and the
  source installation id. The append-only triggers still apply.

`--dry-run` performs all validation and reports what would be imported, with
nothing written. Export refuses to overwrite an existing path unless
`--overwrite` is given, and writes through a temporary file so an interrupted
export leaves no partial archive.

---

## 5. Comparing results across machines

Comparability requires the environment snapshot stored with each record:
device, backend, dtype, torch/Triton/CUDA/driver versions and the hardware
fingerprint. The fingerprint hashes hardware only, deliberately excluding the
installation id, so two installations on the same machine share it.

When writing up results, state:

* the exact command and FABLE version,
* the environment snapshot fields that the archive carries,
* the outcome class of any reproduction attempt,
* any entry in the manifest's `missing` list that affects the claim.

Do not average across environment classes, and do not present a
`reproduced_with_variation` run as a confirmation without quoting both ratios.

---

## 6. Known limits of the evidence

* Records from before database migration 4 have no captured model source,
  parameter shapes or step evidence. They remain readable and exportable, but
  `reproduce` returns `insufficient_evidence` and the manifests list the gaps.
  This is a property of the history, not a defect to paper over.
* Autotuned results depend on the tuning cache and the device fingerprint;
  a reproduction on a different installation re-tunes rather than reusing
  cached timings when the fingerprint differs.
* FABLE does not currently establish a general performance advantage over
  PyTorch. A record showing a win on one workload is a statement about that
  workload on that machine.
