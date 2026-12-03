"""FABLE command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from fable.config import settings


def _json_print(payload) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _parse_dims(items: list[str] | None) -> dict:
    dims: dict[str, int] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--dim expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        try:
            dims[key.strip()] = int(value)
        except ValueError:
            raise SystemExit(f"--dim value must be an integer, got {value!r}")
    return dims


def _template_inputs(args):
    from fable.api.workloads import build_template_model
    from fable.api.schemas import TemplateWorkload

    workload = TemplateWorkload(
        template=args.template,
        dims=_parse_dims(args.dim),
        batch=args.batch,
        seq=args.seq,
        dtype=args.dtype,
        device=args.device,
    )
    return build_template_model(workload)


# --------------------------------------------------------------------------- info


def cmd_info(args) -> int:
    from fable.core.device import hardware_report

    report = hardware_report()
    if args.json:
        _json_print(report)
        return 0
    gpu = report["gpu"]
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title="FABLE hardware report", show_header=True)
        table.add_column("Field")
        table.add_column("Value")
        rows = [
            ("GPU", gpu.get("name") or "not detected"),
            ("Compute capability", gpu.get("compute_capability") or "?"),
            ("SMs", str(gpu.get("multiprocessor_count") or "?")),
            ("VRAM", f"{gpu.get('total_memory_gib')} GiB" if gpu.get("total_memory_gib") else "unknown"),
            ("CUDA available", str(report["cuda_available"])),
            ("torch", f"{report['torch_version']} (cu{report['torch_cuda_build']})"),
            ("Triton", report["triton_version"] or "not installed"),
            ("Python", report["platform"]["python"]),
            ("OS", f"{report['platform']['os']} {report['platform']['release']}"),
        ]
        for key, value in rows:
            table.add_row(key, value)
        console.print(table)
        for issue in report["issues"]:
            console.print(f"[{ 'red' if issue['severity']=='error' else 'yellow' if issue['severity']=='warning' else 'cyan'}]{issue['severity']}[/]: {issue['message']}")
    except ImportError:
        for key, value in report.items():
            if not isinstance(value, dict):
                print(f"{key}: {value}")
        print("gpu:", json.dumps(gpu, indent=2))
    return 0


# ----------------------------------------------------------------------- doctor


def cmd_doctor(args) -> int:
    from fable.doctor import diagnose, render_text

    report = diagnose()
    if args.json:
        _json_print(report)
        return 0
    print(render_text(report))
    return 0 if report["summary"]["execution_ready"] or not args.strict else 1


# ----------------------------------------------------------------------- analyze


def cmd_analyze(args) -> int:
    import fable

    if args.source:
        result = fable.analyze_source(file_path=args.source) if Path(args.source).exists() else fable.analyze_source(source=args.source)
    else:
        model, x, _ = _template_inputs(args)
        result = fable.analyze(model, example_inputs=(x,))
    payload = result.as_dict()
    if args.json:
        _json_print(payload)
        return 0
    summary = payload["summary"]
    print(f"Model: {summary.get('model_class')}  source={summary['source_kind']}")
    print(f"Ops: {summary['op_count']}  unsupported={summary['unsupported_ops']}")
    print(f"Sequence: {' -> '.join(summary['sequence'])}")
    print(f"Decision: {summary['decision']}  pattern={summary.get('best_pattern')}  executable={summary['executable']}")
    if summary.get("dims"):
        print(f"Dims: {summary['dims']}  dtype={summary['dtype']}")
    print("\nWhy:")
    for reason in payload["plan"]["reasons"]:
        print(f"  - {reason}")
    if payload["plan"]["warnings"]:
        print("\nWarnings:")
        for warning in payload["plan"]["warnings"]:
            print(f"  - {warning}")
    return 0


# ---------------------------------------------------------------------- optimize


def cmd_optimize(args) -> int:
    import fable

    model, x, _ = _template_inputs(args)
    result = fable.optimize(
        model,
        example_inputs=(x,),
        strategy=args.strategy,
        max_candidates=args.trials,
        warmup=args.warmup,
        reps=args.reps,
        autotune=not args.no_autotune,
        benchmark=not args.no_benchmark,
    )
    payload = result.as_dict()
    if args.json:
        _json_print(payload)
    else:
        print(repr(result))
        if payload.get("comparison"):
            comparison = payload["comparison"]
            print(f"Baseline: {comparison['baseline_median_ms']:.4f} ms")
            print(f"Fused:    {comparison['optimized_median_ms']:.4f} ms")
            print(f"Speedup:  {comparison['speedup']:.2f}x")
        print(f"Verified: {payload['verified']}  kernel={result.plan.candidate.kernel if result.plan.candidate else None}")
        for note in payload["notes"]:
            print(f"  - {note}")
    if args.report:
        path = result.save_report(args.report)
        print(f"report written to {path}", file=sys.stderr)
    if args.export:
        path = result.export_kernel(args.export)
        print(f"kernel exported to {path}", file=sys.stderr)
    return 0


# --------------------------------------------------------------------- benchmark


def _lab_workload_from_args(args):
    from fable.api.schemas import LabWorkload

    return LabWorkload(
        kernel=args.kernel,
        M=args.M,
        K=args.K,
        H=args.H,
        N=args.N,
        dtype=args.dtype,
        activation=args.activation,
        gated=args.gated,
        device=args.device,
        warmup=args.warmup,
        reps=args.reps,
        seed=args.seed,
    )


def cmd_benchmark(args) -> int:
    from fable.api.workloads import build_lab_runtime
    from fable.benchmark.harness import compare, measure

    runtime = build_lab_runtime(_lab_workload_from_args(args))
    try:
        output = runtime.run(runtime.config)
        reference_output = runtime.reference()
        from fable.correctness.metrics import compare_tensors

        correctness = compare_tensors(reference_output, output)
        if not correctness["allclose"]:
            print("Verification FAILED; refusing to report a timing.", file=sys.stderr)
            _json_print(correctness)
            return 2
        fused = measure(
            lambda: runtime.run(runtime.config),
            label="fable_triton",
            device=runtime.device,
            warmup=args.warmup,
            reps=args.reps,
            backend="triton",
            dims=runtime.dims,
            dtype=runtime.dtype,
            config=runtime.config,
        )
        baseline = measure(
            runtime.reference,
            label="pytorch_reference",
            device=runtime.device,
            warmup=args.warmup,
            reps=args.reps,
            backend="pytorch",
            dims=runtime.dims,
            dtype=runtime.dtype,
        )
        comparison = compare(baseline, fused)
        payload = {
            "kernel": runtime.kernel,
            "dims": runtime.dims,
            "device": runtime.device,
            "correctness": correctness,
            "baseline": baseline.as_dict(include_samples=False),
            "optimized": fused.as_dict(include_samples=False),
            "comparison": comparison,
        }
        if args.json:
            _json_print(payload)
        else:
            print(f"{runtime.kernel} {runtime.dims} on {runtime.device}")
            print(f"  baseline {baseline.median_ms:.4f} ms | fused {fused.median_ms:.4f} ms | speedup {comparison['speedup']:.2f}x")
            print(f"  max_abs_error={correctness['max_abs_error']:.3e} verified={correctness['allclose']}")
        return 0
    finally:
        runtime.cleanup()


# ----------------------------------------------------------------------- verify


def cmd_verify(args) -> int:
    from fable.api.workloads import build_lab_runtime
    from fable.correctness.metrics import compare_tensors

    runtime = build_lab_runtime(_lab_workload_from_args(args))
    try:
        output = runtime.run(runtime.config)
        reference_output = runtime.reference()
        metrics = compare_tensors(reference_output, output)
        payload = {"kernel": runtime.kernel, "dims": runtime.dims, "metrics": metrics, "verified": metrics["allclose"]}
        if args.json:
            _json_print(payload)
        else:
            print(f"verified={metrics['allclose']} exact={metrics['exact_equal']}")
            print(
                f"max_abs={metrics['max_abs_error']:.3e} rmse={metrics['rmse']:.3e} "
                f"cosine={metrics['cosine_similarity']}"
            )
        return 0 if metrics["allclose"] else 2
    finally:
        runtime.cleanup()


# ---------------------------------------------------------------------- profile


def cmd_profile(args) -> int:
    from fable.api.schemas import ProfilerRequest
    from fable.api.routes.lab import profiler

    request = ProfilerRequest(
        kernel=args.kernel,
        dtype=args.dtype,
        activation=args.activation,
        gated=args.gated,
        m_values=[int(v) for v in args.m_values.split(",")],
        max_k=args.max_k,
        max_n=args.max_n,
        k_steps=args.k_steps,
        n_steps=args.n_steps,
        reps=args.reps,
        device=args.device,
    )
    payload = profiler(request)
    if args.json:
        _json_print(payload)
    else:
        print(f"{payload['kernel']} {payload['dtype']}")
        print(f"{'sweep':<9}{'M':>6}{'K':>7}{'N':>7}{'fused ms':>12}{'base ms':>12}{'speedup':>10}")
        for point in payload["points"]:
            if "error" in point:
                print(f"{point['sweep']:<9}{point['M']:>6}{point['K']:>7}{point['N']:>7}  ERROR: {point['error']}")
                continue
            print(
                f"{point['sweep']:<9}{point['M']:>6}{point['K']:>7}{point['N']:>7}"
                f"{point['fused_ms']:>12.4f}{point['baseline_ms']:>12.4f}{point['speedup']:>9.2f}x"
            )
    return 0


# ------------------------------------------------------------------------- chat


def cmd_chat(args) -> int:
    from fable.api.routes.chat import answer_question

    payload = answer_question(" ".join(args.message))
    if args.json:
        _json_print(payload)
    else:
        print(payload["reply"])
    return 0


# ------------------------------------------------------------------ templates


def cmd_templates(args) -> int:
    from fable.capture.templates import template_catalog

    catalog = template_catalog()
    if args.json:
        _json_print(catalog)
    else:
        for spec in catalog:
            print(f"{spec['key']:<18} {spec['label']:<32} dims={spec['dims']}")
    return 0


# ----------------------------------------------------------------------- explain


def cmd_explain(args) -> int:
    from fable.explanation.validate import ExplanationError
    from fable.research.why import why

    try:
        record = why(args.experiment)
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ExplanationError as exc:
        if args.json:
            _json_print({"available": False, "reason": str(exc)})
        else:
            print(f"experiment {args.experiment}: explanation unavailable - {exc}", file=sys.stderr)
        return 2
    if args.json:
        _json_print(record)
        return 0
    headline = record["headline"]
    performance = record["performance"]
    print(f"Experiment {record['experiment_id']} — {headline['label']}")
    print(f"  {headline['text']}")
    print(
        f"  baseline {performance['baseline_median_ms']} ms  "
        f"candidate {performance['candidate_median_ms']} ms  ratio {performance['ratio']}"
    )
    print(f"  strategy: {performance['candidate_strategy']}  samples: {performance['samples_n']}")
    counts = {status: len(items) for status, items in record["causes"].items()}
    print("  causes: " + ", ".join(f"{status}={count}" for status, count in counts.items()))
    print(f"  counter-tests executed: {sum(1 for item in record['counter_tests'] if item['executed'])}")
    missing = record["reproducibility"].get("kernel_source_sha256") or []
    print(f"  kernel source hashes: {len(missing)}")
    return 0


# --------------------------------------------------------------------- reproduce


def cmd_reproduce(args) -> int:
    from fable.repro.reproduce import reproduce, render_text

    try:
        result = reproduce(
            args.experiment,
            execute=not args.compare_only,
            warmup=args.warmup,
            reps=args.reps,
        )
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _json_print(result)
    else:
        print(render_text(result))
    return 0 if result["outcome"] in ("reproduced", "reproduced_with_variation") else 3


# ------------------------------------------------------------------------ export


def cmd_export(args) -> int:
    from fable.repro.archive import export_archive

    ids = [int(value) for value in args.experiment] if args.experiment else None
    try:
        report = export_archive(args.path, experiment_ids=ids, overwrite=args.overwrite)
    except (FileExistsError, LookupError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _json_print(report)
    else:
        print(f"Wrote {report['path']}")
        print(f"  sha256: {report['sha256']}")
        print(f"  experiments: {report['counts']['experiments']}  predictions: {report['counts']['predictions']}")
    return 0


# ------------------------------------------------------------------------ import


def cmd_import(args) -> int:
    from fable.repro.archive import import_archive

    try:
        report = import_archive(args.path, dry_run=args.dry_run)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _json_print(report)
    else:
        experiments = report["experiments"]
        print(("Dry run — " if report["dry_run"] else "") + f"Archive {report['archive']}")
        print(f"  experiments imported: {len(experiments['imported'])}  planned: {len(experiments['planned'])}")
        print(f"  duplicate experiments skipped: {experiments['skipped_duplicates']}")
        print(f"  predictions imported: {len(report['predictions']['imported'])}")
        if report["integrity_after"]:
            print(f"  integrity after import: {report['integrity_after']['integrity']}")
    return 0


# ------------------------------------------------------------------------- predict


def cmd_predict(args) -> int:
    from fable import store
    from fable.prediction.evaluate import evaluate_prediction
    from fable.prediction.metrics import prediction_metrics

    if args.action == "list":
        rows = store.list_predictions(limit=args.limit)
        payload = [
            {
                "prediction_id": row["prediction_id"],
                "registered_at": row["registered_at"],
                "origin": row["origin"],
                "method": ((row["registration"].get("context") or {}).get("method")),
                "evaluated": store.get_evaluation(row["prediction_id"]) is not None,
            }
            for row in rows
        ]
        if args.json:
            _json_print(payload)
        else:
            for row in payload:
                print(
                    f"{row['prediction_id']:<20} {row['method'] or '?':<12} "
                    f"evaluated={row['evaluated']} origin={row['origin']}"
                )
        return 0
    if args.action == "metrics":
        metrics = prediction_metrics()
        if args.json:
            _json_print(metrics)
        else:
            sample = metrics.get("sample") or {}
            direction = metrics.get("direction") or {}
            print(
                f"registered={sample.get('registered')} evaluated={sample.get('evaluated')} "
                f"pre-run scored={direction.get('scored')}"
            )
            print(f"reliability: {metrics.get('reliability')}")
        return 0
    if args.action == "evaluate":
        if not args.prediction or not args.experiment:
            print("error: predict evaluate needs --prediction and --experiment", file=sys.stderr)
            return 2
        try:
            evaluation = evaluate_prediction(args.prediction, int(args.experiment))
        except Exception as exc:
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        if args.json:
            _json_print(evaluation)
        else:
            print(
                f"Evaluated {evaluation['prediction_id']} against experiment "
                f"{evaluation.get('experiment_id')}: {evaluation.get('temporal_classification')}"
            )
        return 0
    parser_error = f"unknown predict action {args.action!r}"
    print(f"error: {parser_error}", file=sys.stderr)
    return 2


# -------------------------------------------------------------------------- report


def cmd_report(args) -> int:
    from fable.research.export import bundle, save, to_json, to_markdown
    from fable.research.index import build_index

    entries = build_index()
    if not entries:
        print("error: the store has no experiments to report", file=sys.stderr)
        return 2
    report = bundle(entries)
    content = to_json(report) if args.format == "json" else to_markdown(report)
    suffix = "json" if args.format == "json" else "md"
    if args.out:
        target = Path(args.out)
    else:
        stamp = report["generated_at"].replace(":", "").replace("-", "").split(".")[0]
        target = settings.reports_dir / f"research-{stamp}.{suffix}"
    save(target, content)
    if args.json:
        _json_print(
            {
                "path": str(target),
                "format": args.format,
                "experiments": report["counts"]["experiments"],
                "schema": report["schema"],
            }
        )
    else:
        print(f"Wrote {target} ({report['counts']['experiments']} experiments, {args.format})")
    return 0


# ------------------------------------------------------------------------ serve


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("fable.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


# ------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fable", description="FABLE — GPU compiler and kernel optimisation toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="Hardware and environment report")
    info.add_argument("--json", action="store_true")
    info.set_defaults(func=cmd_info)

    def add_template_args(p, include_trials: bool = False):
        p.add_argument("--template", default="gelu_mlp")
        p.add_argument("--dim", action="append", help="Override a dimension, e.g. --dim hidden=2048")
        p.add_argument("--batch", type=int, default=8)
        p.add_argument("--seq", type=int, default=None)
        p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
        p.add_argument("--device", default="auto")
        p.add_argument("--json", action="store_true")

    analyze = sub.add_parser("analyze", help="Capture and analyse a model")
    add_template_args(analyze)
    analyze.add_argument("--source", help="Python file path or source text for AST-only analysis")
    analyze.set_defaults(func=cmd_analyze)

    optimize = sub.add_parser("optimize", help="Run the full optimisation pipeline")
    add_template_args(optimize)
    optimize.add_argument("--strategy", default="grid", choices=["grid", "random", "bayes", "evolutionary", "grpo"])
    optimize.add_argument("--trials", type=int, default=12)
    optimize.add_argument("--warmup", type=int, default=10)
    optimize.add_argument("--reps", type=int, default=30)
    optimize.add_argument("--no-autotune", action="store_true")
    optimize.add_argument("--no-benchmark", action="store_true")
    optimize.add_argument("--report", help="Write a JSON report to this path")
    optimize.add_argument("--export", help="Write a standalone kernel file to this path")
    optimize.set_defaults(func=cmd_optimize)

    def add_lab_args(p):
        p.add_argument("--kernel", default="fused_mlp",
                       choices=["fused_mlp", "matmul", "matmul_gelu", "activation", "gated_elementwise", "softmax", "layernorm"])
        p.add_argument("--M", type=int, default=512)
        p.add_argument("--K", type=int, default=1024)
        p.add_argument("--H", type=int, default=2048)
        p.add_argument("--N", type=int, default=1024)
        p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
        p.add_argument("--activation", default="gelu")
        p.add_argument("--gated", action="store_true")
        p.add_argument("--device", default="auto")
        p.add_argument("--warmup", type=int, default=10)
        p.add_argument("--reps", type=int, default=30)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--json", action="store_true")

    benchmark = sub.add_parser("benchmark", help="Benchmark one kernel against PyTorch")
    add_lab_args(benchmark)
    benchmark.set_defaults(func=cmd_benchmark)

    verify = sub.add_parser("verify", help="Numerical verification of one kernel")
    add_lab_args(verify)
    verify.set_defaults(func=cmd_verify)

    profile = sub.add_parser("profile", help="M/K/N profiler")
    profile.add_argument("--kernel", default="matmul_gelu", choices=["fused_mlp", "matmul", "matmul_gelu"])
    profile.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    profile.add_argument("--activation", default="gelu")
    profile.add_argument("--gated", action="store_true")
    profile.add_argument("--m-values", default="1,8,32,128,512,1024")
    profile.add_argument("--max-k", type=int, default=4096)
    profile.add_argument("--max-n", type=int, default=4096)
    profile.add_argument("--k-steps", type=int, default=4)
    profile.add_argument("--n-steps", type=int, default=4)
    profile.add_argument("--reps", type=int, default=15)
    profile.add_argument("--device", default="auto")
    profile.add_argument("--json", action="store_true")
    profile.set_defaults(func=cmd_profile)

    chat = sub.add_parser("chat", help="Ask the terminal assistant")
    chat.add_argument("message", nargs="+")
    chat.add_argument("--json", action="store_true")
    chat.set_defaults(func=cmd_chat)

    templates = sub.add_parser("templates", help="List built-in model templates")
    templates.add_argument("--json", action="store_true")
    templates.set_defaults(func=cmd_templates)

    serve = sub.add_parser("serve", help="Run the API + dashboard server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=cmd_serve)

    doctor = sub.add_parser(
        "doctor",
        help="Diagnose installation, execution capability and stored records",
    )
    doctor.add_argument("--json", action="store_true")
    doctor.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 when kernel execution is unavailable (CPU-only history use is otherwise a valid mode)",
    )
    doctor.set_defaults(func=cmd_doctor)

    explain = sub.add_parser("explain", help="Explain why an experiment won or lost")
    explain.add_argument("experiment", type=int)
    explain.add_argument("--json", action="store_true")
    explain.set_defaults(func=cmd_explain)

    reproduce = sub.add_parser(
        "reproduce",
        help="Compare, rebuild and re-execute a stored experiment",
    )
    reproduce.add_argument("experiment", type=int)
    reproduce.add_argument("--compare-only", action="store_true", help="Compare without executing")
    reproduce.add_argument("--warmup", type=int, default=None)
    reproduce.add_argument("--reps", type=int, default=None)
    reproduce.add_argument("--json", action="store_true")
    reproduce.set_defaults(func=cmd_reproduce)

    export = sub.add_parser("export", help="Write a portable archive of stored experiments")
    export.add_argument("path")
    export.add_argument("--experiment", type=int, action="append", help="Repeatable; default all")
    export.add_argument("--overwrite", action="store_true")
    export.add_argument("--json", action="store_true")
    export.set_defaults(func=cmd_export)

    importer = sub.add_parser("import", help="Validate and import a portable archive")
    importer.add_argument("path")
    importer.add_argument("--dry-run", action="store_true")
    importer.add_argument("--json", action="store_true")
    importer.set_defaults(func=cmd_import)

    predict = sub.add_parser("predict", help="Inspect or evaluate pre-run predictions")
    predict.add_argument("action", choices=["list", "evaluate", "metrics"])
    predict.add_argument("--prediction", default=None)
    predict.add_argument("--experiment", type=int, default=None)
    predict.add_argument("--limit", type=int, default=100)
    predict.add_argument("--json", action="store_true")
    predict.set_defaults(func=cmd_predict)

    report = sub.add_parser("report", help="Write a research report from the store")
    report.add_argument("--out", default=None)
    report.add_argument("--format", choices=["markdown", "json"], default="markdown")
    report.add_argument("--json", action="store_true")
    report.set_defaults(func=cmd_report)

    return parser


def _utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    args = build_parser().parse_args(argv)
    settings.ensure_dirs()
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
