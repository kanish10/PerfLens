"""perflens CLI: run | baseline set | detect | triage | report | gate | dashboard | tune | train."""

from __future__ import annotations

import csv
import json
import os
import re
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import click
import yaml

from perflens import collect, detect, report, store, triage
from perflens.models import Finding, RunInfo, Suite, SuiteEntry, TriageReport
from perflens.train import report as train_report
from perflens.tune import agent as tune_agent
from perflens.tune import db as tune_db
from perflens.tune import report as tune_report
from perflens.tune import runner as tune_runner
from perflens.tune import space as tune_space
from perflens.tune import strategies as tune_strategies

DEFAULT_DB = "perflens.db"
DEFAULT_SUITE = "suite.yaml"


def _load_suite(path: str) -> Suite:
    data = yaml.safe_load(Path(path).read_text())
    return Suite(**data)


def _suite_hash(path: str) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _git(*args: str) -> str:
    try:
        proc = subprocess.run(["git", *args], capture_output=True, text=True)
    except FileNotFoundError:
        return "unknown"
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _nvidia_smi_field(query: str) -> str:
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return "unknown"
    if proc.returncode != 0:
        return "unknown"
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return lines[0] if lines else "unknown"


def _cuda_version() -> str:
    try:
        proc = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    except FileNotFoundError:
        return "unknown"
    if proc.returncode != 0:
        return "unknown"
    m = re.search(r"CUDA Version:\s*([\d.]+)", proc.stdout)
    return m.group(1) if m else "unknown"


def _print_findings_table(findings: list[Finding]) -> None:
    if not findings:
        click.echo("no findings against baseline")
        return
    for f in findings:
        click.echo(
            f"[{report.severity_label(f)}] {f.entry}/{f.kernel} {f.metric}: "
            f"{f.base_median:.0f} -> {f.new_median:.0f} ({f.delta_pct:+.2f}%)"
        )


def _load_findings(conn, run_id: int, findings_json: str | None) -> list[Finding]:
    if findings_json:
        return [Finding(**d) for d in json.loads(Path(findings_json).read_text())]
    return detect.detect_regressions(conn, run_id)


@click.group()
@click.version_option(package_name="perflens")
def main() -> None:
    """PerfLens -- CUDA kernel performance-regression triage agent."""


@main.command("run")
@click.option("--suite", default=DEFAULT_SUITE, show_default=True)
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--branch", default=None, help="Override detected git branch")
@click.option("--git-sha", default=None, help="Override detected git sha")
@click.option("--entry", "entry_names", multiple=True, help="Restrict to specific suite entries")
@click.option("--ncu-path", default="ncu", show_default=True)
@click.option(
    "--print-run-id",
    is_flag=True,
    help="Print only the new run id to stdout (for CI: run_id=$(perflens run ... --print-run-id))",
)
def run_cmd(
    suite: str,
    db: str,
    branch: str | None,
    git_sha: str | None,
    entry_names: tuple[str, ...],
    ncu_path: str,
    print_run_id: bool,
) -> None:
    """Collect the kernel suite (or a subset) into SQLite via Nsight Compute."""
    s = _load_suite(suite)
    entries = [e for e in s.entries if not entry_names or e.name in entry_names]
    if not entries:
        raise click.ClickException("no matching suite entries")

    conn = store.get_connection(db)
    store.init_db(conn)

    run_info = RunInfo(
        ts=datetime.now(UTC).isoformat(),
        git_sha=git_sha or _git("rev-parse", "HEAD"),
        branch=branch or _git("rev-parse", "--abbrev-ref", "HEAD"),
        gpu=s.gpu or _nvidia_smi_field("name"),
        driver=_nvidia_smi_field("driver_version"),
        cuda_version=_cuda_version(),
        suite_hash=_suite_hash(suite),
    )
    run_id = store.insert_run(conn, run_info)

    total = 0
    for e in entries:
        if not print_run_id:
            click.echo(f"collecting {e.name} ({s.reps} reps)...")
        records = collect.run_entry(e, s.reps, ncu_path=ncu_path)
        total += store.insert_kernel_results(conn, run_id, records)

    if print_run_id:
        click.echo(str(run_id))
    else:
        click.echo(f"run {run_id}: stored {total} kernel_results rows")


@main.group("baseline")
def baseline_group() -> None:
    """Manage regression baselines."""


@baseline_group.command("set")
@click.option("--run", "run_id", required=True, type=int)
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option(
    "--entry",
    "entry_names",
    multiple=True,
    help="Restrict to specific suite entries (default: every entry in the run)",
)
def baseline_set(run_id: int, db: str, entry_names: tuple[str, ...]) -> None:
    """Write medians + MADs for every metric of every (entry, kernel) in a run."""
    conn = store.get_connection(db)
    store.init_db(conn)
    run = store.get_run(conn, run_id)
    if run is None:
        raise click.ClickException(f"no such run: {run_id}")

    entry_kernels = store.list_entry_kernels(conn, run_id)
    if entry_names:
        entry_kernels = [(e, k) for e, k in entry_kernels if e in entry_names]

    now = datetime.now(UTC).isoformat()
    count = 0
    for entry, kernel in entry_kernels:
        for metric, (median, mad) in store.compute_medians(conn, run_id, entry, kernel).items():
            store.set_baseline(conn, entry, kernel, metric, median, mad, run_id, now)
            count += 1
    click.echo(f"baseline set: {count} (entry, kernel, metric) row(s) from run {run_id}")


@main.command("detect")
@click.option("--run", "run_id", required=True, type=int)
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--threshold", default=detect.DEFAULT_THRESHOLD, show_default=True, type=float)
@click.option("--json-out", default=None, type=click.Path())
def detect_cmd(run_id: int, db: str, threshold: float, json_out: str | None) -> None:
    """Print (and optionally save) findings for a run against its baseline."""
    conn = store.get_connection(db)
    store.init_db(conn)
    findings = detect.detect_regressions(conn, run_id, threshold=threshold)
    _print_findings_table(findings)
    if json_out:
        Path(json_out).write_text(json.dumps([f.model_dump() for f in findings], indent=2))
        click.echo(f"wrote {json_out}")


@main.command("triage")
@click.option("--run", "run_id", required=True, type=int)
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--suite", default=DEFAULT_SUITE, show_default=True)
@click.option("--findings-json", default=None, type=click.Path(exists=True))
@click.option(
    "--base-sha",
    default=None,
    help="Override: normally each entry's source commits are resolved per-entry "
    "from recorded history (see TriageContext.resolve_shas); only set this "
    "together with --head-sha to force one pair for every entry",
)
@click.option("--head-sha", default=None, help="See --base-sha")
@click.option(
    "--model",
    default=triage.DEFAULT_MODEL,
    show_default=True,
    help="A 'claude-*' model routes to Anthropic (needs ANTHROPIC_API_KEY); any other "
    "model name routes to Groq's OpenAI-compatible API via groq_adapter (needs "
    "GROQ_API_KEY and the 'groq' extra installed).",
)
@click.option("--out", default=None, type=click.Path())
def triage_cmd(
    run_id: int,
    db: str,
    suite: str,
    findings_json: str | None,
    base_sha: str | None,
    head_sha: str | None,
    model: str,
    out: str | None,
) -> None:
    """Run the triage agent over a run's findings. Requires ANTHROPIC_API_KEY (default
    model) or GROQ_API_KEY (--model <a non-claude-* model>)."""
    conn = store.get_connection(db)
    store.init_db(conn)
    s = _load_suite(suite)
    entries = {e.name: e for e in s.entries}
    findings = _load_findings(conn, run_id, findings_json)

    ctx = triage.TriageContext(
        conn=conn,
        entries=entries,
        findings=findings,
        run_id=run_id,
        base_sha=base_sha,
        head_sha=head_sha,
    )
    try:
        result = triage.run_triage(ctx, model=model)
    except triage.TriageError as exc:
        raise click.ClickException(str(exc)) from exc

    out_path = out or "reports/triage.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(result.model_dump_json(indent=2))
    click.echo(f"wrote {out_path} ({len(result.findings)} triaged finding(s))")


@main.command("report")
@click.option("--run", "run_id", required=True, type=int)
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--findings-json", default=None, type=click.Path(exists=True))
@click.option("--triage-json", default=None, type=click.Path(exists=True))
@click.option("--nightly", is_flag=True)
@click.option("--pr", "pr_number", default=None, type=int)
@click.option("--out", default=None, type=click.Path())
def report_cmd(
    run_id: int,
    db: str,
    findings_json: str | None,
    triage_json: str | None,
    nightly: bool,
    pr_number: int | None,
    out: str | None,
) -> None:
    """Render a Markdown report; commit it nightly, or post it as a PR comment."""
    conn = store.get_connection(db)
    store.init_db(conn)
    run = store.get_run(conn, run_id)
    if run is None:
        raise click.ClickException(f"no such run: {run_id}")

    findings = _load_findings(conn, run_id, findings_json)
    triage_report = (
        TriageReport(**json.loads(Path(triage_json).read_text())) if triage_json else None
    )

    md = report.render_markdown(dict(run), findings, triage_report)

    if out:
        out_path = out
    elif nightly:
        out_path = f"reports/{run['ts'][:10]}.md"
    else:
        out_path = "reports/pr-preview.md"
    report.write_report(out_path, md)
    click.echo(f"wrote {out_path}")

    if pr_number is not None:
        report.post_pr_comment(pr_number, md)
        click.echo(f"posted comment on PR #{pr_number}")


@main.command("gate")
@click.option("--run", "run_id", required=True, type=int)
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--suite", default=DEFAULT_SUITE, show_default=True)
@click.option("--base-sha", default=None)
@click.option("--head-sha", default=None)
@click.option("--pr", "pr_number", default=None, type=int)
@click.option("--skip-triage", is_flag=True, help="Detect + report only, skip the agent call")
@click.option("--out", default=None, type=click.Path())
def gate_cmd(
    run_id: int,
    db: str,
    suite: str,
    base_sha: str | None,
    head_sha: str | None,
    pr_number: int | None,
    skip_triage: bool,
    out: str | None,
) -> None:
    """detect -> triage -> report -> (PR comment + commit status).

    Exits nonzero if any `major` regression is found -- this is the PR gate.
    """
    conn = store.get_connection(db)
    store.init_db(conn)
    run = store.get_run(conn, run_id)
    if run is None:
        raise click.ClickException(f"no such run: {run_id}")

    findings = detect.detect_regressions(conn, run_id)
    _print_findings_table(findings)

    triage_report = None
    if findings and not skip_triage:
        s = _load_suite(suite)
        entries = {e.name: e for e in s.entries}
        # base_sha/head_sha default to None -- each entry's source commits
        # are then resolved per-entry from recorded history (see
        # TriageContext.resolve_shas), since entries can live in different
        # sibling repos with independent commit histories from this repo's.
        ctx = triage.TriageContext(
            conn=conn,
            entries=entries,
            findings=findings,
            run_id=run_id,
            base_sha=base_sha,
            head_sha=head_sha,
        )
        try:
            triage_report = triage.run_triage(ctx)
        except triage.TriageError as exc:
            click.echo(f"warning: triage failed, continuing without narrative: {exc}", err=True)

    md = report.render_markdown(dict(run), findings, triage_report)
    out_path = out or (f"reports/pr-{pr_number}.md" if pr_number else f"reports/{run['ts'][:10]}.md")
    report.write_report(out_path, md)
    click.echo(f"wrote {out_path}")

    major = [f for f in findings if f.kind == "regression" and f.severity == "major"]

    if pr_number is not None:
        try:
            report.post_pr_comment(pr_number, md)
            report.set_commit_status(
                run["git_sha"],
                "failure" if major else "success",
                f"{len(major)} major regression(s)" if major else "no major regressions",
            )
        except RuntimeError as exc:
            click.echo(f"warning: gh posting failed: {exc}", err=True)

    if major:
        raise SystemExit(1)


@main.command("dashboard")
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True, type=int)
@click.option("--reload", is_flag=True, help="Auto-reload on code changes (development only)")
def dashboard_cmd(db: str, host: str, port: int, reload: bool) -> None:
    """Serve the read-only dashboard API (M7 stretch) over the SQLite store."""
    try:
        import uvicorn
    except ImportError as exc:
        raise click.ClickException(
            "the dashboard needs the optional deps: pip install -e '.[dashboard]'"
        ) from exc

    os.environ["PERFLENS_DB"] = db
    uvicorn.run("perflens.dashboard.api:app", host=host, port=port, reload=reload)


# ---------------------------------------------------------------------------
# perflens tune: compiler-in-the-loop tuning of gpu-engine kernels
# ---------------------------------------------------------------------------

DEFAULT_ENGINE_DIR = "../gpu-engine"
DEFAULT_TUNE_OUT = "results/tune"


@main.group("tune")
def tune_group() -> None:
    """Search compile flags and launch parameters for a gpu-engine kernel."""


@tune_group.command("spaces")
def tune_spaces_cmd() -> None:
    """List the kernels that can be tuned and their search spaces."""
    for space in tune_space.SPACES.values():
        click.echo(json.dumps(space.describe()))


@tune_group.command("run")
@click.option("--kernel", required=True, type=click.Choice(sorted(tune_space.SPACES)))
@click.option("--batch", default=8, show_default=True, type=int)
@click.option("--strategy", required=True, type=click.Choice(tune_strategies.STRATEGIES))
@click.option(
    "--budget",
    default=20,
    show_default=True,
    type=int,
    help="Evaluations per run, counting the default config (ignored by exhaustive)",
)
@click.option("--seed", default=1, show_default=True, type=int)
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--engine-dir", default=DEFAULT_ENGINE_DIR, show_default=True)
@click.option(
    "--runner",
    "runner_kind",
    default="local",
    show_default=True,
    type=click.Choice(["local", "fake"]),
    help="local = build and time on this machine's GPU; fake = synthetic landscape (no GPU, for dry runs)",
)
@click.option("--model", default=triage.DEFAULT_MODEL, show_default=True, help="Agent model (agent only)")
@click.option("--samples", default=200, show_default=True, type=int)
@click.option("--inner", default=10, show_default=True, type=int)
@click.option("--warmup", default=20, show_default=True, type=int)
def tune_run_cmd(
    kernel: str,
    batch: int,
    strategy: str,
    budget: int,
    seed: int,
    db: str,
    engine_dir: str,
    runner_kind: str,
    model: str,
    samples: int,
    inner: int,
    warmup: int,
) -> None:
    """Run one search strategy for one kernel and batch size, recording every evaluation."""
    space = tune_space.get_space(kernel)
    runner: tune_runner.Runner
    if runner_kind == "fake":
        runner = tune_runner.FakeRunner(seed=seed)
        gpu, driver, engine_sha = "fake", "fake", None
    else:
        try:
            runner = tune_runner.LocalGpuRunner(engine_dir, samples=samples, inner=inner, warmup=warmup)
        except tune_runner.RunnerError as exc:
            raise click.ClickException(str(exc)) from exc
        gpu, driver = _nvidia_smi_field("name"), _nvidia_smi_field("driver_version")
        engine_sha = collect._git_sha(engine_dir)

    if strategy == "exhaustive":
        budget = space.size
    if budget < 1:
        raise click.ClickException("--budget must be at least 1")

    conn = store.get_connection(db)
    store.init_db(conn)
    tune_db.init_tune_db(conn)
    run_id = tune_db.insert_run(
        conn,
        kernel=kernel,
        batch=batch,
        strategy=strategy,
        seed=seed,
        budget=budget,
        gpu=gpu,
        driver=driver,
        engine_sha=engine_sha,
        model=model if strategy == "agent" else None,
        space=space.describe(),
    )

    def on_eval(rec: tune_strategies.EvalRecord) -> None:
        tune_db.insert_eval(conn, run_id, rec)
        r = rec.result
        status = "ok" if r.correct else ("INCORRECT" if r.build_ok else "BUILD FAILED")
        click.echo(
            f"  #{rec.idx:>3} {r.config.short():<28} {status:<12} "
            f"{'' if r.median_us is None else f'{r.median_us:.3f} us'} "
            f"regs={r.registers} compile={'' if r.compile_ms is None else f'{r.compile_ms / 1000:.1f}s'}"
        )

    ev = tune_strategies.Evaluator(space, runner, batch, budget, on_eval=on_eval)
    click.echo(f"tune run {run_id}: {kernel} batch={batch} strategy={strategy} budget={budget} seed={seed}")
    try:
        if strategy == "exhaustive":
            outcome = tune_strategies.run_exhaustive(ev)
        elif strategy == "random":
            outcome = tune_strategies.run_random(ev, seed)
        elif strategy == "evo":
            outcome = tune_strategies.run_evolutionary(ev, seed)
        else:
            outcome = tune_agent.run_agent(ev, model=model)
    except triage.TriageError as exc:
        tune_db.finish_run(conn, run_id, "agent_error", 0)
        raise click.ClickException(f"agent failed after {len(ev.records)} evaluations: {exc}") from exc

    tune_db.finish_run(conn, run_id, outcome.stop_reason, outcome.invalid_proposals)
    best = ev.best()
    default = ev.records[0].result if ev.records else None
    if best is None:
        click.echo(f"run {run_id} finished ({outcome.stop_reason}): no correct configuration found")
        return
    line = f"run {run_id} finished ({outcome.stop_reason}): best #{best.idx} {best.result.config.short()} "
    line += f"{best.result.median_us:.3f} us"
    if default is not None and default.median_us and default.correct:
        line += f" ({default.median_us / best.result.fitness:.2f}x vs. default {default.median_us:.3f} us)"
    if outcome.invalid_proposals:
        line += f", {outcome.invalid_proposals} invalid proposals"
    click.echo(line)


@tune_group.command("report")
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--out", "out_dir", default=DEFAULT_TUNE_OUT, show_default=True, type=click.Path())
def tune_report_cmd(db: str, out_dir: str) -> None:
    """Write summary.csv and REPORT.md (with a claims ledger) from all finished tuning runs."""
    conn = store.get_connection(db)
    tune_db.init_tune_db(conn)
    csv_path, md_path = tune_report.write_report(conn, Path(out_dir), db)
    click.echo(f"wrote {csv_path} and {md_path}")


@tune_group.command("verify")
@click.option("--kernel", required=True, type=click.Choice(sorted(tune_space.SPACES)))
@click.option("--batch", default=8, show_default=True, type=int)
@click.option("--db", default=DEFAULT_DB, show_default=True)
@click.option("--engine-dir", default=DEFAULT_ENGINE_DIR, show_default=True)
@click.option("--ncu-path", default="ncu", show_default=True)
@click.option("--reps", default=5, show_default=True, type=int)
@click.option("--out", "out_dir", default=DEFAULT_TUNE_OUT, show_default=True, type=click.Path())
def tune_verify_cmd(
    kernel: str, batch: int, db: str, engine_dir: str, ncu_path: str, reps: int, out_dir: str
) -> None:
    """Re-measure the default and the exhaustive-best config with Nsight Compute.

    Stored as a normal PerfLens run (branch "tune-verify"), so it also shows up
    in the dashboard, and appended to <out>/ncu_verify.csv.
    """
    space = tune_space.get_space(kernel)
    conn = store.get_connection(db)
    store.init_db(conn)
    tune_db.init_tune_db(conn)
    _, truth = tune_report.summarize(conn)
    gt = truth.get((kernel, batch))
    if gt is None or gt.best_key is None:
        raise click.ClickException(f"no exhaustive run for {kernel} batch {batch}; run that first")
    try:
        runner = tune_runner.LocalGpuRunner(engine_dir)
    except tune_runner.RunnerError as exc:
        raise click.ClickException(str(exc)) from exc

    run_id = store.insert_run(
        conn,
        RunInfo(
            ts=datetime.now(UTC).isoformat(),
            git_sha=_git("rev-parse", "HEAD"),
            branch="tune-verify",
            gpu=_nvidia_smi_field("name"),
            driver=_nvidia_smi_field("driver_version"),
            cuda_version=_cuda_version(),
            suite_hash=f"tune:{kernel}:b{batch}",
        ),
    )
    best_cfg = tune_space.TuneConfig(**json.loads(gt.best_key))
    rows = []
    for label, cfg in (("default", space.default), ("best", best_cfg)):
        binary = runner.binary_for(space, cfg)
        entry = SuiteEntry(
            name=f"tune.{kernel}.b{batch}.{label}",
            cwd=str(Path(engine_dir).resolve()),
            cmd=f"{binary} --batch {batch} --samples 1 --inner {reps} --warmup 2",
            kernel_regex=space.kernel_regex,
            source_paths=list(space.source_files),
        )
        try:
            records = collect.run_entry(entry, reps, ncu_path=ncu_path)
        except collect.CollectionError as exc:
            raise click.ClickException(str(exc)) from exc
        store.insert_kernel_results(conn, run_id, records)
        durations = [r.duration_ns for r in records]
        rows.append(
            {
                "run_id": run_id,
                "kernel": kernel,
                "batch": batch,
                "label": label,
                "config": cfg.short(),
                "reps": len(records),
                "median_duration_ns": statistics.median(durations) if durations else None,
                "regs_per_thread": records[0].regs_per_thread if records else None,
                "occupancy_pct": statistics.median(
                    [r.occupancy_pct for r in records if r.occupancy_pct is not None] or [0.0]
                ),
            }
        )
        click.echo(
            f"{label:<8} {cfg.short():<28} {rows[-1]['median_duration_ns']} ns (ncu, {len(records)} reps)"
        )

    out_path = Path(out_dir) / "ncu_verify.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.exists()
    with out_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
    click.echo(f"perflens run {run_id} stored; appended {out_path}")


# ---------------------------------------------------------------------------
# perflens train: distributed-training performance vs. model quality
# (the runs themselves launch with torchrun -m perflens.train.run)
# ---------------------------------------------------------------------------

DEFAULT_TRAIN_RUNS = "results/train"


@main.group("train")
def train_group() -> None:
    """Report on multi-GPU training runs: throughput, attribution, and quality vs. noise."""


@train_group.command("report")
@click.option("--runs", "runs_dir", default=DEFAULT_TRAIN_RUNS, show_default=True,
              help="Directory holding one sub-directory per run (each with summary.json)")
@click.option("--out", default=None, help="Output path (default: <runs>/REPORT.md)")
@click.option("--tps-threshold", default=train_report.TPS_THRESHOLD, show_default=True, type=float)
@click.option("--loss-threshold", default=train_report.LOSS_THRESHOLD, show_default=True, type=float)
@click.option(
    "--plots/--no-plots", default=True, show_default=True, help="Write PNG loss curves (matplotlib)"
)
def train_report_cmd(runs_dir: str, out: str | None, tps_threshold: float, loss_threshold: float,
                     plots: bool) -> None:
    """Write REPORT.md from every run's summary.json."""
    path = train_report.write_report(
        runs_dir, out or str(Path(runs_dir) / "REPORT.md"), tps_threshold, loss_threshold, plots
    )
    click.echo(f"wrote {path}")


@train_group.command("diagnose")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
def train_diagnose_cmd(run_dir: str) -> None:
    """Print one run's step-time breakdown and diagnosis."""
    s = json.loads((Path(run_dir) / "summary.json").read_text())
    t = s["throughput"]
    click.echo(f"{s['run_name']}: {s['env']['world_size']} rank(s), {t['tokens_per_s']:,.0f} tok/s, "
               f"{t['step_ms']:.1f} ms/step")
    for r in s["ranks"]:
        win = r.get("window") or {}
        click.echo(
            f"  rank {r['rank']}: step {r['step_ms']:.1f} ms | data {r['data_wait_ms']:.1f} | "
            f"fwd {r['forward_ms']:.1f} | bwd {r['backward_ms']:.1f} | opt {r['optimizer_ms']:.1f} | "
            f"comm {win.get('comm_ms', float('nan')):.1f} | "
            f"exposed {win.get('exposed_comm_ms', float('nan')):.1f}"
        )
    for d in s["diagnosis"]:
        click.echo(f"  -> {d['summary']}")


@train_group.command("prepare-data")
@click.option(
    "--source", type=click.Choice(["tinystories", "text"]), default="tinystories", show_default=True
)
@click.option("--text-file", default=None, type=click.Path(exists=True, dir_okay=False),
              help="With --source text: one document per blank-line-separated block")
@click.option("--tokenizer", type=click.Choice(["gpt2", "bytes"]), default="gpt2", show_default=True)
@click.option("--out", "out_dir", default="data/tinystories", show_default=True)
@click.option("--max-docs", default=None, type=int, help="Cap on training documents")
@click.option("--val-docs", default=5000, show_default=True, type=int)
def train_prepare_data_cmd(source: str, text_file: str | None, tokenizer: str, out_dir: str,
                           max_docs: int | None, val_docs: int) -> None:
    """Tokenize a corpus into train.bin / val.bin (uint16) for the training runs."""
    from perflens.train import data as train_data  # imports numpy/torch only when used

    if source == "text":
        if text_file is None:
            raise click.ClickException("--source text needs --text-file")
        docs = [d.strip() for d in Path(text_file).read_text().split("\n\n") if d.strip()]
        if len(docs) <= val_docs:
            raise click.ClickException(f"need more than --val-docs={val_docs} documents, got {len(docs)}")
        train_docs, val_texts = docs[val_docs:][:max_docs], docs[:val_docs]
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise click.ClickException("TinyStories needs: pip install -e '.[train-data]'") from exc
        ds = load_dataset("roneneldan/TinyStories")
        train_split = ds["train"] if max_docs is None else ds["train"].select(range(max_docs))
        train_docs = train_split["text"]
        val_texts = ds["validation"].select(range(min(val_docs, len(ds["validation"]))))["text"]
    counts = train_data.prepare_dataset(train_docs, val_texts, out_dir, tokenizer)
    click.echo(f"wrote {out_dir}: {counts['train_tokens']:,} train / {counts['val_tokens']:,} val tokens "
               f"({tokenizer})")


if __name__ == "__main__":
    main()
