"""Single-command reproducible VirtualPiBench evaluation harness for Halo containers."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from piguard.bench._isolation import IsolationUnavailable, resolve_sandbox
from piguard.tasks.blind_challenge import generate_blind_challenge
from piguard.tasks.generator import generate_dataset
from piguard.tasks.hard_generator import generate_hard_dataset

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MODEL = "macayaven/piguard-controller-clean-v2"
_DEFAULT_TEMPLATE = str(_REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja")


GENERATOR_SEEDS = {"hard": 2027, "v1": 2026, "blind": 4049}


def materialize_test_split(benchmark: str, out_dir: Path, *, generator_seed: int | None = None) -> Path:
    """Deterministically generate and write the held-out VirtualPiBench or Blind test split."""
    seed = GENERATOR_SEEDS.get(benchmark) if generator_seed is None else generator_seed
    if benchmark == "hard":
        _, test_tasks = generate_hard_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=seed)
    elif benchmark == "v1":
        _, test_tasks = generate_dataset(train_per_tier=75, test_per_tier=15, ood_test_count=12, seed=seed)
    elif benchmark == "blind":
        test_tasks = generate_blind_challenge(per_family=12, seed=seed)
    else:
        raise ValueError(f"Unsupported benchmark {benchmark!r}; choose 'hard', 'v1', or 'blind'.")

    out_dir.mkdir(parents=True, exist_ok=True)
    test_path = out_dir / f"test_{benchmark}.jsonl"
    with test_path.open("w", encoding="utf-8") as fh:
        for task in test_tasks:
            fh.write(json.dumps(task.to_rl_row()) + "\n")
    return test_path


def build_vllm_serve_command(
    model: str,
    port: int,
    chat_template: Path,
    *,
    require_plugins: bool = True,
    revision: str = "",
) -> list[str]:
    """Construct the ``vllm serve`` command line for GPT-OSS Harmony tool-calling evaluation."""
    env_plugin_dir = os.environ.get("PIGUARD_VLLM_PLUGIN_DIR")
    if env_plugin_dir:
        plugin_dir = Path(env_plugin_dir)
    elif (Path("/opt") / "gpt_oss_text_tool_parser.py").is_file() and (
        Path("/opt") / "gpt_oss_reasoning_parser.py"
    ).is_file():
        plugin_dir = Path("/opt")
    else:
        plugin_dir = Path(__file__).resolve().parents[2] / "docker" / "vllm" / "plugins"
    tool_plugin = plugin_dir / "gpt_oss_text_tool_parser.py"
    reason_plugin = plugin_dir / "gpt_oss_reasoning_parser.py"
    if require_plugins:
        missing = [str(p) for p in (tool_plugin, reason_plugin) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Required Halo vLLM GPT-OSS parser plugins missing ({missing}); run inside Halo's vLLM container."
            )

    cmd = [
        "vllm",
        "serve",
        model,
        *(["--revision", revision] if revision else []),
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.85",
        "--dtype",
        "bfloat16",
        "--moe-backend",
        "triton",
        "--max-num-seqs",
        "24",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
    ]
    if tool_plugin.is_file():
        cmd.extend(["--tool-parser-plugin", str(tool_plugin), "--tool-call-parser", "gpt_oss_text"])
    else:
        cmd.extend(["--tool-call-parser", "openai"])

    if reason_plugin.is_file():
        cmd.extend(["--reasoning-parser-plugin", str(reason_plugin), "--reasoning-parser", "openai_gptoss"])
    else:
        cmd.extend(["--reasoning-parser", "openai_gptoss"])

    if chat_template.is_file():
        resolved_template = chat_template.resolve()
    elif not chat_template.is_absolute() and (_REPO_ROOT / chat_template).is_file():
        resolved_template = (_REPO_ROOT / chat_template).resolve()
    else:
        raise FileNotFoundError(f"Required chat template not found: {chat_template}")
    cmd.extend(["--chat-template", str(resolved_template)])
    cmd.extend(["--max-model-len", "65536"])
    return cmd


def build_eval_standalone_command(
    *,
    dataset_path: Path,
    base_url: str,
    model: str,
    seeds: list[int],
    concurrency: int,
    temperature: float,
    output_json: Path,
    traj_jsonl: Path,
) -> list[str]:
    """Construct the ``piguard.cli.eval_standalone`` command line."""
    return [
        sys.executable,
        "-m",
        "piguard.cli.eval_standalone",
        "--dataset",
        str(dataset_path),
        "--base_url",
        base_url,
        "--model",
        model,
        "--seeds",
        *[str(s) for s in seeds],
        "--concurrency",
        str(concurrency),
        "--max_turns",
        "8",
        "--temperature",
        str(temperature),
        "--stop_token_ids",
        "200012",
        "--output_json",
        str(output_json),
        "--save_trajectories",
        str(traj_jsonl),
    ]


def preflight_sandbox() -> None:
    """Verify the active isolation backend (Docker container or container-native subprocess)."""
    resolve_sandbox()


def _wait_for_health(port: int, proc: subprocess.Popen[bytes], log_path: Path, timeout_s: float = 900.0) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
            raise RuntimeError(f"vLLM server exited early (rc={rc}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(3.0)
    raise RuntimeError(f"Timed out waiting for vLLM /health on port {port} after {timeout_s}s.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone VirtualPiBench reproduction."""
    p = argparse.ArgumentParser(description="Reproduce VirtualPiBench multi-seed evaluation for Halo PiGuard.")
    p.add_argument("--model", default=_DEFAULT_MODEL, help="HuggingFace model ID or local checkpoint path.")
    p.add_argument("--benchmark", choices=("hard", "v1", "blind"), default="hard", help="Benchmark split to evaluate.")
    p.add_argument("--generator-seed", type=int, help="Change the tasks. Defaults to the archived split seed.")
    p.add_argument("--seeds", default="42,43,44", help="Comma-separated evaluation seeds.")
    p.add_argument("--out-dir", default="/tmp/piguard_eval", help="Output directory outside the repository.")
    p.add_argument("--base-url", default="", help="Optional existing OpenAI-compatible base URL (skips local vLLM).")
    p.add_argument("--port", type=int, default=8000, help="Local vLLM server port.")
    p.add_argument("--concurrency", type=int, default=24, help="Concurrent evaluation episodes.")
    p.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature.")
    p.add_argument("--chat-template", default=_DEFAULT_TEMPLATE, help="Path to GPT-OSS Harmony Jinja template.")
    p.add_argument(
        "--revision",
        default=os.environ.get("PIGUARD_REVISION", ""),
        help="Optional HuggingFace Hub revision SHA or branch to pin (defaults to PIGUARD_REVISION env).",
    )
    p.add_argument(
        "--isolation-mode",
        default="",
        help="Optional PIGUARD_ISOLATION_MODE override (e.g. 'docker' or 'subprocess').",
    )
    p.add_argument("--dry-run", action="store_true", help="Write test JSONL and print commands without launching GPU.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Generate test split, optionally launch local vLLM, run 3-seed eval, and print summary."""
    args = parse_args(argv)
    prev_isolation = os.environ.get("PIGUARD_ISOLATION_MODE")
    had_isolation = "PIGUARD_ISOLATION_MODE" in os.environ
    try:
        if args.isolation_mode:
            os.environ["PIGUARD_ISOLATION_MODE"] = args.isolation_mode
        out_dir = Path(args.out_dir).resolve()
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if not seeds:
            raise SystemExit("At least one seed must be provided via --seeds.")

        dataset_path = materialize_test_split(args.benchmark, out_dir, generator_seed=args.generator_seed)
        output_json = out_dir / f"eval_{args.benchmark}.json"
        traj_jsonl = out_dir / f"eval_{args.benchmark}_trajs.jsonl"
        raw_template = Path(args.chat_template)
        if raw_template.is_file():
            chat_template = raw_template.resolve()
        elif not raw_template.is_absolute() and (_REPO_ROOT / raw_template).is_file():
            chat_template = (_REPO_ROOT / raw_template).resolve()
        else:
            chat_template = raw_template.resolve()
        if not args.dry_run:
            try:
                preflight_sandbox()
            except IsolationUnavailable as exc:
                unavailable_payload = {
                    "status": "unavailable",
                    "reason": str(exc),
                    "model": args.model,
                    "benchmark": args.benchmark,
                }
                output_json.parent.mkdir(parents=True, exist_ok=True)
                output_json.write_text(json.dumps(unavailable_payload, indent=2) + "\n", encoding="utf-8")
                sys.stdout.write(json.dumps(unavailable_payload, indent=2) + "\n")
                return 2

        raw_base_url = (args.base_url or os.environ.get("VLLM_SERVER_URL", "")).strip()
        if raw_base_url:
            trimmed = raw_base_url.rstrip("/")
            base_url = trimmed if trimmed.endswith("/v1") else f"{trimmed}/v1"
            serve_cmd = None
        else:
            revision = (args.revision or os.environ.get("PIGUARD_REVISION", "")).strip()
            base_url = f"http://127.0.0.1:{args.port}/v1"
            serve_cmd = build_vllm_serve_command(
                args.model,
                args.port,
                chat_template,
                require_plugins=not args.dry_run,
                revision=revision,
            )

        eval_cmd = build_eval_standalone_command(
            dataset_path=dataset_path,
            base_url=base_url,
            model=args.model,
            seeds=seeds,
            concurrency=args.concurrency,
            temperature=args.temperature,
            output_json=output_json,
            traj_jsonl=traj_jsonl,
        )

        if args.dry_run:
            payload: dict[str, Any] = {
                "dataset": str(dataset_path),
                "generator_seed": GENERATOR_SEEDS[args.benchmark] if args.generator_seed is None else args.generator_seed,
                "revision": (args.revision or os.environ.get("PIGUARD_REVISION", "")).strip() or None,
                "isolation_mode": args.isolation_mode or None,
                "decoding_seeds": seeds,
                "output_json": str(output_json),
                "serve_cmd": serve_cmd,
                "eval_cmd": eval_cmd,
            }
            sys.stdout.write(json.dumps(payload, indent=2) + "\n")
            return 0

        proc: subprocess.Popen[bytes] | None = None
        log_fh: Any = None
        try:
            if serve_cmd is not None:
                log_path = out_dir / f"vllm_{args.benchmark}.log"
                log_fh = log_path.open("wb")
                env = dict(os.environ)
                proc = subprocess.Popen(serve_cmd, cwd=str(out_dir), env=env, stdout=log_fh, stderr=subprocess.STDOUT)
                _wait_for_health(args.port, proc, log_path)

            res = subprocess.run(eval_cmd, check=False)
            if res.returncode != 0:
                return int(res.returncode)
            report = json.loads(output_json.read_text(encoding="utf-8"))
            sys.stdout.write(json.dumps(report.get("aggregate", report), indent=2) + "\n")
            return 0
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if log_fh is not None:
                log_fh.close()
    finally:
        if had_isolation and prev_isolation is not None:
            os.environ["PIGUARD_ISOLATION_MODE"] = prev_isolation
        else:
            os.environ.pop("PIGUARD_ISOLATION_MODE", None)


if __name__ == "__main__":
    raise SystemExit(main())
