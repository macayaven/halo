"""Opt-in live check for Studio's two trained checkpoints and motion-alert handoff."""

import argparse
import json
import os
import re
import sys
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, ProxyHandler, Request, build_opener

from deploy.baseten.render_config import CHECKPOINTS
from piguard.bench.runner import evaluate_controller
from piguard.bench.scenario import (
    BoardSpec,
    Expectation,
    ProfilePoint,
    Scenario,
    TimelineProfile,
)
from project_behavior import PIR_FIXTURE, STUDIO_BEHAVIOR_GRADER_VERSION
from verifier_engine import validate_studio_pinout

ARCHITECT_ID = CHECKPOINTS["architect"][0]
CONTROLLER_ID = CHECKPOINTS["controller"][0]
PARTS = ("pir", "led", "buzzer")
PROMPT = (
    "Build a minimal motion alert using only a PIR motion sensor, an LED and a buzzer. "
    "Turn the LED and buzzer on when motion is detected and off when the room is quiet. "
    "Call the hardware verifier tool to check the wiring before returning a proposal."
)
MAX_RESPONSE_BYTES = 2_000_000
INFERENCE_TIMEOUT_S = 1_020
_HUB_ORIGIN = "https://huggingface.co"
_SPACE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}")
_SPACE_ORIGIN = re.compile(r"https://[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.hf\.space/?")
_JWT = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


class VerificationError(Exception):
    """An expected failure whose message contains no response body or generated code."""


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def studio_url(value):
    try:
        parsed = urlsplit(value)
        _ = parsed.port
    except ValueError:
        raise argparse.ArgumentTypeError("Provide a valid Studio HTTP(S) URL.") from None
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or any(char.isspace() for char in value)
    ):
        raise argparse.ArgumentTypeError("Provide a Studio HTTP(S) URL without credentials, query, or fragment.")
    return value.rstrip("/")


def space_id(value):
    if not _SPACE_ID.fullmatch(value):
        raise argparse.ArgumentTypeError("Provide a Hugging Face Space ID in owner/name form.")
    return value


def private_space_access(opener, repo):
    """Exchange existing Hub access for a short-lived credential for one private Space."""
    if not _SPACE_ID.fullmatch(repo):
        raise VerificationError("Provide a Hugging Face Space ID in owner/name form.")
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            # A caller that sets HF_TOKEN can run without the Hub client.
            from huggingface_hub import get_token  # noqa: PLC0415
        except ImportError:
            raise VerificationError("Set HF_TOKEN or install huggingface_hub to use a saved login.") from None
        try:
            token = get_token()
        except (OSError, ValueError):
            raise VerificationError("Unable to read the saved Hugging Face login.") from None
    if not token:
        raise VerificationError("Set HF_TOKEN or sign in locally with Hugging Face before qualifying a private Space.")
    # The Hub also issues OAuth bearers. Validate header syntax and let the Hub validate the credential.
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9._~+/-]{1,8192}={0,2}", token):
        raise VerificationError("The Hugging Face access token has an invalid format.")

    path = f"/api/spaces/{repo}"
    hub_auth = ("Authorization", f"Bearer {token}")
    metadata = request_json(opener, _HUB_ORIGIN, path, stage="Space metadata", auth=hub_auth)
    origin = metadata.get("host")
    if (
        metadata.get("id") != repo
        or metadata.get("private") is not True
        or not isinstance(origin, str)
        or not _SPACE_ORIGIN.fullmatch(origin)
    ):
        raise VerificationError(
            "Hugging Face metadata did not identify a trusted runtime for the requested private Space."
        )
    ticket = request_json(
        opener,
        _HUB_ORIGIN,
        f"{path}/jwt?expires_in=3600",
        stage="Space authentication",
        auth=hub_auth,
    ).get("token")
    if not isinstance(ticket, str) or len(ticket) > 8192 or not _JWT.fullmatch(ticket):
        raise VerificationError("Hugging Face returned an invalid Space credential.")
    return origin.rstrip("/"), ("X-HF-Authorization", f"Bearer {ticket}")


def request_json(opener, base_url, path, *, stage, payload=None, auth=None):
    headers = {"Accept": "application/json"}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = Request(f"{base_url}{path}", headers=headers, data=body)
    if auth is not None:
        request.add_unredirected_header(*auth)
    try:
        with opener.open(request, timeout=INFERENCE_TIMEOUT_S if body is not None else 15) as response:
            data = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        error.close()
        raise VerificationError(f"{stage} returned HTTP {error.code}.") from None
    except OSError:
        raise VerificationError(f"{stage} did not receive a response from Studio.") from None
    if len(data) > MAX_RESPONSE_BYTES:
        raise VerificationError(f"{stage} returned an oversized response.")
    try:
        result = json.loads(data)
    except (ValueError, RecursionError):
        raise VerificationError(f"{stage} returned invalid JSON.") from None
    if not isinstance(result, dict):
        raise VerificationError(f"{stage} returned an invalid response object.")
    return result


def require_configuration(health):
    if health.get("status") != "ok" or health.get("simulator") is not True:
        raise VerificationError("Configuration preflight did not find an active Studio simulator.")
    architect_backend = health.get("planner_backend")
    controller_backend = health.get("controller_backend")
    if (
        health.get("architect_live") is not True
        or health.get("planner_llm_live") is not True
        or architect_backend not in ("architect_openai", "architect_vllm", "architect_zerogpu", "architect_llamacpp")
        or health.get("planner_model") != ARCHITECT_ID
    ):
        raise VerificationError(f"Configuration preflight requires the dedicated Architect route for {ARCHITECT_ID}.")
    if (
        health.get("controller_live") is not True
        or controller_backend
        not in ("controller_openai", "controller_vllm", "controller_zerogpu", "controller_llamacpp")
        or health.get("controller_active_model") != CONTROLLER_ID
    ):
        raise VerificationError(
            f"Configuration preflight requires the dedicated Controller route for {CONTROLLER_ID}."
        )
    for role, backend in (("planner", architect_backend), ("controller", controller_backend)):
        if backend.endswith("_llamacpp") and health.get(f"{role}_weight_format") != "quantized":
            raise VerificationError("Configuration preflight did not identify the local llama.cpp route as quantized.")
    sys.stdout.write("PASS Configuration preflight found both expected specialist routes.\n")
    sys.stdout.flush()
    return architect_backend, controller_backend


def select_proposal(proposal, backend):
    if proposal.get("planner_fallback_used"):
        raise VerificationError("Architect qualification requires an answer from the configured primary endpoint.")
    if proposal.get("planner_model") != ARCHITECT_ID or proposal.get("planner_backend") != f"{backend}+verifier_tool":
        raise VerificationError(f"Architect response did not identify {ARCHITECT_ID} on its dedicated route.")
    if backend == "architect_llamacpp" and proposal.get("planner_weight_format") != "quantized":
        raise VerificationError("Architect response did not identify its local weights as quantized.")
    native_calls = proposal.get("native_verifier_calls")
    all_calls = proposal.get("verifier_calls")
    if type(native_calls) is not int or type(all_calls) is not int or not 1 <= native_calls <= all_calls:
        raise VerificationError("Architect response did not report a parsed native verifier tool call.")
    final_checks = proposal.get("server_verifier_calls")
    if type(final_checks) is not int or final_checks < 1 or native_calls + final_checks > all_calls:
        raise VerificationError("Architect response did not report a separate final server recheck.")
    weight_note = " (local quantized weights)" if backend == "architect_llamacpp" else ""
    sys.stdout.write(
        f"PASS Architect reported {ARCHITECT_ID}{weight_note} and {native_calls} native verifier call(s).\n"
    )
    sys.stdout.flush()

    candidates = proposal.get("feasible")
    if proposal.get("feasibility") != "feasible" or not isinstance(candidates, list) or not candidates:
        raise VerificationError("Architect did not return a feasible proposal for the selected kit.")
    # Use the first ranked proposal, as in the Studio verification workflow.
    selected = candidates[0]
    if not isinstance(selected, dict) or selected.get("verifier_checked") is not True:
        raise VerificationError("Architect did not return a verifier-checked first proposal.")
    task_id, revision = selected.get("task_id"), selected.get("pinout_revision")
    if not isinstance(task_id, str) or not 1 <= len(task_id) <= 128:
        raise VerificationError("Architect returned an invalid proposal task ID.")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise VerificationError("Architect returned an invalid pinout revision.")
    receipt = selected.get("verifier_receipt")
    if (
        not isinstance(receipt, dict)
        or receipt.get("valid") is not True
        or receipt.get("pinout_revision") != revision
        or receipt.get("native_model_check_matches") is not True
    ):
        raise VerificationError(
            "The native verifier and final server recheck did not cover the same selected pinout revision."
        )
    spec = selected.get("pinout_spec")
    devices = spec.get("devices") if isinstance(spec, dict) else None
    if not isinstance(devices, list) or len(devices) != len(PARTS) or not all(isinstance(d, dict) for d in devices):
        raise VerificationError("Architect pinout must contain exactly a PIR, LED, and buzzer.")
    kinds = [device.get("device_type") for device in devices]
    if not all(kind in kinds for kind in PARTS):
        raise VerificationError("Architect pinout must contain exactly a PIR, LED, and buzzer.")
    if not all(isinstance(d.get("name"), str) and d["name"].strip() for d in devices):
        raise VerificationError("Architect pinout is missing a device name.")
    if not validate_studio_pinout(spec)["valid"]:
        raise VerificationError("Architect pinout failed the Pi 4B feedback console profile checks.")
    return task_id, revision, spec


def require_controller(generated, task_id, revision, backend):
    if generated.get("fallback_used"):
        raise VerificationError("Controller qualification requires an answer from the configured primary endpoint.")
    if generated.get("model") != CONTROLLER_ID or generated.get("provider") != backend:
        raise VerificationError(f"Controller response did not identify {CONTROLLER_ID} on its dedicated route.")
    if backend == "controller_llamacpp" and generated.get("weight_format") != "quantized":
        raise VerificationError("Controller response did not identify its local weights as quantized.")
    simulated = generated.get("simulation")
    if (
        generated.get("pinout_revision") != revision
        or not isinstance(simulated, dict)
        or simulated.get("pinout_revision") != revision
        or simulated.get("task_id") != task_id
    ):
        raise VerificationError(
            "Controller generation and Studio simulation did not use the selected task and revision."
        )
    code = generated.get("code")
    if not isinstance(code, str) or not code.strip() or len(code) > 40_000:
        raise VerificationError("Controller did not return usable Python code.")
    proof = simulated.get("proof_id")
    safety = simulated.get("simulation_safety")
    behavior = simulated.get("requested_behavior")
    specification = behavior.get("specification") if isinstance(behavior, dict) else None
    if (
        not isinstance(proof, str)
        or not re.fullmatch(r"[0-9a-f]{64}", proof)
        or not isinstance(safety, dict)
        or safety.get("status") != "passed"
        or not isinstance(specification, dict)
        or behavior.get("status") != "passed"
        or simulated.get("grader_version") != STUDIO_BEHAVIOR_GRADER_VERSION
        or specification.get("version") != STUDIO_BEHAVIOR_GRADER_VERSION
        or specification.get("fixture") != PIR_FIXTURE
    ):
        raise VerificationError("Controller did not pass the versioned Studio motion behavior and safety checks.")
    result = simulated.get("result")
    scenarios = result.get("scenario_results") if isinstance(result, dict) else None
    if (
        simulated.get("solved") is not True
        or not scenarios
        or not isinstance(scenarios, list)
        or result.get("integrity_ok") is not True
        or result.get("crash_safe") is not True
        or not all(isinstance(item, dict) and item.get("passed") is True for item in scenarios)
    ):
        raise VerificationError("Controller did not pass Studio's VirtualPiBench simulation.")
    weight_note = " (local quantized weights)" if backend == "controller_llamacpp" else ""
    sys.stdout.write(
        f"PASS Controller reported {CONTROLLER_ID}{weight_note} and passed Studio's VirtualPiBench simulation.\n"
    )
    sys.stdout.flush()
    return code


def replay_motion(code, spec):
    devices = spec["devices"]
    by_type = {device["device_type"]: device["name"] for device in devices}
    windows = (
        ("initial_quiet", 0.08, 0.40, False),
        ("motion", 0.64, 1.31, True),
        ("quiet_again", 1.58, 2.10, False),
    )
    expectations = [Expectation("crash_safe", "outputs_off_at_shutdown", {})]
    for actuator in ("led", "buzzer"):
        for name, start, end, energized in windows:
            expectations.append(
                Expectation(
                    "actuator_window",
                    f"{actuator}_{name}",
                    {
                        "device": by_type[actuator],
                        "field": "energized",
                        "t_start": start,
                        "t_end": end,
                        "op": "eq",
                        "target": energized,
                        "min_fraction": 0.95,
                    },
                )
            )
    scenario = Scenario(
        scenario_id="specialist_pir_motion_handoff",
        description="Both outputs follow the PIR during quiet, motion and quiet, then shut down safely.",
        duration_s=2.2,
        board_spec=BoardSpec.from_dict({**spec, "max_sim_time_s": 3.0, "tick_step_s": 0.02}),
        sensor_profiles={
            by_type["pir"]: TimelineProfile(
                kind="step",
                default=False,
                points=[ProfilePoint(0.5, True), ProfilePoint(1.46, False)],
            )
        },
        expectations=expectations,
    )
    result = evaluate_controller(code, [scenario], wall_timeout_s=8.0)
    if not result.integrity_ok or result.execution_unavailable or result.error or not result.scenario_results:
        raise VerificationError("Independent motion replay could not run the generated controller safely.")
    run = result.scenario_results[0]
    checks = {item["name"]: item["passed"] for item in run.expectations}
    failed = [item.name for item in expectations if checks.get(item.name) is not True]
    if failed:
        raise VerificationError(f"Independent motion replay failed {', '.join(failed)}.")
    if not run.passed or run.violations:
        raise VerificationError("Independent motion replay reported a simulator safety failure.")
    sys.stdout.write("PASS Independent replay verified LED and buzzer through quiet, motion, quiet, and shutdown.\n")
    sys.stdout.flush()


def _public_serving_receipt(document, role, backend, expected_model):
    """Project only safe, documented receipt fields into qualification artifacts."""
    receipt = document.get("serving_receipt")
    if not isinstance(receipt, dict):
        return {"role": role, "receipt": "unavailable"}
    fingerprint = receipt.get("provider_reported_build")
    model = receipt.get("provider_reported_model")
    return {
        "role": role,
        "provider": backend if receipt.get("provider") == backend else None,
        "fallback_used": receipt.get("fallback_used") if type(receipt.get("fallback_used")) is bool else None,
        "configured_primary_model": expected_model
        if receipt.get("configured_primary_model") == expected_model
        else None,
        "configured_model": expected_model if receipt.get("configured_model") == expected_model else None,
        "provider_reported_model": expected_model if model == expected_model else None,
        "provider_reported_build": fingerprint
        if isinstance(fingerprint, str)
        and re.fullmatch(
            r"(?:fp_[0-9a-f]{6,32}|b[0-9]{3,8}-[0-9a-f]{7,16})",
            fingerprint,
        )
        else None,
        "weight_format": "quantized" if receipt.get("weight_format") == "quantized" else None,
        "configured_artifact_format": receipt.get("configured_artifact_format")
        if receipt.get("configured_artifact_format") in ("gguf", "safetensors")
        else None,
        "configured_quantization": receipt.get("configured_quantization")
        if receipt.get("configured_quantization") in ("mxfp4_experts_q8_dense", "bf16")
        else None,
        "worker_attestation": None,
    }


def verify_specialists(base_url=None, *, private_space=None, report=None):
    opener = build_opener(ProxyHandler({}), RejectRedirects(), HTTPCookieProcessor(CookieJar()))
    auth = None
    if private_space is not None:
        base_url, auth = private_space_access(opener, private_space)

    def studio_request(path, *, stage, payload=None):
        return request_json(opener, base_url, path, stage=stage, payload=payload, auth=auth)

    if report is None:
        report = {}
    report["stage"] = "preflight"
    health = studio_request("/api/health", stage="Configuration preflight")
    architect_backend, controller_backend = require_configuration(health)
    report["receipt_schema"] = (
        "studio-serving-1" if health.get("serving_receipt_version") == "studio-serving-1" else None
    )
    report["stage"] = "architect"
    proposal = studio_request(
        "/api/studio/propose",
        stage="Architect proposal",
        payload={
            "prompt": PROMPT,
            "available_parts": list(PARTS),
            "include_mcp": False,
        },
    )
    report["architect"] = _public_serving_receipt(proposal, "architect", architect_backend, ARCHITECT_ID)
    for key in ("native_verifier_calls", "server_verifier_calls", "verifier_calls"):
        report[f"architect_{key}"] = proposal.get(key) if type(proposal.get(key)) is int else None
    task_id, revision, spec = select_proposal(proposal, architect_backend)
    report["same_final_and_native_pinout"] = True
    report["stage"] = "project_handoff"
    project = studio_request(f"/api/studio/project/{quote(task_id, safe='')}", stage="Project handoff")
    if (
        project.get("task_id") != task_id
        or project.get("pinout_revision") != revision
        or project.get("pinout_spec") != spec
    ):
        raise VerificationError("Project handoff changed the selected task, pinout, or revision.")
    sys.stdout.write("PASS Verified PIR, LED, and buzzer pinout matches the project revision and console policy.\n")
    sys.stdout.flush()
    report["stage"] = "controller"
    generated = studio_request(
        "/api/generate",
        stage="Controller generation",
        payload={
            "task_id": task_id,
            "pinout_revision": revision,
        },
    )
    report["controller"] = _public_serving_receipt(generated, "controller", controller_backend, CONTROLLER_ID)
    code = require_controller(generated, task_id, revision, controller_backend)
    report["studio_proof"] = {
        "safety": "passed",
        "requested_behavior": "passed",
        "fixture": PIR_FIXTURE,
        "same_revision": True,
    }
    report["stage"] = "independent_replay"
    replay_motion(code, spec)
    report["independent_motion_replay"] = "passed"
    report["stage"] = "complete"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--studio-url", type=studio_url, help="Studio base URL for real hosted inference calls")
    target.add_argument(
        "--private-space",
        type=space_id,
        metavar="OWNER/NAME",
        help="Private Hugging Face Space using HF_TOKEN or an existing local login",
    )
    parser.add_argument(
        "--evidence-json", type=Path, help="Write structured qualification facts without model text or credentials"
    )
    args = parser.parse_args(argv)
    report = {"schema_version": 1, "status": "incomplete"}
    code = 0
    try:
        if args.private_space:
            verify_specialists(private_space=args.private_space, report=report)
        else:
            verify_specialists(args.studio_url, report=report)
    except VerificationError as error:
        sys.stderr.write(f"FAIL {error}\n")
        report.update(status="failed", issue=str(error))
        code = 1
    except KeyboardInterrupt:
        sys.stderr.write("Stopped the specialist verification.\n")
        report["status"] = "stopped"
        code = 130
    else:
        report["status"] = "passed"
    if args.evidence_json:
        args.evidence_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
