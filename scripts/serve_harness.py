"""Serve the robot harness or smoke-test an episode."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import signal
import sys
from uuid import uuid4

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ruff: noqa: E402 -- direct script invocation needs the repository root on sys.path
from scripts.experiment_paths import experiment_dir
from src.agent.client import (
    CodexClient, model_backend, validate_codex_stream_idle_timeout, validate_depth, validate_include_camera_pose,
    validate_reasoning_effort, validate_views,
)
from src.agent.claude import ClaudeClient
from src.agent.embodiment import BENCHMARKS, DEFAULT_VIEWS, camera_names, prompt_path
from src.agent.gemini import GeminiClient
from src.agent.qwen import QwenClient
from src.agent.executor import (
    ACTION_FORMATS, DEFAULT_ACTION_CHUNK_SIZE, DEFAULT_EEF_DESTINATION_ROTATION_SPEED,
    DEFAULT_EEF_DESTINATION_TRANSLATION_SPEED, positive_float, positive_int, validate_action_format,
)
from src.agent.kinematics import droid_forward_kinematics
from src.agent.prompts import NOTE_FILES, validate_disable_ik, validate_include_eef_frame, validate_note_file
from src.agent.sam3 import SAM3Config, SAM3Service
from src.agent.vla import FLUX_IMAGE_HW, VLA_POLICIES, VLAConfig, VLAService
from src.agent.vlm import LOCAL_MODELS, VLMConfig, VLMService
from src.evaluation.robolab_bench.harness_policy import HarnessPolicy
from src.evaluation.robolab_bench.websocket_server import WebsocketPolicyServer


def smoke_request(*, benchmark="robolab", views: str = DEFAULT_VIEWS, depth: bool = False, include_camera_pose: bool = False,
                  enable_vla: bool = False, enable_sam3: bool = False,
                  vla_as_reference: bool = False, action_format: str = "eef_absolute", vla_policy: str = "pi") -> dict:
    """Synthetic observations for wiring validation, never benchmark scoring."""
    validate_action_format(action_format)
    hold = "joint positions" if action_format.startswith("joint_") else "EEF position and orientation"
    flux = enable_vla and vla_policy == "flux-action"
    hw = FLUX_IMAGE_HW if flux else (64, 96)
    request = {
        "type": "infer",
        "episode_id": f"smoke-{uuid4().hex}",
        "env_id": 0,
        "decision_step": 0,
        "control_step": 0,
        "max_steps": 8,
        "control_dt": 1 / 15,
        "instruction": (
            "This is a functional robot smoke test with synthetic camera images, not a benchmark scene. "
            f"Hold the current measured {hold} and keep the gripper open."
        ),
        "observation": {
            "position": np.array([0.4, 0.0, 0.4]),
            "quaternion": np.array([1.0, 0.0, 0.0, 0.0]),
            "joint_positions": np.zeros(7),
            "gripper": 0.0,
            "exterior_image": np.full((*hw, 3), [80, 100, 120], dtype=np.uint8),
            "exterior_right_image": np.full((*hw, 3), [100, 120, 80], dtype=np.uint8),
            "wrist_image": np.full((*hw, 3), [120, 100, 80], dtype=np.uint8),
        },
    }
    if benchmark == "robodojo":
        obs = request["observation"]
        arm = {key: obs.pop(key) for key in ("position", "quaternion", "gripper")}
        obs.pop("joint_positions")
        for side in ("left", "right"):
            obs[side] = dict(arm, joint_positions=np.zeros(6))
        for new, old in zip(camera_names(benchmark, "dual"), camera_names("robolab", "triple")):
            obs[new] = obs.pop(old)
    if include_camera_pose:
        for name in camera_names(benchmark, views):
            request["observation"][name.removesuffix("_image") + "_pose"] = np.array([0.4, 0, 0.6, 0, 1, 0, 0])
    if depth:
        for name in camera_names(benchmark, "triple" if flux else views):
            height, width = request["observation"][name].shape[:2]
            ramp = np.linspace(0, 2.5, width, dtype=np.float32)
            request["observation"][name.removesuffix("_image") + "_depth"] = np.tile(ramp, (height, 1))
    if enable_sam3:
        request["instruction"] += (
            " During execution, after observe(), call sam3(prompt='block', view='exterior_image') once. "
            "An empty segmentation result is valid for this synthetic image.")
    if enable_sam3 and benchmark == "robodojo":
        request["instruction"] = request["instruction"].replace("exterior_image", "head_image")
    if enable_vla:
        if vla_as_reference:
            request["instruction"] += (
                " After observe(), call vla(instruction='hold position') for a reference action, "
                "then refine its action parameters to hold the measured state with the gripper open "
                "and execute it using refine_act, which shortens to the remaining frames.")
        else:
            request["instruction"] += (
                " After observe(), call vla(steps=4, instruction='hold position'), "
                "then use act to hold the measured state for the remaining frames.")
    if enable_vla and not flux:
        request["observation"]["vla_images"] = {
            name: np.full((224, 224, 3), color, dtype=np.uint8)
            for name, color in (("exterior_image", [80, 100, 120]), ("wrist_image", [120, 100, 80]))
        }
    return request


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, default=None)
    parser.add_argument("--config", type=Path, default=ROOT / "config/harness/robolab.yaml")
    parser.add_argument("--log-dir", "--log_dir", type=Path,
                        help="Override YAML log_dir. Defaults to a new main experiment, or a test experiment "
                             "for --smoke-test. Relative paths use the repository root.")
    parser.add_argument("--model", help="Model name (pear and fastrua use native tools, qwen* Qwen Code, gemini-* Antigravity, claude-* Claude Code, otherwise Codex)")
    parser.add_argument("--shared-vlm", action="store_true", help=argparse.SUPPRESS)  # Batch launcher owns the service.
    parser.add_argument("--reasoning-effort", type=validate_reasoning_effort,
                        help="Reasoning effort (e.g. xhigh or max); overrides config")
    parser.add_argument("--codex-max-retries", type=int,
                        help="Model CLI HTTP/stream retry budget; overrides config (0 disables retries; CLI limits apply)")
    parser.add_argument("--codex-stream-idle-timeout", type=int, metavar="SECONDS",
                        help="Positive integer seconds without model stream events before timeout; "
                             "overrides config (default: 300 when absent from config)")
    parser.add_argument("--codex-source", choices=("system", "local"),
                        help="Use Codex from PATH or a local compiled binary; overrides config (default: system Codex from PATH)")
    parser.add_argument("--codex-local-path",
                        help="Compiled Codex binary; overrides config codex_local_path. Relative paths use the repository root; only used with source local.")
    parser.add_argument("--timeout", type=float,
                        help="Frontier-model action timeout in seconds, including retries; overrides config")
    parser.add_argument("--include-eef-frame", action=argparse.BooleanOptionalAction, default=None,
                        help="Describe RoboLab robot-root and gripper axes in the system prompt (default: off)")
    parser.add_argument("--include-note", action=argparse.BooleanOptionalAction, default=None,
                        help="Append notice reminders distilled from failure cases (default: config, otherwise off)")
    parser.add_argument("--note-file", choices=NOTE_FILES,
                        help="Bundled notice-reminder file; overrides config note_file (default: note.md). Does not enable reminders.")
    parser.add_argument("--plan", action=argparse.BooleanOptionalAction, default=None,
                        help="Explicit subgoal planning; otherwise use implicit planning (default: config, otherwise off)")
    parser.add_argument("--multiact", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable short multi-action sequences in one tool call (default: config, otherwise off)")
    parser.add_argument("--action-format", choices=(*ACTION_FORMATS, "pear_delta", "fastrua_native"),
                        help="Frontier-model action representation; overrides YAML action_format (default: eef_absolute)")
    parser.add_argument("--adaptive-action-chunk", action=argparse.BooleanOptionalAction, default=None,
                        help="Adaptive chunking: model-selected act/multiact duration; otherwise use YAML action_chunk_size "
                             "(default: 15 frames). Adaptive mode defaults to config, otherwise off.")
    parser.add_argument("--direct-action-chunk", action=argparse.BooleanOptionalAction, default=None,
                        help="Frame-wise action generation (trajectory-level bias): act returns action_chunk_size frames")
    parser.add_argument("--async-inference", action=argparse.BooleanOptionalAction, default=None,
                        help="Asynchronous execution: overlap next-action inference with motion (default: off)")
    parser.add_argument("--async-tail-steps", type=int,
                        help="Control steps reserved for overlapping inference (default: 5)")
    parser.add_argument("--include-async-prompt", action=argparse.BooleanOptionalAction, default=None,
                        help="Append async_inference.md when async inference is enabled (default: config, otherwise on)")
    parser.add_argument("--enable-sam3", action="store_true", default=None, help="Enable SAM3 image segmentation")
    parser.add_argument("--sam3-port", type=int, help="Local SAM3 service port; overrides config")
    parser.add_argument("--sam3-checkpoint", help="Local SAM3 checkpoint file; overrides config")
    parser.add_argument("--enable-vla", action="store_true", default=None,
                        help="Enable the configured policy for VLA selection or refinement (default: config, otherwise off)")
    parser.add_argument("--vla-as-reference", action=argparse.BooleanOptionalAction, default=None,
                        help="VLA refinement via refine_act using the policy horizon; otherwise VLA selection. Requires VLA enabled (default: off)")
    parser.add_argument("--vla-policy", choices=tuple(VLA_POLICIES), help="VLA policy; overrides YAML (default: pi)")
    parser.add_argument("--vla-checkpoint", help="Checkpoint directory or Flux-Action Hugging Face model ID; overrides config")
    parser.add_argument("--vla-port", type=int, help="Local VLA port; overrides config (default: 9000)")
    parser.add_argument("--vla-startup-timeout", type=float, help="VLA loading and warmup timeout; overrides config")
    parser.add_argument("--vla-timeout", type=float, help="VLA inference timeout; overrides config")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--smoke-test", action="store_true", help="Run a synthetic episode, then exit; no benchmark scoring.")
    return parser


def start_vlm(resources, model, config, log_path, shared):
    if config and not shared:
        service = VLMService(model, config, log_path.with_suffix(".vlm.log"))
        resources.callback(service.close)
        service.start()


def serve_pear(config, args, vlm_config, log_path):
    from src.agent.pear import PearClient

    client = PearClient(
        benchmark=args.benchmark or config.get("benchmark", "robolab"),
        vlm_config=vlm_config, timeout=args.timeout if args.timeout is not None else config.get("timeout", 5400),
        idle_timeout=(args.codex_stream_idle_timeout if args.codex_stream_idle_timeout is not None
                      else config.get("codex_stream_idle_timeout", 600)),
    )
    with ExitStack() as resources:
        start_vlm(resources, client.model, vlm_config, log_path, args.shared_vlm)
        policy = HarnessPolicy(client, log_path, image_size=640)
        resources.callback(policy.close)
        logging.info("Native PEAR at %s, decision log %s", vlm_config.base_url, log_path)
        if not args.smoke_test:
            WebsocketPolicyServer(policy, host=args.host, port=args.port).serve_forever()
            return
        state = {part: dict.fromkeys(fields, 0.0) for part, fields in client.schema.items()}
        request = smoke_request()
        request.update(max_steps=1, instruction="Hold the current pose and keep the gripper open.",
                       observation={"state": state, **{k: np.full(client.image_shape, 90, dtype=np.uint8)
                                                       for k in client.cameras}})
        action = policy.infer(request)["pear_action"]
        policy.infer({**request, "type": "end_episode", "reason": "time_limit", "decision_step": 1, "control_step": 1})
        print(json.dumps({"status": "ok", **policy.metadata, "pear_action": action, "benchmark_result": False,
                          "log_path": str(log_path), "episode_stats_path": str(policy.stats_path)}))


def serve_fastrua(args, options, log_path):
    from dataclasses import replace
    from src.agent.fastrua import FastRuaClient, smoke_test
    from src.agent.sam3 import FastRuaSAM3Service

    with ExitStack() as resources:
        start_vlm(resources, "fastrua", options.vlm, log_path, args.shared_vlm)
        sam = FastRuaSAM3Service(options.sam3, root=ROOT, log_path=log_path.with_suffix(".sam3.log"))
        resources.callback(sam.close)
        sam.start()
        if args.smoke_test:
            options = replace(options, max_turns=1)
        client = FastRuaClient(options, log_path, sam.url)
        resources.callback(client.close)
        logging.info("Fast-RUA at %s, SAM3 at %s, decision log %s", options.vlm.base_url, sam.url, log_path)
        if args.smoke_test:
            print(json.dumps(smoke_test(client)))
        else:
            WebsocketPolicyServer(client, host=args.host, port=args.port).serve_forever()


def resolve_prompt_settings(args, config):
    """Check the EEF frame against the selected template before starting any workers."""
    path = ROOT / config["codex_prompt"] if "codex_prompt" in config else None
    enabled = args.include_eef_frame if args.include_eef_frame is not None else config.get("include_eef_frame", False)
    benchmark = args.benchmark or config.get("benchmark", "robolab")
    if benchmark != "robolab":
        path = prompt_path(benchmark, path)
    return path, validate_include_eef_frame(enabled, path=path, benchmark=benchmark)


def run_log_path(args, config, model, timestamp):
    mode = "smoke" if args.smoke_test else "eval"
    log_dir = args.log_dir or config.get("log_dir")
    if not log_dir:
        name = args.config.stem
        if model and model != name:
            name = f"{name}_{model}"
        benchmark = args.benchmark or config.get("benchmark", "robolab")
        if benchmark != "robolab":
            name = f"{benchmark}_{name}"
        log_dir = experiment_dir("test" if args.smoke_test else "main", f"{name}_{mode}", timestamp)
    return ROOT / log_dir / f"{timestamp}_{mode}.jsonl"


def main(argv=None, *, check_only=False):
    parser = build_parser()
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    model = args.model or config.get("model")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    log_path = run_log_path(args, config, model, timestamp)
    if model == "fastrua":
        from src.agent.fastrua import validate_fastrua_config

        try:
            options = validate_fastrua_config(config, args)
        except (TypeError, ValueError, OSError) as error:
            parser.error(str(error))
        if check_only:
            return options.vlm, options.sam3
        serve_fastrua(args, options, log_path)
        return
    if model == "pear":
        from src.agent.pear import validate_pear_config

        try:
            vlm_config = validate_pear_config(config, args)
            if vlm_config.port == args.port:
                raise ValueError("VLM and harness must use different ports")
        except (TypeError, ValueError, OSError) as error:
            parser.error(str(error))
        if check_only:
            return vlm_config, None
        serve_pear(config, args, vlm_config, log_path)
        return
    try:
        action_format = validate_action_format(args.action_format if args.action_format is not None
                                               else config.get("action_format", "eef_absolute"))
        disable_ik = validate_disable_ik(config.get("disable_ik", False), action_format=action_format)
        benchmark = args.benchmark or config.get("benchmark", "robolab")
        system_prompt, include_eef_frame = resolve_prompt_settings(args, config)
        views = validate_views(config.get("views", DEFAULT_VIEWS))
        camera_names(benchmark, views)
        depth = validate_depth(config.get("depth", False))
        include_camera_pose = validate_include_camera_pose(config.get("include_camera_pose", False))
    except ValueError as error:
        parser.error(str(error))
    plan = args.plan if args.plan is not None else config.get("plan", False)
    if not isinstance(plan, bool):
        parser.error("plan must be a boolean")
    multiact = args.multiact if args.multiact is not None else config.get("multiact", False)
    if not isinstance(multiact, bool):
        parser.error("multiact must be a boolean")
    async_inference = args.async_inference if args.async_inference is not None else config.get("async_inference", False)
    async_tail_steps = args.async_tail_steps if args.async_tail_steps is not None else config.get("async_tail_steps", 5)
    include_async_prompt = (args.include_async_prompt if args.include_async_prompt is not None
                            else config.get("include_async_prompt", True))
    if type(async_inference) is not bool:
        parser.error("async_inference must be a boolean")
    if type(include_async_prompt) is not bool:
        parser.error("include_async_prompt must be a boolean")
    try:
        positive_int(async_tail_steps, "async_tail_steps")
        action_chunk_size = positive_int(config.get("action_chunk_size", DEFAULT_ACTION_CHUNK_SIZE), "action_chunk_size")
        eef_destination_translation_speed = positive_float(
            config.get("eef_destination_translation_speed", DEFAULT_EEF_DESTINATION_TRANSLATION_SPEED),
            "eef_destination_translation_speed")
        eef_destination_rotation_speed = positive_float(
            config.get("eef_destination_rotation_speed", DEFAULT_EEF_DESTINATION_ROTATION_SPEED),
            "eef_destination_rotation_speed")
    except ValueError as error:
        parser.error(str(error))
    if "action_horizon" in config:
        parser.error("Remove action_horizon from config; use action_chunk_size for fixed frames "
                     "or adaptive_action_chunk for model-selected steps")
    if not model:
        parser.error("A model must be set in the config or with --model")
    vlm_options = config.get("vlm", {})
    if not isinstance(vlm_options, dict):
        parser.error("vlm must be a mapping")
    record_reasoning = vlm_options.get("record_reasoning", False)
    if type(record_reasoning) is not bool:
        parser.error("vlm.record_reasoning must be a boolean")
    if record_reasoning and model not in LOCAL_MODELS:
        parser.error("vlm.record_reasoning is supported only for local Qwen models and PEAR")
    default_effort = "high" if model_backend(model) == "qwen" else "xhigh"
    if model in LOCAL_MODELS:
        default_effort = LOCAL_MODELS[model].default_effort
    options = dict(timeout=args.timeout if args.timeout is not None else config["timeout"], image_size=config["image_size"],
                   views=views, depth=depth, include_camera_pose=include_camera_pose,
                   reasoning_effort=args.reasoning_effort if args.reasoning_effort is not None else config.get("reasoning_effort", default_effort))
    retries = args.codex_max_retries if args.codex_max_retries is not None else config.get("codex_max_retries", 5)
    try:
        codex_stream_idle_timeout = validate_codex_stream_idle_timeout(
            args.codex_stream_idle_timeout if args.codex_stream_idle_timeout is not None
            else config.get("codex_stream_idle_timeout", 300))
    except ValueError as error:
        parser.error(str(error))
    codex_source = args.codex_source if args.codex_source is not None else config.get("codex_source", "system")
    codex_local_path = (args.codex_local_path if args.codex_local_path is not None
                        else config.get("codex_local_path"))
    include_note = args.include_note if args.include_note is not None else config.get("include_note", False)
    try:
        note_file = validate_note_file(args.note_file if args.note_file is not None
                                      else config.get("note_file", "note.md"))
    except ValueError as error:
        parser.error(str(error))
    adaptive_action_chunk = (args.adaptive_action_chunk if args.adaptive_action_chunk is not None
                             else config.get("adaptive_action_chunk", False))
    if not isinstance(adaptive_action_chunk, bool):
        parser.error("adaptive_action_chunk must be a boolean")
    direct_action_chunk = (args.direct_action_chunk if args.direct_action_chunk is not None
                           else config.get("direct_action_chunk", False))
    if not isinstance(direct_action_chunk, bool):
        parser.error("direct_action_chunk must be a boolean")
    if direct_action_chunk and adaptive_action_chunk:
        parser.error("direct_action_chunk cannot be combined with adaptive_action_chunk")
    if action_format == "eef_destination":
        if adaptive_action_chunk or direct_action_chunk:
            parser.error("eef_destination supports only fixed single-target act")
        multiact = False
    vla_as_reference = (args.vla_as_reference if args.vla_as_reference is not None
                        else config.get("vla_as_reference", False))
    if type(vla_as_reference) is not bool:
        parser.error("vla_as_reference must be a boolean")
    try:
        vla_options = config.get("vla", {})
        if not isinstance(vla_options, dict):
            raise ValueError("vla must be a mapping")
        vla_options = dict(vla_options)
        for key, value in (("enabled", args.enable_vla), ("policy", args.vla_policy), ("checkpoint", args.vla_checkpoint),
                           ("port", args.vla_port), ("startup_timeout", args.vla_startup_timeout),
                           ("timeout", args.vla_timeout)):
            if value is not None:
                vla_options[key] = value
        sam3_config = SAM3Config.from_mapping(config.get("sam3", {}), enabled=args.enable_sam3,
                                              port=args.sam3_port, checkpoint=args.sam3_checkpoint)
        vla_config = VLAConfig(**vla_options)
        if benchmark != "robolab" and (vla_config.enabled or vla_as_reference):
            raise ValueError("DROID VLA policies require RoboLab or the real robot")
        if vla_config.enabled and vla_config.port == args.port:
            raise ValueError("VLA and harness must use different ports")
        vlm_config = VLMConfig(**vlm_options) if model in LOCAL_MODELS else None
        if vlm_config and (vlm_config.port == args.port or (vla_config.enabled and vlm_config.port == vla_config.port)):
            raise ValueError("VLM, VLA and harness must use different ports")
        if sam3_config.enabled and sam3_config.port in (args.port, vla_config.port if vla_config.enabled else None,
                                                        vlm_config.port if vlm_config else None):
            raise ValueError("SAM3 must use a different port from the harness, VLA and VLM")
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    if check_only:
        return vlm_config, sam3_config if sam3_config.enabled else None
    vla = (VLAService(vla_config, root=ROOT, log_path=log_path.with_suffix(".vla.log"))
           if vla_config.enabled else None)
    sam3 = SAM3Service(sam3_config, root=ROOT, log_path=log_path.with_suffix(".sam3.log")) if sam3_config.enabled else None
    client_type = {"claude": ClaudeClient, "gemini": GeminiClient, "qwen": QwenClient, "codex": CodexClient}[model_backend(model)]
    if vlm_config:
        options["vlm_config"] = vlm_config
    llm = client_type(model, benchmark=benchmark, codex_max_retries=retries,
                      codex_stream_idle_timeout=codex_stream_idle_timeout,
                      codex_source=codex_source, codex_local_path=codex_local_path,
                      system_prompt=system_prompt, include_eef_frame=include_eef_frame,
                      include_note=include_note, note_file=note_file, plan=plan,
                      action_format=action_format, disable_ik=disable_ik,
                      adaptive_action_chunk=adaptive_action_chunk, multiact=multiact,
                      action_chunk_size=action_chunk_size,
                      direct_action_chunk=direct_action_chunk,
                      eef_destination_translation_speed=eef_destination_translation_speed,
                      eef_destination_rotation_speed=eef_destination_rotation_speed,
                      async_inference=async_inference, include_async_prompt=include_async_prompt,
                      sam3=sam3, vla=vla, enable_vla=vla_config.enabled, vla_as_reference=vla_as_reference, **options)
    with ExitStack() as resources:
        start_vlm(resources, model, vlm_config, log_path, args.shared_vlm)
        if vla is not None:
            resources.callback(vla.close)
        if sam3 is not None:
            resources.callback(sam3.close)
        resources.callback(llm.close)
        logging.info("%s source: %s; executable: %s", llm.backend.capitalize(), llm.codex_source, llm.executable)
        logging.info("Harness action timeout: %g seconds; %s stream idle timeout: %d seconds",
                     llm.timeout, llm.backend.capitalize(), llm.codex_stream_idle_timeout)
        if vla is not None:
            vla.start()
        if sam3 is not None:
            sam3.start()
        policy = HarnessPolicy(llm, log_path, image_size=config["image_size"],
                             async_inference=async_inference, async_tail_steps=async_tail_steps)
        resources.callback(policy.close)
        logging.info("Backend: %s; model: %s; effort: %s; decision log: %s",
                     llm.backend, llm.model, llm.reasoning_effort, log_path)
        logging.info("Record local Qwen reasoning: %s", record_reasoning)
        logging.info("Episode statistics: %s", policy.stats_path)
        logging.info("Plan before execution: %s", plan)
        logging.info("Multi-action execution: %s", multiact)
        logging.info("Frontier-model action format: %s", action_format)
        logging.info("Camera views sent to model: %s (depth=%s, include_camera_pose=%s)",
                     views, depth, include_camera_pose)
        if disable_ik:
            logging.info("Model IK/FK prohibited by prompt; joint control required (disable_ik=true)")
        logging.info("EEF frame description included: %s", include_eef_frame)
        logging.info("Manipulation notes included: %s; selected file: %s", include_note, note_file)
        logging.info("Adaptive action chunk: %s", adaptive_action_chunk)
        logging.info("Frame-wise action generation: %s", direct_action_chunk)
        logging.info("Configured fixed action chunk size: %d frames", action_chunk_size)
        logging.info("Async inference: %s; reserved tail steps: %d", async_inference, async_tail_steps)
        logging.info("Async prompt included: %s", async_inference and include_async_prompt)
        logging.info("VLA enabled: %s; policy: %s; reference mode: %s",
                     vla_config.enabled, vla_config.policy, llm.vla_as_reference)
        if args.smoke_test:
            request = smoke_request(benchmark=benchmark, views=views, depth=depth, include_camera_pose=include_camera_pose,
                                    enable_vla=vla_config.enabled, enable_sam3=sam3_config.enabled,
                                    vla_policy=vla_config.policy, vla_as_reference=llm.vla_as_reference,
                                    action_format=action_format)
            while request["control_step"] < request["max_steps"]:
                actions = policy.infer(request)["actions"]
                if actions.ndim != 2 or actions.shape[1] != policy.metadata["action_dim"] or not np.isfinite(actions).all():
                    raise RuntimeError("Smoke test returned invalid actions")
                # Synthetic state transition, not a simulator or benchmark result.
                final = actions[-1]
                joint_mode = policy.hybrid and final[0] == 1
                if policy.hybrid:
                    final = final[1:]
                if benchmark != "robolab":
                    obs = request["observation"]
                    states = [obs[k] for k in ("left", "right")] if benchmark == "robodojo" else [obs]
                    for state, row in zip(states, np.split(final, len(states))):
                        state["gripper"] = float(row[-1])
                        if action_format.startswith("joint_"):
                            state["joint_positions"] = row[:-1]
                        else:
                            state.update(position=row[:3], quaternion=row[3:7])
                elif joint_mode:
                    request["observation"].update(joint_positions=final[:7], gripper=float(final[7]))
                    position, quaternion = droid_forward_kinematics(final[:7])
                    request["observation"].update(position=np.asarray(position), quaternion=np.asarray(quaternion))
                else:
                    request["observation"].update(position=final[:3], quaternion=final[3:7], gripper=float(final[7]))
                request["control_step"] += len(actions)
                request["decision_step"] += 1
            finished = policy.infer({**request, "type": "end_episode", "reason": "time_limit"})
            if finished["codex_finish"] not in ("completed", "cancelled"):
                raise RuntimeError(f"Harness smoke episode did not finish cleanly: {finished}")
            print(json.dumps({
                "status": "ok", "backend": llm.backend, "model": llm.model,
                "codex_source": llm.codex_source, "codex_executable": llm.executable,
                "reasoning_effort": llm.reasoning_effort, "auth": llm.auth,
                "record_reasoning": record_reasoning,
                "include_eef_frame": include_eef_frame,
                "include_note": include_note, "note_file": note_file, "plan": plan,
                "multiact": multiact,
                "action_format": action_format,
                "views": views, "depth": depth, "include_camera_pose": include_camera_pose,
                "sam3_enabled": sam3_config.enabled,
                "vla_enabled": vla_config.enabled, "vla_policy": vla_config.policy, "vla_as_reference": llm.vla_as_reference,
                "adaptive_action_chunk": adaptive_action_chunk,
                "action_chunk_size": action_chunk_size,
                "direct_action_chunk": direct_action_chunk,
                "async_inference": async_inference, "async_tail_steps": async_tail_steps,
                "include_async_prompt": include_async_prompt,
                "decision_calls": request["decision_step"], "control_steps": request["control_step"],
                "actions_shape": list(actions.shape), "final_action": actions[-1].tolist(),
                "log_path": str(log_path), "benchmark_result": False,
                "episode_stats_path": str(policy.stats_path),
            }))
        else:
            logging.info("Serving harness on ws://%s:%d", args.host, args.port)
            WebsocketPolicyServer(policy, host=args.host, port=args.port).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except KeyboardInterrupt:
        logging.info("Harness server stopped")
