"""Run one benchmark or distribute task groups across local GPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from threading import Event
from urllib.request import build_opener, ProxyHandler

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ruff: noqa: E402
from scripts import serve_harness as server
from scripts.experiment_paths import experiment_dir
from src.agent.embodiment import SIM_BENCHMARKS
from src.evaluation.sim.episode import write_json
from src.evaluation.sim.plan import DOJO, LIBERO, PERTURBATIONS, check_assets, groups, jobs, report

DATA = Path(os.getenv("EMBO_BENCH_DATA", "/data/NTU_slab/draven/data")).resolve()
RUNTIME = ROOT / "outputs/else/embo-harness/bench_setup"
WORKER = ROOT / "src/evaluation/sim/worker.py"
NVIDIA_EGL = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                epilog="Additional policy options are forwarded to scripts/serve_harness.py.")
    p.add_argument("--benchmark", choices=SIM_BENCHMARKS, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "config/harness/robolab.yaml")
    p.add_argument("--set", choices=["full"])
    p.add_argument("--suite", help="LIBERO base suite, e.g. libero_spatial. Without --task, run the whole suite.")
    p.add_argument("--perturbation", choices=PERTURBATIONS, help="LIBERO-Pro variant (default lan).")
    p.add_argument("--task", help="LIBERO index or RoboDojo task name")
    p.add_argument("--seed", type=int, help="First LIBERO state index or RoboDojo layout set (default 0)")
    p.add_argument("--runs", type=int, help="Trials per task, default 1")
    p.add_argument("--official", action="store_true", help="Use all trial indices and layout sets")
    p.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES") or "0")
    p.add_argument("--run-dir", type=Path, default=os.getenv("RUN_DIR"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--sim-smoke", action="store_true", help="Test four closed-loop steps without loading a model")
    p.add_argument("--group-timeout", type=int, help="Optional wall-clock timeout in seconds per simulator group")
    return p


def sim_env(benchmark, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    paths = [WORKER.parents[1], ROOT / "third_party/pear", ROOT / "third_party/Fast-RUA/harness/src"]
    if benchmark == "robodojo":
        exe = os.getenv("ROBODOJO_PYTHON", RUNTIME / "dojo/bin/python")
        paths.extend([DOJO, DOJO / "XPolicyLab", DOJO / "third_party/curobo"])
        paths.extend(sorted((DOJO / "third_party/IsaacLab/source").glob("isaaclab*")))
        env.setdefault("OMNI_KIT_ALLOW_ROOT", "1")
    else:
        exe = os.getenv("LIBERO_PYTHON", RUNTIME / "libero/bin/python")
        # CUDA images often prepend a system libtorch incompatible with the CPU wheel.
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            if p and not p.rstrip("/").endswith(("/torch/lib", "/torch_tensorrt/lib")))
        if env.setdefault("MUJOCO_GL", "egl") == "egl" and NVIDIA_EGL.is_file():
            # Conda can restrict GLVND to Mesa even on an NVIDIA worker.
            env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(NVIDIA_EGL))
            env["MUJOCO_EGL_DEVICE_ID"] = gpu
        paths.append(LIBERO)
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    return Path(exe).absolute(), env


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def wait_ready(proc, port, timeout, cancel):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while not cancel.is_set() and proc.poll() is None and time.monotonic() < deadline:
        try:
            with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"Policy server on {port} did not start. Check server.log")


def worker(args, policy_flags, directory, gpu, port, sam, work, cancel):
    exe, env = sim_env(args.benchmark, gpu)
    folder = directory / "workers" / f"gpu{gpu}" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    if args.sim_smoke:
        cmd = [sys.executable, str(WORKER.with_name("smoke.py")), args.benchmark, str(port), str(folder)]
    else:
        cmd = [sys.executable, str(ROOT / "scripts/serve_harness.py"), *policy_flags, "--shared-vlm",
               "--port", str(port), "--log-dir", str(folder)]
        if sam is not None:
            cmd.extend(["--sam3-port", str(sam.port + port - args.first_port)])
    with (folder / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
        try:
            wait_ready(proc, port, 120 + (sam.startup_timeout if sam else 0), cancel)
            for index, group in enumerate(work):
                if cancel.is_set():
                    return
                path = folder / f"group-{index:04}"
                path.mkdir()
                plan = dict(benchmark=args.benchmark, jobs=group, directory=str(directory), port=port,
                            smoke=args.sim_smoke, checkout=str(DOJO if args.benchmark == "robodojo" else LIBERO),
                            pro_data=str(DATA / "LIBERO-PRO") if args.benchmark == "libero_pro" else None)
                write_json(path / "jobs.json", plan)
                with (path / "simulator.log").open("w") as out:
                    sim = subprocess.Popen([exe, WORKER, path / "jobs.json"], cwd=path, env=env,
                                           stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        started = time.monotonic()
                        while (code := sim.poll()) is None:
                            if cancel.wait(.5):
                                return
                            if proc.poll() is not None:
                                raise RuntimeError(f"Policy server exited. See {folder}/server.log")
                            if args.group_timeout and time.monotonic() - started > args.group_timeout:
                                raise TimeoutError(f"Simulator timeout. See {path}/simulator.log")
                    finally:
                        stop(sim)
                if code or any(not (directory / "episodes" / (j["id"] + ".json")).is_file() for j in group):
                    raise RuntimeError(f"Simulator failed. See {path}/simulator.log and {folder}/server.log")
        finally:
            stop(proc)


def run(args, flags):
    flags = ["--config", str(args.config.resolve()), "--benchmark", args.benchmark, *flags]
    opts = server.build_parser().parse_args(flags)
    if opts.smoke_test or opts.log_dir or opts.host != "127.0.0.1":
        raise ValueError("Use --sim-smoke and --run-dir with the local batch launcher")
    vlm, sam = server.main(flags, check_only=True)
    config = yaml.safe_load(args.config.read_text())
    model = opts.model or config["model"]
    work = list(jobs(args))
    gpus = [g.strip() for g in args.gpus.split(",")]
    if not all(g.isdecimal() for g in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("Specify distinct numeric GPU IDs")
    if args.sim_smoke:
        if model in ("pear", "fastrua") or args.official:
            raise ValueError("--sim-smoke requires the generic Harness and a non-official trial selection")
        vlm = sam = None
    if args.group_timeout is not None and args.group_timeout <= 0:
        raise ValueError("--group-timeout must be positive")
    if args.resume and not args.run_dir:
        raise ValueError("--resume requires --run-dir or RUN_DIR")
    args.first_port = opts.port
    kind = "test" if args.sim_smoke else "main"
    preset = "feedback" if args.sim_smoke else model
    fmt = "eef_destination" if args.sim_smoke else opts.action_format or config.get("action_format", "eef_absolute")
    selection = args.set or (args.suite if args.suite and args.task is None else work[0]["task"])
    name = f"{args.benchmark}_{selection}_{preset}_{fmt}"
    directory = (args.run_dir or ROOT / experiment_dir(kind, name)).resolve()
    manifest = dict(benchmark=args.benchmark, smoke=args.sim_smoke, model=preset,
                    config=config, policy_flags=flags, jobs=work)
    if args.resume:
        if json.loads((directory / "manifest.json").read_text()) != manifest:
            raise ValueError("Configuration or trial selection changed since the original run")
    pending = [j for j in work if not (args.resume and (directory / "episodes" / (j["id"] + ".json")).exists())]
    batches = groups(pending)
    n = min(len(gpus), len(batches))
    ports = list(range(opts.port, opts.port + n))
    if sam:
        ports.extend(range(sam.port, sam.port + n))
    if vlm:
        ports.append(vlm.port)
    if len(set(ports)) < len(ports) or any(not 0 < p < 65536 for p in ports):
        raise ValueError("Invalid or overlapping policy, SAM3 and vLLM port ranges")
    print(json.dumps(dict(directory=str(directory), benchmark=args.benchmark, model=manifest["model"],
                          episodes=len(work), pending=len(pending), groups=len(batches), workers=n,
                          first=work[0], last=work[-1], ports=ports)), flush=True)
    if args.dry_run:
        return
    if not args.resume and directory.exists() and any(directory.iterdir()):
        raise ValueError("Output directory is not empty. Choose a new path or use --resume")
    if n:
        exe, _ = sim_env(args.benchmark, gpus[0])
        if not exe.exists():
            raise FileNotFoundError(f"Missing simulator Python {exe}")
        if model == "fastrua" and shutil.which("bwrap", path=os.defpath) is None:
            raise FileNotFoundError("Install bubblewrap on the Fast-RUA worker before starting inference")
        check_assets(args.benchmark, pending, DATA)
        for port in ports:
            if opts.shared_vlm and vlm and port == vlm.port:
                continue
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
    if not args.resume:
        write_json(directory / "manifest.json", manifest)
    cancel = Event()
    try:
        with ExitStack() as resources:
            if n and vlm and not opts.shared_vlm:
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
                server.start_vlm(resources, model, vlm, directory / "shared.log", False)
            with ThreadPoolExecutor(max_workers=max(1, n)) as pool:
                try:
                    futures = [pool.submit(worker, args, flags, directory, gpus[i], opts.port + i,
                                           sam, batches[i::n], cancel) for i in range(n)]
                    for future in as_completed(futures):
                        future.result()
                finally:
                    cancel.set()
    finally:
        summary = report(directory, manifest)
        write_json(directory / "summary.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}), flush=True)
    if summary["completed"] != len(work):
        raise RuntimeError("Incomplete experiment")
    if args.sim_smoke and summary["policy_errors"]:
        raise RuntimeError("Feedback policy failed")


if __name__ == "__main__":
    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    cli = parser()
    try:
        run(*cli.parse_known_args())
    except (OSError, ValueError, RuntimeError) as error:
        cli.error(str(error))
