"""Benchmark inventories, trial selection and reporting. No simulator imports."""

import ast
from collections import defaultdict
import json
from pathlib import Path
import runpy
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
LIBERO = ROOT / "third_party/LIBERO-PRO"
DOJO = ROOT / "third_party/RoboDojo"
LIMITS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
PERTURBATIONS = ("lan", "object", "swap", "task")


def dojo_tasks():
    inventory = DOJO / "scripts/internal/task_inventory.py"
    # Do not import RoboDojo's top-level src/task packages into the policy interpreter.
    for node in ast.parse(inventory.read_text()).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "DIMENSION_TASKS":
            groups = ast.literal_eval(node.value)
            tasks = {t: group for group, names in groups.items() for t in names}
            tasks.update({t + "_random": "generalization" for t in groups["generalization"]})
            return tasks
    raise ValueError(f"Cannot read task inventory from {inventory}")


def jobs(args):
    if args.runs is not None and (args.runs < 1 or args.official):
        raise ValueError("--runs requires a positive count and cannot override --official")
    if args.seed is not None and (args.seed < 0 or args.official):
        raise ValueError("--seed must be nonnegative and cannot override --official")
    if args.set and (args.task is not None or args.suite or args.perturbation):
        raise ValueError("Select a task/suite or --set full")
    seed = args.seed or 0
    if args.benchmark == "robodojo":
        if args.suite or args.perturbation or seed > 2:
            raise ValueError("RoboDojo takes --task NAME and --seed 0, 1 or 2")
        tasks = dojo_tasks()
        selected = list(tasks) if args.set else [args.task or "stack_blocks"]
        for task in selected:
            if task not in tasks:
                raise ValueError(f"Unknown RoboDojo task {task}")
            count = 25 if tasks[task] == "generalization" else 50
            for layout_set in (range(3) if args.official else [seed]):
                for index in range(count if args.official else args.runs or 1):
                    if index >= count:
                        raise ValueError(f"{task} supports {count} layouts per seed")
                    yield dict(id=f"{task}_s{layout_set}_l{index}", task=task, suite=tasks[task],
                               seed=layout_set, index=index)
        return

    pro = args.benchmark == "libero_pro"
    suites = [s for s in LIMITS if s != "libero_90"] if args.set else [args.suite or "libero_spatial"]
    if args.perturbation and not pro:
        raise ValueError("Only LIBERO-Pro has --perturbation")
    for base in suites:
        if base not in LIMITS or (pro and base == "libero_90"):
            raise ValueError(f"Unknown {args.benchmark} suite {base}")
        variants = PERTURBATIONS if args.set and pro else [args.perturbation or "lan"]
        size = 90 if base == "libero_90" else 10
        numbers = range(size) if args.set or (args.suite and args.task is None) else [int(args.task or 0)]
        for variant in variants:
            suite = f"{base}_{variant}" if pro else base
            for number in numbers:
                if not 0 <= number < size:
                    raise ValueError(f"Task index out of range for {suite}")
                task = f"{suite}_t{number}"
                for index in range(seed, seed + (50 if args.official else args.runs or 1)):
                    if index >= 50:
                        raise ValueError("LIBERO initial state indices are 0..49")
                    yield dict(id=f"{task}_i{index}", task=task, suite=suite, task_id=number,
                               seed=index, index=index, limit=LIMITS[base])


def groups(jobs):
    result = defaultdict(list)
    for job in jobs:
        result[(job["task"], None if "task_id" in job else job["seed"])].append(job)
    return list(result.values())


def check_assets(benchmark, pending, data):
    """Check all requested files before reserving model GPUs."""
    if benchmark == "robodojo":
        assets = DOJO / "Assets"
        for path in ("XPolicyLab/__init__.py", "third_party/curobo/curobo/__init__.py",
                     "third_party/IsaacLab/apps/isaaclab.python.kit"):
            if not (DOJO / path).is_file():
                raise FileNotFoundError(f"Missing {path} in RoboDojo. Initialize its recursive submodules.")
        paths = [assets / "Robots/x5/curobo.yml"]
        paths += [assets / "Eval_Layout/RoboDojo/arx_x5" / str(job["seed"]) /
                  f"{job['task']}_{job['index']}.json" for job in pending]
    else:
        root = LIBERO / "libero/libero"
        tasks = runpy.run_path(str(root / "benchmark/libero_suite_task_map.py"))["libero_task_map"]
        assets = data / "LIBERO-PRO" if benchmark == "libero_pro" else root
        paths = []
        for group in groups(pending):
            job = group[0]
            suite = job["suite"]
            name = tasks[suite][job["task_id"]]
            paths.extend([assets / "bddl_files" / suite / f"{name}.bddl",
                          assets / "init_files" / suite / f"{name}.pruned_init"])
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing {path}. Run bash scripts/prepare_benchmarks.sh {benchmark}")


def report(directory, manifest):
    results = []
    by_task = defaultdict(list)
    by_suite = defaultdict(list)
    by_seed = defaultdict(list)
    for job in manifest["jobs"]:
        path = directory / "episodes" / (job["id"] + ".json")
        if path.exists():
            row = json.loads(path.read_text())
            if any(row.get(k) != v for k, v in job.items()) or type(row.get("success")) is not bool:
                raise ValueError(f"Invalid episode record {path}")
            by_suite[job["suite"]].append(row)
            if manifest["benchmark"] == "robodojo":
                by_seed[str(job["seed"])].append(row)
            results.append(row)
            by_task[job["task"]].append(row)

    def metrics(rows):
        counts = dict(completed=len(rows), policy_errors=sum("error" in r for r in rows))
        if rows and not manifest["smoke"]:
            counts.update(success_rate=mean(float(r["success"]) for r in rows), score=mean(r["score"] for r in rows))
        return counts

    return dict(benchmark=manifest["benchmark"], benchmark_result=not manifest["smoke"],
                planned=len(manifest["jobs"]), **metrics(results),
                suites={name: metrics(rows) for name, rows in by_suite.items()},
                seeds={name: metrics(rows) for name, rows in by_seed.items()},
                tasks={name: metrics(rows) for name, rows in by_task.items()})
