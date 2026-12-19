"""Select robot-specific action math without changing model session behavior."""

from pathlib import Path

from src.agent import bimanual, executor


SIM_BENCHMARKS = ("libero", "libero_pro", "robodojo")
BENCHMARKS = ("robolab", *SIM_BENCHMARKS)
DEFAULT_VIEWS = "dual"
CAMERAS_BY_VIEW = {
    "single": ("exterior_image",),
    "dual": ("exterior_image", "wrist_image"),
    "triple": ("exterior_image", "exterior_right_image", "wrist_image"),
}


def get_executor(benchmark="robolab"):
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    return bimanual if benchmark == "robodojo" else executor


def action_dim(benchmark, action_format):
    get_executor(benchmark)
    if benchmark == "robodojo":
        return 14 if action_format.startswith("joint_") else 16
    return 8


def gripper_columns(benchmark, action_format):
    width = action_dim(benchmark, action_format)
    return [width // 2 - 1, width - 1] if benchmark == "robodojo" else [7]


def camera_names(benchmark, views):
    get_executor(benchmark)
    if benchmark == "robodojo":
        # The bundled dual preset means external + wrist views, one per arm.
        return ("head_image",) if views == "single" else ("head_image", "left_wrist_image", "right_wrist_image")
    if benchmark != "robolab" and views == "triple":
        raise ValueError("LIBERO supports single or dual views")
    return CAMERAS_BY_VIEW[views]


def prompt_path(benchmark, configured=None):
    get_executor(benchmark)
    directory = Path(__file__).parent / "prompts"
    path = Path(configured) if configured is not None else directory / "system_robolab.md"
    if benchmark != "robolab":
        if path.resolve() == (directory / "system_real_world.md").resolve():
            raise ValueError("The real-world template is reserved for DROID")
        if path.resolve() == (directory / "system_robolab.md").resolve():
            name = "robodojo" if benchmark == "robodojo" else "libero"
            return directory / f"system_{name}.md"
    return path
