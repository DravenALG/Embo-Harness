"""Select robot-specific action math without changing model session behavior."""

from src.agent import executor
from pathlib import Path


DEFAULT_VIEWS = "dual"
CAMERAS_BY_VIEW = {
    "single": ("exterior_image",),
    "dual": ("exterior_image", "wrist_image"),
    "triple": ("exterior_image", "exterior_right_image", "wrist_image"),
}


def get_executor(benchmark="robolab"):
    if benchmark != "robolab":
        raise ValueError("Only the RoboLab harness is supported")
    return executor


def action_dim(benchmark, action_format):
    get_executor(benchmark)
    return 8


def gripper_columns(benchmark, action_format):
    action_dim(benchmark, action_format)
    return [7]


def camera_names(benchmark, views):
    get_executor(benchmark)
    return CAMERAS_BY_VIEW[views]


def prompt_path(benchmark, configured=None):
    get_executor(benchmark)
    directory = Path(__file__).parent / "prompts"
    return Path(configured) if configured is not None else directory / "system_robolab.md"
