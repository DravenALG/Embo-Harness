"""Default experiment directories relative to the repository root."""

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

VERSION = "embo-harness"


def experiment_dir(kind: Literal["main", "analysis", "test"], description: str, timestamp: str = "") -> Path:
    # Model IDs can contain slashes. Keep the description in one directory.
    name = re.sub(r"[^\w.-]+", "_", description).strip("._")
    stamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return Path("outputs") / f"{kind}_experiments" / VERSION / f"{name}_{stamp}"
