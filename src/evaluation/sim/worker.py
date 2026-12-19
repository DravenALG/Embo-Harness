"""Start with the simulator Python and its own module search path."""

import json
from pathlib import Path
import sys
from contextlib import closing


def main():
    plan = json.loads(Path(sys.argv.pop(1)).read_text())
    if plan["benchmark"] == "robodojo":
        from sim.dojo import run
    else:
        from sim.panda import run
    from sim.episode import Connection
    with closing(Connection(plan["port"], plan["benchmark"])) as conn:
        run(plan, conn)


if __name__ == "__main__":
    main()
