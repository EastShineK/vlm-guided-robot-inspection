"""Launch the local warehouse and run the configured active-observation suite."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.target_verification.run_scene import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    session = args.session.resolve()
    here = Path(__file__).resolve().parent
    if session.parent != (ROOT / "local_runs/active_reobservation").resolve() or (session / "STATUS.json").exists():
        parser.error("Expected a new active-observation session")
    return run(session, fixture=here / "warehouse_fixture.py", episode=here / "warehouse_suite.py", episode_timeout=1800)


if __name__ == "__main__":
    sys.exit(main())
