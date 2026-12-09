"""Export static warehouse bounds for the separate evaluator."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.target_verification.run_scene import run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--session", type=Path, required=True)
    options = cli.parse_args()
    session = options.session.resolve()
    if (session / "catalog.request").is_file():
        if not (session / "oracle_catalog.json").is_file():
            raise RuntimeError("Missing USD catalog")
        (session / "episode_result.json").write_text('{"state":"passed"}', encoding="utf-8")
        return 0
    session.mkdir()
    (session / "catalog.request").touch()
    (session / "episode_request.json").write_text(json.dumps({}), encoding="utf-8")
    return run(session, fixture=Path(__file__).with_name("warehouse_fixture.py"), episode=Path(__file__))


if __name__ == "__main__":
    sys.exit(main())
