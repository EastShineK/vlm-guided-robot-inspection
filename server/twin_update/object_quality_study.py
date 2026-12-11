"""Compare color-only and depth-constrained updates on observed RGB-D."""

import argparse
from pathlib import Path

from server.feature_extraction.rgbd import write_json
from server.twin_update.survey_updates import fit_case, pairs, reference_model, status


def run(source, output, steps):
    train = pairs(source / "input/train", "train")
    validation = pairs(source / "input/validation", "validation")
    base = reference_model(source / "reference_quality")
    if set(train) != set(validation):
        raise ValueError("Object training and validation groups differ")
    results = {}
    for group in sorted(train):
        profiles = {}
        for profile in ("color_only", "depth_constrained"):
            folder = output / profile / group
            folder.mkdir(parents=True)

            def progress(state, phase, detail=None):
                status(output, state, phase, profile=profile, group=group, **(detail or {}))

            progress("running", "fitting the observed object")
            decision = fit_case(train[group], base, folder, group, steps, progress, validation[group], profile=profile)
            write_json(folder / "decision.json", decision)
            fit = decision["fit"]
            profiles[profile] = next(row for row in fit["validation"] if row["step"] == fit["selected_step"])
        winner = max(profiles, key=lambda name: profiles[name]["psnr"])
        results[group] = {"selected_profile": winner, "validation": profiles}
    write_json(output / "report.json", {"selection": "highest validation PSNR among depth-eligible checkpoints",
                                        "training_source": str(source), "trials": results, "steps_per_profile": steps})
    status(output, "passed", "object variants selected using validation RGB and depth", trials=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    try:
        run(args.source_run, args.output, args.steps)
    except Exception as error:
        status(args.output, "failed", "object quality study stopped", detail=str(error))
        raise
