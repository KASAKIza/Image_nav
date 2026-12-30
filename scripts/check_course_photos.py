"""Exercise the six external goal images with real localization and MuJoCo.

The default run follows the editor settings. --paired uses the same visual start
and single-route options for both strategies. Camera truth is unavailable for
these images, so goal errors are relative to the resolved body destination.
"""
import argparse
from pathlib import Path
import subprocess
import sys

from go2_gs_image_nav.gsnav.map_selection import COURSE_MAPS, prepare_course_map
from go2_gs_image_nav.scripts.verify_navigation import main as verify, read_trial


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--seed", type=int, default=9101)
    parser.add_argument("--paired", action="store_true", help="compare temporal and recovery with a visual start")
    args = parser.parse_args(argv)
    if args.out.exists() or args.seed < 0:
        parser.error("choose a new directory and a non-negative sensor seed")
    out = args.out.resolve()
    out.mkdir(parents=True)
    modes = ("temporal", "recovery") if args.paired else ("geometric",)
    trials, problems = [], []
    for name, (key, _) in COURSE_MAPS.items():
        config = prepare_course_map(name)
        for number in ("01", "02"):
            image = ROOT/"assets"/"examples"/key/f"far_{number}.png"
            for strategy in modes:
                label = f"{key}-{number}-{strategy}"
                trace = out/f"{label}.jsonl"
                # A 43 m corridor requires more than 120 s at the baseline's
                # 0.35 m/s even with ideal tracking. Use the same limit for each pair.
                limit = "180" if key == "corridor" else "110"
                command = [sys.executable, "-m", "go2_gs_image_nav.gsnav.live_sim", "--headless",
                           "--seed", str(args.seed), "--case", "0", "--max-seconds", limit,
                           "--config", str(config), "--goal", str(image), "--strategy", strategy,
                           "--planner", "single" if args.paired else "multi",
                           "--diagnostics", str(trace)]
                print(f"Running {label}", flush=True)
                with (out/f"{label}.log").open("x", encoding="utf-8") as log:
                    result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                try:
                    row = read_trial(trace)
                    if result.returncode != int(row["status"] != "reached") or row["source"] != "photo":
                        raise ValueError(f"unexpected exit code {result.returncode} or goal source")
                except (OSError, ValueError, KeyError) as error:
                    print(f"{label}: {error}", file=sys.stderr, flush=True)
                    problems.append(label)
                    continue
                print(label, row["status"], row["actual_remaining_m"], row["reason"], flush=True)
                trials.append(str(trace))
    if problems:
        print("Incomplete runs, check their individual logs:", *problems, file=sys.stderr)
        return 2
    pair_check = ["--photo-pairs"] if args.paired else []
    return verify([*trials, "--out", str(out/"verified.csv"), "--clearance", *pair_check])


if __name__ == "__main__":
    raise SystemExit(main())
