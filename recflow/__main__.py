"""Command-line entry point for the RecFlow experiment."""

import argparse
import runpy
import sys


COMMANDS = {
    "demo": ("serving.demo", "Run the swap policy on a synthetic request"),
    "download": ("data.download", "Download the exposure archive and check its digest"),
    "audit": ("data.audit", "Audit the logged impressions"),
    "split": ("data.partitions", "Freeze candidate groups and time-safe histories"),
    "check-protocol": ("evaluation.check_protocol", "Check metrics, leakage boundaries and data support"),
    "encode": ("features.encoding", "Build DeepFM and DIN inputs"),
    "train-ranker": ("experiments.train_ranker", "Train and calibrate the long-view rankers"),
    "oracle": ("evaluation.oracle", "Measure the hindsight upper bound on swap benefits"),
    "sample-ddt": ("experiments.sample_ddt_batches", "Build matched training batches for DDT and BCE"),
    "train-strategies": ("experiments.train_strategies", "Fit time-ordered scores, DDT and GBDT swap heads"),
    "validate": ("experiments.validate_strategies", "Compare and freeze validation configurations"),
    "check-strategies": ("evaluation.check_strategies", "Independently check validation outputs"),
    "freeze": ("experiments.freeze", "Lock holdout inputs and selected methods"),
    "prepare-holdout": ("data.holdout", "Prepare held-out features and separate feedback"),
    "score-holdout": ("experiments.score_holdout", "Score frozen rankers on GPU"),
    "evaluate-holdout": ("evaluation.holdout", "Evaluate the locked policies and paired intervals"),
    "portable": ("models.portable", "Export and verify CPU-compatible DeepFM weights"),
    "replay": ("serving.replay", "Explain recommendations and benchmark real requests"),
}


def main():
    parser = argparse.ArgumentParser(
        prog="python -m recflow", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {name:<19} {description}" for name, (_, description) in COMMANDS.items()),
    )
    parser.add_argument("command", choices=COMMANDS)
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    runpy.run_module("recflow." + COMMANDS[command][0], run_name="__main__")


if __name__ == "__main__":
    main()
