#!/usr/bin/env python3
"""Prove that a ball-training export contains no release-test assets."""

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VISION_SOURCE = REPOSITORY_ROOT / "analytics" / "vision" / "src"
sys.path.insert(0, str(VISION_SOURCE))

from control_room_vision.ball_dataset import (  # noqa: E402
    audit_match_separated_training_dataset,
    write_match_separated_training_dataset_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    audit = audit_match_separated_training_dataset(
        manifest_path=arguments.manifest,
        dataset_root=arguments.dataset_root,
    )
    write_match_separated_training_dataset_audit(audit, arguments.output)
    print(json.dumps(audit.model_dump(mode="json"), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
