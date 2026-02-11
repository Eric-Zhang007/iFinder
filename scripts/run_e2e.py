import argparse
import os
import sys
from typing import Any, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from autopilot_vqa.pipeline.stage1 import Stage1Pipeline
from autopilot_vqa.pipeline.stage2 import Stage2Pipeline
from autopilot_vqa.utils.logging import setup_logging


def run_e2e(
    input_video: Optional[str],
    input_frames_dir: Optional[str],
    output_dir: str,
    config_path: Optional[str] = None,
    stage1_only: bool = False,
    stage2_only: bool = False,
    runner_name: Optional[str] = None,
) -> dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    stage1_dir = os.path.join(output_dir, "stage1")
    stage2_dir = os.path.join(output_dir, "stage2")
    os.makedirs(stage1_dir, exist_ok=True)
    os.makedirs(stage2_dir, exist_ok=True)
    setup_logging(output_dir)

    out: dict[str, Any] = {}
    stage1_json_path = os.path.join(stage1_dir, "stage1_output.json")

    if not stage2_only:
        stage1 = Stage1Pipeline(config_path=config_path)
        out["stage1"] = stage1.run(
            input_video=input_video,
            input_frames_dir=input_frames_dir,
            output_dir=stage1_dir,
        )

    if not stage1_only:
        stage2 = Stage2Pipeline(config_path=config_path)
        out["stage2"] = stage2.run(
            input_video=input_video,
            input_frames_dir=input_frames_dir,
            output_dir=stage2_dir,
            stage1_output_json=stage1_json_path if os.path.exists(stage1_json_path) else None,
            runner_name=runner_name,
        )

    return out


def main():
    parser = argparse.ArgumentParser(description="Run Stage1 + Stage2 E2E pipeline")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--frames_dir", type=str, help="Path to frames directory")
    parser.add_argument("--output_dir", required=True, type=str, help="Output root directory")
    parser.add_argument("--config", type=str, help="Path to config yaml")
    parser.add_argument("--stage1_only", action="store_true")
    parser.add_argument("--stage2_only", action="store_true")
    parser.add_argument("--runner", choices=["dummy", "dino"], type=str)

    args = parser.parse_args()
    if args.stage1_only and args.stage2_only:
        raise ValueError("--stage1_only and --stage2_only cannot be both set")

    try:
        run_e2e(
            input_video=args.video,
            input_frames_dir=args.frames_dir,
            output_dir=args.output_dir,
            config_path=args.config,
            stage1_only=args.stage1_only,
            stage2_only=args.stage2_only,
            runner_name=args.runner,
        )
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
