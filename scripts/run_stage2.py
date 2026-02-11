import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from autopilot_vqa.pipeline.stage2 import Stage2Pipeline
from autopilot_vqa.utils.logging import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Run Stage 2 Perception Pipeline")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--frames_dir", type=str, help="Path to frames directory")
    parser.add_argument("--stage1_output_json", type=str, help="Path to stage1_output.json")
    parser.add_argument("--output_dir", required=True, type=str, help="Output directory")
    parser.add_argument("--config", type=str, help="Path to config yaml")
    parser.add_argument("--runner", choices=["dummy", "dino"], type=str, help="Override stage2.perception.backend")

    args = parser.parse_args()
    setup_logging(args.output_dir)

    pipeline = Stage2Pipeline(config_path=args.config)
    try:
        pipeline.run(
            input_video=args.video,
            input_frames_dir=args.frames_dir,
            output_dir=args.output_dir,
            stage1_output_json=args.stage1_output_json,
            runner_name=args.runner,
        )
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
