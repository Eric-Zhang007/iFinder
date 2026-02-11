import argparse
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from autopilot_vqa.pipeline.stage1 import Stage1Pipeline
from autopilot_vqa.utils.logging import setup_logging

def main():
    parser = argparse.ArgumentParser(description="Run Stage 1 Pipeline")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--frames_dir", type=str, help="Path to frames directory")
    parser.add_argument("--output_dir", required=True, type=str, help="Output directory")
    parser.add_argument("--config", type=str, help="Path to config yaml")
    parser.add_argument("--device", default="cuda", type=str)
    
    args = parser.parse_args()
    
    setup_logging(args.output_dir)
    
    pipeline = Stage1Pipeline(config_path=args.config)
    
    # Runners could be instantiated with real weights here
    runners = {} 
    
    try:
        pipeline.run(
            input_video=args.video,
            input_frames_dir=args.frames_dir,
            output_dir=args.output_dir,
            runners=runners
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()