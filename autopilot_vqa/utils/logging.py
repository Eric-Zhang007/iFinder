import logging
import sys
from pathlib import Path

def setup_logging(output_dir: str, level=logging.INFO):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(output_dir) / "stage1.log"
    
    logger = logging.getLogger("AutopilotVQA")
    logger.setLevel(level)
    logger.handlers = []

    formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger

def get_logger():
    return logging.getLogger("AutopilotVQA")