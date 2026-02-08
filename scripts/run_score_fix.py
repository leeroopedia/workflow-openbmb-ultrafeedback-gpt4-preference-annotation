#!/usr/bin/env python3
"""
Validate and correct anomalous overall scores in the UltraFeedback dataset.

Identifies completions with overall_score=10 and cross-references against
fine-grained aspect ratings. Applies three correction strategies:
- Keep: fine-grained average > 4 (legitimately high quality)
- Re-annotate: fine-grained average 2-4 (ambiguous, re-query GPT-4)
- Flip to 1: fine-grained average <= 2 (clearly low quality)

Usage:
    python scripts/run_score_fix.py --config config/default.yaml
    python scripts/run_score_fix.py --dataset openbmb/UltraFeedback --output corrected/
    python scripts/run_score_fix.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.validators.score_fix import process_completions
from src.utils.config import (
    load_config,
    get_openai_config,
    get_data_config,
    get_score_validation_config,
)
from src.utils.data_loader import load_completions_from_hub

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="HuggingFace dataset ID (overrides config).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for corrected dataset (overrides config).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    openai_config = get_openai_config(config)
    data_config = get_data_config(config)
    score_config = get_score_validation_config(config)

    dataset_id = args.dataset or data_config.get("hf_dataset", "openbmb/UltraFeedback")
    output_path = args.output or score_config.get("output_path", "UltraFeedback")
    flip_threshold = score_config.get("flip_threshold", 2)
    reannotate_threshold = score_config.get("reannotate_threshold", 4)
    model = openai_config.get("model", "gpt-4-0613")

    logger.info("Starting score validation and correction")
    logger.info("Dataset: %s", dataset_id)
    logger.info("Thresholds: flip <= %s, re-annotate <= %s", flip_threshold, reannotate_threshold)

    dataset = load_completions_from_hub(dataset_id)
    stats = {0: 0, 1: 0, 2: 0}

    def process_fn(example):
        return process_completions(
            example,
            stats=stats,
            model=model,
            flip_threshold=flip_threshold,
            reannotate_threshold=reannotate_threshold,
        )

    dataset = dataset.map(process_fn, load_from_cache_file=False)

    total = sum(stats.values())
    logger.info(
        "%d completions with overall_score=10: %d kept, %d re-annotated, %d flipped to 1",
        total, stats[0], stats[1], stats[2],
    )

    dataset.save_to_disk(output_path)
    logger.info("Corrected dataset saved to: %s", output_path)
    logger.info("Score validation completed successfully!")


if __name__ == "__main__":
    main()
