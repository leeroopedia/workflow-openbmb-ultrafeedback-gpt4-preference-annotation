#!/usr/bin/env python3
"""
Run critique annotation on LLM completions using GPT-4.

This is the first pass of the annotation pipeline. For each completion,
GPT-4 produces a textual critique and an overall quality score (1-10).

Usage:
    python scripts/run_critique.py --config config/default.yaml
    python scripts/run_critique.py --config config/default.yaml --subsets sharegpt flan
    python scripts/run_critique.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.annotation.critique import annotate_critique
from src.utils.config import load_config, get_openai_config, get_data_config
from src.utils.data_loader import load_completions_from_json, save_annotations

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
        "--subsets",
        nargs="+",
        type=str,
        default=None,
        help="Specific subsets to process (overrides config).",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Input directory containing completion JSON files (overrides config).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for annotated results (overrides config).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    openai_config = get_openai_config(config)
    data_config = get_data_config(config)

    subsets = args.subsets or data_config.get("subsets", [])
    input_dir = args.input_dir or data_config.get("input_dir", "completion_data")
    output_dir = args.output_dir or data_config.get("output_dir", "annotation")

    logger.info("Starting critique annotation pipeline")
    logger.info("Subsets: %s", subsets)
    logger.info("Input: %s, Output: %s", input_dir, output_dir)

    for subset in subsets:
        logger.info("Processing subset: %s", subset)

        dataset = load_completions_from_json(input_dir, subset)
        annotated = []

        for example in tqdm(dataset, total=len(dataset), desc=f"Critique [{subset}]"):
            result = annotate_critique(
                example,
                model=openai_config.get("model", "gpt-4-0613"),
                temperature=openai_config.get("temperature", 0),
                max_tokens=openai_config.get("max_tokens_critique", 1024),
                top_p=openai_config.get("top_p", 0.6),
            )
            annotated.append(result)

        save_annotations(annotated, output_dir, f"{subset}.json")
        logger.info("Completed subset: %s (%d examples)", subset, len(annotated))

    logger.info("Critique annotation pipeline completed successfully!")


if __name__ == "__main__":
    main()
