#!/usr/bin/env python3
"""
Run fine-grained preference annotation on LLM completions using GPT-4.

This is the second pass of the annotation pipeline. For each instruction,
GPT-4 evaluates all four completions simultaneously across four aspects:
instruction_following, honesty, truthfulness, and helpfulness.

Usage:
    python scripts/run_preference.py --config config/default.yaml
    python scripts/run_preference.py --config config/default.yaml --subsets truthful_qa
    python scripts/run_preference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.annotation.preference import annotate_preference
from src.utils.config import (
    load_config,
    get_openai_config,
    get_data_config,
    get_annotation_config,
)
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
        help="Input directory with completion JSON files (overrides config).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for annotated results (overrides config).",
    )
    parser.add_argument(
        "--aspects",
        nargs="+",
        type=str,
        default=None,
        help="Specific aspects to evaluate (overrides config).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    openai_config = get_openai_config(config)
    data_config = get_data_config(config)
    annotation_config = get_annotation_config(config)

    subsets = args.subsets or data_config.get("subsets", [])
    input_dir = args.input_dir or data_config.get("input_dir", "completion_data")
    output_dir = args.output_dir or data_config.get("output_dir", "annotation")
    aspects = args.aspects or annotation_config.get("aspects")
    shuffle_num = annotation_config.get("shuffle_num", 1)

    logger.info("Starting fine-grained preference annotation pipeline")
    logger.info("Subsets: %s", subsets)
    logger.info("Aspects: %s", aspects)

    for subset in subsets:
        logger.info("Processing subset: %s", subset)

        dataset = load_completions_from_json(input_dir, subset)
        annotated = []

        for example in tqdm(dataset, total=len(dataset), desc=f"Preference [{subset}]"):
            result = annotate_preference(
                example,
                subset=subset,
                aspects=aspects,
                shuffle_num=shuffle_num,
                model=openai_config.get("model", "gpt-4-0613"),
                temperature=openai_config.get("temperature", 0),
                max_tokens=openai_config.get("max_tokens_preference", 500),
                top_p=openai_config.get("top_p", 0.6),
            )
            annotated.append(result)

        save_annotations(annotated, output_dir, f"{subset}_annotated.json")
        logger.info("Completed subset: %s (%d examples)", subset, len(annotated))

    logger.info("Preference annotation pipeline completed successfully!")


if __name__ == "__main__":
    main()
