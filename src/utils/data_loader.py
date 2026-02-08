"""
Data loading utilities for completion datasets.

Supports loading from local JSON files and HuggingFace Hub datasets.
"""

import json
import logging
import os
from typing import Any, Dict, List

import datasets
import pandas as pd

logger = logging.getLogger(__name__)


def load_completions_from_json(
    input_dir: str, subset: str
) -> datasets.Dataset:
    """Load completion data from a JSON file and convert to HuggingFace Dataset.

    Each JSON file should contain a list of records, where each record has:
    - instruction: str
    - completions: list of dicts with model, principle, custom_system_prompt, response

    Args:
        input_dir: Directory containing the JSON files.
        subset: Name of the subset (e.g., "sharegpt", "truthful_qa").

    Returns:
        HuggingFace Dataset containing the loaded records.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
    """
    file_path = os.path.join(input_dir, f"{subset}.json")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Completion data not found: {file_path}")

    logger.info("Loading completion data from %s", file_path)
    with open(file_path, "r") as f:
        data = json.load(f)

    df = pd.DataFrame(data)
    dataset = datasets.Dataset.from_pandas(df)
    logger.info("Loaded %d examples from subset '%s'", len(dataset), subset)
    return dataset


def load_completions_from_hub(dataset_id: str) -> datasets.Dataset:
    """Load the UltraFeedback dataset from HuggingFace Hub.

    Args:
        dataset_id: HuggingFace dataset identifier (e.g., "openbmb/UltraFeedback").

    Returns:
        HuggingFace Dataset (train split).
    """
    logger.info("Loading dataset from HuggingFace Hub: %s", dataset_id)
    dataset = datasets.load_dataset(dataset_id)["train"]
    logger.info("Loaded %d examples from Hub", len(dataset))
    return dataset


def save_annotations(
    data: List[Dict[str, Any]], output_dir: str, filename: str
) -> str:
    """Save annotated data to a JSON file.

    Args:
        data: List of annotated example dictionaries.
        output_dir: Directory to write the output file.
        filename: Output filename (e.g., "sharegpt.json").

    Returns:
        Path to the written file.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)

    with open(output_path, "w") as f:
        json.dump(
            [{k: v for k, v in item.items()} for item in data],
            f,
            indent=4,
        )

    logger.info("Saved %d annotated examples to %s", len(data), output_path)
    return output_path
