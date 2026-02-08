"""
Score validation and correction module.

Identifies completions with anomalous overall_score=10 by cross-referencing
against fine-grained aspect ratings. Applies three correction strategies:
keep, re-annotate via GPT-4, or flip to 1.
"""

import logging
from typing import Any, Dict, Optional

from src.templates.critique import CRITIQUE_SYSTEM_PROMPT, SCORE_FIX_FEEDBACK_PROMPT
from src.utils.api import call_openai

logger = logging.getLogger(__name__)


def calculate_average_rating(annotations: Dict[str, Any]) -> Optional[float]:
    """Calculate the average rating across all annotation aspects.

    Extracts the "Rating" value from each aspect's annotation, skipping
    entries marked as "N/A".

    Args:
        annotations: Dictionary mapping aspect names to annotation dicts,
            each containing a "Rating" field.

    Returns:
        The average rating as a float, or None if no valid ratings exist.
    """
    ratings = []
    for aspect_data in annotations.values():
        if isinstance(aspect_data, dict) and "Rating" in aspect_data:
            if aspect_data["Rating"] != "N/A":
                try:
                    ratings.append(int(aspect_data["Rating"]))
                except (ValueError, TypeError):
                    continue
        elif isinstance(aspect_data, list):
            for entry in aspect_data:
                if isinstance(entry, dict) and "Rating" in entry:
                    if entry["Rating"] != "N/A":
                        try:
                            ratings.append(int(entry["Rating"]))
                        except (ValueError, TypeError):
                            continue

    return sum(ratings) / len(ratings) if ratings else None


def check_score(fine_grained_score: float, flip_threshold: float = 2, reannotate_threshold: float = 4) -> int:
    """Determine the correction action for a score=10 completion.

    Args:
        fine_grained_score: Average of fine-grained aspect ratings.
        flip_threshold: Score at or below which we flip to 1.
        reannotate_threshold: Score at or below which we re-annotate.

    Returns:
        Action code: 0 = keep as 10, 1 = re-annotate, 2 = flip to 1.
    """
    if fine_grained_score <= flip_threshold:
        return 2  # flip to 1
    elif fine_grained_score <= reannotate_threshold:
        return 1  # re-annotate
    else:
        return 0  # remain


def process_completions(
    example: Dict[str, Any],
    stats: Dict[int, int],
    model: str = "gpt-4-0613",
    flip_threshold: float = 2,
    reannotate_threshold: float = 4,
) -> Dict[str, Any]:
    """Process completions to fix anomalous overall_score=10 values.

    For each completion with overall_score==10:
    1. Calculate the average fine-grained rating
    2. If average <= flip_threshold: set score to 1
    3. If average <= reannotate_threshold: re-annotate via GPT-4
    4. Otherwise: keep as 10

    Args:
        example: Dictionary with "instruction" and "completions" fields.
        stats: Mutable dict tracking counts {0: kept, 1: re-annotated, 2: flipped}.
        model: OpenAI model for re-annotation.
        flip_threshold: Threshold for direct flip to 1.
        reannotate_threshold: Threshold for GPT-4 re-annotation.

    Returns:
        The example with corrected overall_score values.
    """
    for completion in example["completions"]:
        avg_rating = calculate_average_rating(completion.get("annotations", {}))
        if avg_rating is not None:
            completion["fine-grained_score"] = avg_rating

        if completion.get("overall_score") == 10:
            if avg_rating is None:
                logger.warning("No fine-grained ratings available for score=10 completion")
                continue

            action = check_score(avg_rating, flip_threshold, reannotate_threshold)
            stats[action] = stats.get(action, 0) + 1

            if action == 2:
                completion["overall_score"] = 1
            elif action == 1:
                # Re-annotate with GPT-4 using original critique as context
                custom_system_prompt = completion.get("custom_system_prompt", "")
                if completion.get("principle") == "verbalized_calibration":
                    custom_system_prompt = custom_system_prompt.split("For instance, ")[0].strip()

                full_instruction = "\n".join([
                    example["instruction"],
                    "Note: " + custom_system_prompt,
                ])
                user_prompt = SCORE_FIX_FEEDBACK_PROMPT.format(
                    instruction=full_instruction,
                    completion=completion["response"],
                    critique=completion.get("critique", ""),
                )

                try:
                    response = call_openai(
                        model=model,
                        system_prompt=CRITIQUE_SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        temperature=0,
                        max_tokens=1,
                        top_p=0.6,
                    )
                    if "/" in response:
                        response = response.split("/")[0].strip()
                    score = float(response.strip())
                    completion["overall_score"] = score
                except Exception as e:
                    logger.error("Re-annotation failed: %s", e)
            # action == 0: keep as 10

    return example
