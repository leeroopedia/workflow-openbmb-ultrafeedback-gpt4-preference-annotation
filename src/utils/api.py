"""
OpenAI API wrapper with retry logic.

Provides a unified interface for calling GPT-4 with configurable parameters
and automatic retry handling for transient failures.
"""

import logging
import time
from typing import Optional

import openai

logger = logging.getLogger(__name__)

MAX_API_RETRY = 10


def call_openai(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0,
    max_tokens: int = 1024,
    top_p: float = 0.6,
    presence_penalty: float = 0,
    frequency_penalty: float = 0,
    max_retries: int = MAX_API_RETRY,
) -> str:
    """Call the OpenAI ChatCompletion API with retry logic.

    Args:
        model: OpenAI model identifier (e.g., "gpt-4-0613").
        system_prompt: System message content.
        user_prompt: User message content.
        temperature: Sampling temperature (0 = deterministic).
        max_tokens: Maximum tokens in the response.
        top_p: Nucleus sampling parameter.
        presence_penalty: Presence penalty for repetition control.
        frequency_penalty: Frequency penalty for repetition control.
        max_retries: Maximum number of retry attempts.

    Returns:
        The model's response text, stripped of leading/trailing whitespace.

    Raises:
        RuntimeError: If all retry attempts are exhausted.
        KeyboardInterrupt: Propagated immediately if user interrupts.
    """
    for attempt in range(max_retries):
        try:
            response = openai.ChatCompletion.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
            )
            return response["choices"][0]["message"]["content"].strip()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            logger.warning(
                "API call failed (attempt %d/%d): %s", attempt + 1, max_retries, e
            )
            time.sleep(1)

    raise RuntimeError(
        f"OpenAI API call failed after {max_retries} attempts"
    )
