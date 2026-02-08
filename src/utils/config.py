"""
Configuration loading and management.

Loads YAML configuration files and provides typed access to pipeline parameters.
"""

import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing configuration parameters.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the config file is not valid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config


def get_openai_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract OpenAI API settings from configuration.

    Args:
        config: Full configuration dictionary.

    Returns:
        Dictionary with OpenAI-specific settings.
    """
    return config.get("openai", {})


def get_data_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract data settings from configuration.

    Args:
        config: Full configuration dictionary.

    Returns:
        Dictionary with data-related settings.
    """
    return config.get("data", {})


def get_annotation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract annotation settings from configuration.

    Args:
        config: Full configuration dictionary.

    Returns:
        Dictionary with annotation-specific settings.
    """
    return config.get("annotation", {})


def get_score_validation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract score validation settings from configuration.

    Args:
        config: Full configuration dictionary.

    Returns:
        Dictionary with score validation settings.
    """
    return config.get("score_validation", {})
