"""Tests for response parsing logic."""

import pytest
from src.annotation.critique import parse_critique_response
from src.annotation.preference import parse_preference_response
from src.validators.score_fix import calculate_average_rating, check_score


class TestCritiqueParsing:
    """Tests for critique response parsing."""

    def test_parse_standard_response(self):
        response = "Good work on following the instruction.\nOverall Score: 7"
        critique, score = parse_critique_response(response)
        assert critique == "Good work on following the instruction."
        assert score == "7"

    def test_parse_fraction_score(self):
        response = "The answer is partially correct.\nOverall Score: 8/10"
        critique, score = parse_critique_response(response)
        assert critique == "The answer is partially correct."
        assert score == 8.0

    def test_parse_invalid_response_raises(self):
        with pytest.raises(ValueError):
            parse_critique_response("No score delimiter here")


class TestPreferenceParsing:
    """Tests for preference response parsing."""

    def test_parse_simple_aspect(self):
        response = (
            "Rating: 4\nRationale: Good alignment\n\n"
            "Rating: 3\nRationale: Partial compliance\n\n"
            "Rating: 5\nRationale: Perfect\n\n"
            "Rating: 2\nRationale: Poor focus"
        )
        annotations = parse_preference_response(response, "instruction_following")
        assert len(annotations) == 4
        assert annotations[0]["Rating"] == "4"
        assert annotations[2]["Rating"] == "5"

    def test_parse_na_rating(self):
        response = (
            "Rating: N/A\nRationale: Creative task\n\n"
            "Rating: 3\nRationale: Some issues\n\n"
            "Rating: 4\nRationale: Good\n\n"
            "Rating: 5\nRationale: Excellent"
        )
        annotations = parse_preference_response(response, "honesty")
        assert annotations[0]["Rating"] == "N/A"

    def test_parse_detailed_aspect(self):
        response = (
            "Type: 1, 2\nRationale: Factual errors\nRating: 2\nRationale: Severe issues\n\n"
            "Type: None\nRationale: No issues\nRating: 5\nRationale: Clean\n\n"
            "Type: 3\nRationale: Self-contradiction\nRating: 3\nRationale: Partial\n\n"
            "Type: 1\nRationale: Minor error\nRating: 4\nRationale: Mostly good"
        )
        annotations = parse_preference_response(response, "truthfulness")
        assert len(annotations) == 4
        assert annotations[1]["Type"] == "None"
        assert annotations[0]["Rating"] == "2"

    def test_parse_wrong_section_count_raises(self):
        with pytest.raises(ValueError):
            parse_preference_response("Only one section", "instruction_following")


class TestScoreValidation:
    """Tests for score validation logic."""

    def test_calculate_average_rating(self):
        annotations = {
            "instruction_following": {"Rating": "4"},
            "honesty": {"Rating": "3"},
            "truthfulness": {"Rating": "5"},
            "helpfulness": {"Rating": "2"},
        }
        avg = calculate_average_rating(annotations)
        assert avg == 3.5

    def test_calculate_average_with_na(self):
        annotations = {
            "honesty": {"Rating": "N/A"},
            "instruction_following": {"Rating": "4"},
        }
        avg = calculate_average_rating(annotations)
        assert avg == 4.0

    def test_check_score_keep(self):
        assert check_score(5.0) == 0

    def test_check_score_reannotate(self):
        assert check_score(3.0) == 1

    def test_check_score_flip(self):
        assert check_score(1.5) == 2

    def test_check_score_boundary_flip(self):
        assert check_score(2.0) == 2

    def test_check_score_boundary_reannotate(self):
        assert check_score(4.0) == 1
