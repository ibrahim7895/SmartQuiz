"""
Tests for short-answer question generation.

- Unit tests: fast, mocked (no GPU / no real model download required).
- Integration tests: use real files in test_files/ and the real FLAN-T5 model
  if available. They print generated questions so you can judge quality.

No API key is required (the model runs locally).
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from question_generation import (
    MODEL_DIR,
    chunk_text,
    clean_text,
    deduplicate_questions,
    estimate_difficulty,
    extract_topic,
    GENERATION_PROFILES,
    generate_candidates_for_chunk,
    generate_short_answer_questions,
    generate_questions_with_text,
    InsufficientQuestionsError,
    is_valid_model_folder,
    parse_model_output,
    select_top_questions,
    validate_candidate,
)
from api import app

TEST_FILES_DIR = Path(__file__).parent / "test_files"
SAMPLE_TXT = TEST_FILES_DIR / "sample.txt"

# Real model inference is opt-in because it can take a long time on CPU.
run_model_integration = pytest.mark.skipif(
    os.getenv("RUN_MODEL_INTEGRATION") != "1",
    reason="Set RUN_MODEL_INTEGRATION=1 to run local model inference",
)


# ---------------------------------------------------------------------------
# Unit tests (mocked / no model)
# ---------------------------------------------------------------------------


class TestCleanText:
    def test_collapses_extra_spaces(self):
        text = "Hello    world\t\tagain"
        assert clean_text(text) == "Hello world again"

    def test_collapses_blank_lines(self):
        text = "Line one\n\n\n\nLine two"
        assert clean_text(text) == "Line one\n\nLine two"

    def test_empty_string(self):
        assert clean_text("") == ""


class TestChunkText:
    def test_empty_text(self):
        assert chunk_text("") == []

    def test_short_text_one_chunk(self):
        text = "Short paragraph about cells."
        chunks = chunk_text(text, chunk_size=512)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_splits_by_paragraphs(self):
        # ~4 chars/token, so chunk_size=20 => ~80 characters max
        p1 = "A" * 50
        p2 = "B" * 50
        text = f"{p1}\n\n{p2}"
        chunks = chunk_text(text, chunk_size=20)
        assert len(chunks) == 2
        assert chunks[0] == p1
        assert chunks[1] == p2


class TestModelOutput:
    def test_parse_model_output(self):
        assert parse_model_output("question: What is chlorophyll?") == "What is chlorophyll?"


class TestValidation:
    def test_validate_candidate_ok(self):
        chunk = "Photosynthesis is the process by which plants convert light energy."
        assert validate_candidate(
            "How does photosynthesis convert light energy?",
            chunk,
        )

    def test_validate_candidate_empty_rejected(self):
        assert validate_candidate("", "chunk with answer") is False
        assert validate_candidate("What is X?", "chunk") is False


class TestDedupAndSelect:
    def test_deduplicate_keeps_first(self):
        candidates = [
            {"question": "What is photosynthesis?", "expected_answer": "A"},
            {"question": "What is photosynthesis?", "expected_answer": "B"},
            {"question": "Where does it occur?", "expected_answer": "C"},
        ]

        with patch("sentence_transformers.SentenceTransformer") as mock_cls:
            import numpy as np

            mock_model = MagicMock()
            # First two questions almost identical embeddings; third different
            mock_model.encode.return_value = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.99, 0.01, 0.0],
                    [0.0, 1.0, 0.0],
                ]
            )
            mock_cls.return_value = mock_model

            result = deduplicate_questions(candidates, threshold=0.85)

        assert len(result) == 2
        assert result[0]["question"] == "What is photosynthesis?"
        assert result[1]["question"] == "Where does it occur?"

    def test_select_top_questions(self):
        candidates = [
            {
                "question": "What is X?",
                "expected_answer": "X is a short thing.",
            },
            {
                "question": "How does photosynthesis convert light energy into chemical energy in chloroplasts?",
                "expected_answer": (
                    "It uses chlorophyll to capture light and build glucose "
                    "through light and dark reactions."
                ),
            },
        ]
        top = select_top_questions(candidates, num_questions=1)
        assert len(top) == 1
        # Longer, more diverse candidate should win
        assert "photosynthesis" in top[0]["question"].lower()

    def test_deduplicate_falls_back_when_local_embedding_model_is_incompatible(self):
        candidates = [
            {"question": "What is photosynthesis?"},
            {"question": "What is photosynthesis?"},
            {"question": "Where does photosynthesis occur?"},
        ]

        with patch(
            "sentence_transformers.SentenceTransformer",
            side_effect=TypeError("unsupported pooling configuration"),
        ):
            result = deduplicate_questions(candidates, threshold=0.85)

        assert [item["question"] for item in result] == [
            "What is photosynthesis?",
            "Where does photosynthesis occur?",
        ]

    def test_estimate_difficulty(self):
        assert estimate_difficulty("What is X?") == "easy"
        assert (
            estimate_difficulty(
                "How does photosynthesis in green plants convert sunlight into chemical energy?",
            )
            == "medium"
        )

    def test_extract_topic(self):
        topic = extract_topic(
            "Photosynthesis occurs in chloroplasts.",
            "What is photosynthesis?",
        )
        assert topic == "Photosynthesis"


class TestGeneratePipelineMocked:
    def test_generation_profile_uses_sampling_without_beam_early_stopping(self):
        model = MagicMock()
        parameter = MagicMock()
        parameter.device = "cpu"
        model.parameters.return_value = iter([parameter])
        token_tensor = MagicMock()
        token_tensor.to.return_value = token_tensor
        tokenizer = MagicMock()
        tokenizer.return_value = {"input_ids": token_tensor}
        tokenizer.batch_decode.return_value = ["What is photosynthesis?"] * 2

        result = generate_candidates_for_chunk(
            model,
            tokenizer,
            "Photosynthesis converts light energy.",
            num_candidates=2,
            attempt=2,
        )

        generation_args = model.generate.call_args.kwargs
        assert result == ["What is photosynthesis?"] * 2
        assert generation_args["do_sample"] is True
        assert generation_args["num_beams"] == 1
        assert "early_stopping" not in generation_args
        assert generation_args["temperature"] == GENERATION_PROFILES[2]["temperature"]
        assert generation_args["top_p"] == GENERATION_PROFILES[2]["top_p"]
        assert generation_args["top_k"] == GENERATION_PROFILES[2]["top_k"]

    @patch("question_generation._generate_from_normalized_text", return_value=[])
    def test_uses_normalized_source_text_once(self, mock_generate):
        normalized_text, questions = generate_questions_with_text("  مرحبا   بالعالم!\n\n\nNext  line. ", 2)
        assert normalized_text == "مرحبا بالعالم!\n\nNext line."
        assert questions == []
        mock_generate.assert_called_once_with(normalized_text, 2)

    @patch("question_generation.deduplicate_questions", side_effect=lambda c, threshold=0.85: c)
    @patch("question_generation.generate_candidates_for_chunk")
    @patch("question_generation.load_model")
    def test_generate_returns_list_of_dicts(self, mock_load, mock_gen, _mock_dedup):
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_load.return_value = (mock_model, mock_tokenizer)

        chunk_text_sample = (
            "Photosynthesis is the process by which green plants convert "
            "light energy into chemical energy."
        )
        mock_gen.return_value = [
            "question: How does photosynthesis convert light energy into chemical energy?"
        ]

        result = generate_short_answer_questions(chunk_text_sample, num_questions=1)

        assert isinstance(result, list)
        assert len(result) >= 1
        item = result[0]
        assert item["question"]
        assert item["type"] == "short_answer"
        assert "source_chunk" in item
        assert "topic" in item
        assert "difficulty" in item

    @patch("question_generation.deduplicate_questions", side_effect=lambda c, threshold=0.85: c)
    @patch("question_generation.generate_candidates_for_chunk")
    @patch("question_generation.load_model")
    def test_bounded_retries_reach_exact_requested_count(self, mock_load, mock_generate, _mock_dedup):
        mock_model = MagicMock()
        mock_load.return_value = (mock_model, MagicMock())
        mock_generate.side_effect = [
            ["question: What process converts light energy in green plants?"],
            ["question: Where does photosynthesis occur inside plant cells?"],
            ["question: How does chlorophyll help plants capture light energy?"],
        ]
        text = "Photosynthesis in green plants uses chlorophyll to convert light energy inside chloroplast cells."

        result = generate_short_answer_questions(text, num_questions=3)

        assert len(result) == 3
        assert len({item["question"] for item in result}) == 3
        assert mock_generate.call_count == 3

    @patch("question_generation.deduplicate_questions", side_effect=lambda c, threshold=0.85: c)
    @patch("question_generation.generate_candidates_for_chunk", return_value=[])
    @patch("question_generation.load_model")
    def test_empty_generation_fails_after_bounded_retries(self, mock_load, mock_generate, _mock_dedup):
        mock_load.return_value = (MagicMock(), MagicMock())
        with pytest.raises(InsufficientQuestionsError):
            generate_short_answer_questions("Photosynthesis converts light energy in plants.", num_questions=2)
        assert mock_generate.call_count == 3

    @patch("question_generation.deduplicate_questions", side_effect=lambda c, threshold=0.85: c)
    @patch(
        "question_generation.generate_candidates_for_chunk",
        return_value=["question: What is photosynthesis?"],
    )
    @patch("question_generation.load_model")
    def test_repeated_candidates_across_retries_return_insufficient(self, mock_load, mock_generate, _mock_dedup):
        mock_load.return_value = (MagicMock(), MagicMock())
        with pytest.raises(InsufficientQuestionsError):
            generate_short_answer_questions(
                "Photosynthesis converts light energy into chemical energy.",
                num_questions=2,
            )
        assert mock_generate.call_count == 3

    @patch("question_generation.deduplicate_questions", side_effect=lambda c, threshold=0.85: c)
    @patch(
        "question_generation.generate_candidates_for_chunk",
        return_value=["question: What is photosynthesis?"],
    )
    @patch("question_generation.load_model")
    def test_one_question_request_accepts_concise_valid_question(self, mock_load, _mock_generate, _mock_dedup):
        mock_load.return_value = (MagicMock(), MagicMock())

        result = generate_short_answer_questions(
            "Photosynthesis converts light energy into chemical energy.",
            num_questions=1,
        )

        assert [item["question"] for item in result] == ["What is photosynthesis?"]

    @patch("question_generation.deduplicate_questions", side_effect=lambda c, threshold=0.85: c)
    @patch("question_generation.generate_candidates_for_chunk")
    @patch("question_generation.load_model")
    def test_retries_add_diverse_candidates_without_returning_duplicates(self, mock_load, mock_generate, _mock_dedup):
        mock_load.return_value = (MagicMock(), MagicMock())
        mock_generate.side_effect = [
            ["question: What is photosynthesis?", "question: What is photosynthesis?"],
            ["question: Where does photosynthesis occur in plant cells?"],
        ]

        result = generate_short_answer_questions(
            "Photosynthesis occurs in plant cell chloroplasts and converts light energy.",
            num_questions=2,
        )

        questions = [item["question"] for item in result]
        assert len(questions) == 2
        assert len(set(questions)) == 2
        assert mock_generate.call_count == 2
        assert [call.kwargs["attempt"] for call in mock_generate.call_args_list] == [0, 1]
        assert all(call.kwargs["num_candidates"] >= 8 for call in mock_generate.call_args_list)


class TestModelSelection:
    def test_selected_model_folder_is_valid(self):
        assert is_valid_model_folder(MODEL_DIR)


class TestFlaskApi:
    def setup_method(self):
        self.client = app.test_client()

    def test_home_route(self):
        response = self.client.get("/")
        assert response.status_code == 200
        assert b"Question Generation API is running" in response.data

    @patch("api.generate_questions_with_text")
    def test_generate_endpoint_success(self, mock_generate):
        mock_generate.return_value = ("Photosynthesis is important.", [
            {
                "question": "What is photosynthesis?",
                "type": "short_answer",
                "topic": "Photosynthesis",
                "difficulty": "medium",
                "source_chunk": 1,
            },
            {
                "question": "Why is photosynthesis important?",
                "type": "short_answer",
                "topic": "Photosynthesis",
                "difficulty": "easy",
                "source_chunk": 1,
            },
        ])

        response = self.client.post(
            "/api/questions/generate",
            json={"text": "Photosynthesis is important.", "num_questions": 2},
        )

        assert response.status_code == 200
        data = response.get_json()
        assert data["success"] is True
        assert data["normalized_text"] == "Photosynthesis is important."
        assert data["requested_count"] == 2
        assert data["question_count"] == 2
        assert len(data["questions"]) == 2
        assert data["questions"][0]["type"] == "short_answer"

    def test_generate_endpoint_missing_text(self):
        response = self.client.post("/api/questions/generate", json={})
        assert response.status_code == 400
        data = response.get_json()
        assert data["success"] is False
        assert data["error"]
        assert data["errorAr"]

    def test_generate_endpoint_empty_text(self):
        response = self.client.post(
            "/api/questions/generate",
            json={"text": "   ", "num_questions": 3},
        )
        assert response.status_code == 422
        assert response.get_json()["success"] is False
        assert response.get_json()["errorAr"]

    def test_generate_endpoint_no_readable_text(self):
        response = self.client.post(
            "/api/questions/generate", json={"text": "\x00", "num_questions": 1}
        )
        assert response.status_code == 422
        assert response.get_json()["error"] == "No readable text was provided."
        assert response.get_json()["errorAr"]

    @patch("api.generate_questions_with_text")
    def test_generate_endpoint_rejects_partial_output(self, mock_generate):
        mock_generate.return_value = ("Source text", [{
            "question": "What is the source about?",
            "type": "short_answer",
        }])
        response = self.client.post(
            "/api/questions/generate",
            json={"text": "Source text", "num_questions": 3},
        )
        assert response.status_code == 422
        data = response.get_json()
        assert data["success"] is False
        assert data["error"]
        assert data["errorAr"]

    @patch(
        "api.generate_questions_with_text",
        side_effect=InsufficientQuestionsError("not enough"),
    )
    def test_generate_endpoint_empty_output_returns_422(self, mock_generate):
        response = self.client.post(
            "/api/questions/generate",
            json={"text": "Source text", "num_questions": 2},
        )
        assert response.status_code == 422
        assert response.get_json()["errorAr"]

    @patch("api.generate_questions_with_text", side_effect=FileNotFoundError("private model path"))
    def test_generate_endpoint_missing_weights_returns_503(self, mock_generate):
        response = self.client.post(
            "/api/questions/generate",
            json={"text": "Source text", "num_questions": 1},
        )

        assert response.status_code == 503
        data = response.get_json()
        assert data["success"] is False
        assert data["error"]
        assert data["errorAr"]
        assert "private model path" not in response.get_data(as_text=True)

    @patch("api.generate_questions_with_text")
    def test_generate_endpoint_malformed_model_output_returns_422(self, mock_generate):
        mock_generate.return_value = ("Source text", [{
            "question": None,
            "type": "short_answer",
        }])

        response = self.client.post(
            "/api/questions/generate",
            json={"text": "Source text", "num_questions": 1},
        )

        assert response.status_code == 422
        data = response.get_json()
        assert data == {
            "success": False,
            "error": "We could not create enough distinct questions from this content. Try fewer questions or a clearer study document.",
            "errorAr": "لم نتمكن من إنشاء أسئلة كافية ومختلفة من هذا المحتوى. جرّب عددًا أقل أو ملفًا تعليميًا أوضح.",
        }

    @patch("api.generate_questions_with_text", side_effect=RuntimeError("private internal detail"))
    def test_generate_endpoint_unexpected_exception_returns_safe_500(self, mock_generate):
        with patch.object(app.logger, "exception") as mock_log:
            response = self.client.post(
                "/api/questions/generate",
                json={"text": "Source text", "num_questions": 1},
            )

        assert response.status_code == 500
        data = response.get_json()
        assert data["success"] is False
        assert data["errorAr"]
        assert "private internal detail" not in response.get_data(as_text=True)
        mock_log.assert_called_once_with("Unexpected question generation failure")


# ---------------------------------------------------------------------------
# Integration tests (real local model + real file)
# ---------------------------------------------------------------------------


@run_model_integration
class TestRealModelIntegration:
    """
    Calls the real FLAN-T5 model (fine-tuned if present, else base).
    Prints questions so you can visually check quality.
    No API key needed.
    """

    def test_real_generate_from_sample_txt(self):
        assert SAMPLE_TXT.exists(), f"Missing sample file: {SAMPLE_TXT}"
        text = SAMPLE_TXT.read_text(encoding="utf-8")
        assert "Photosynthesis" in text

        print(f"\n{'=' * 60}")
        print("INTEGRATION TEST: real FLAN-T5 on sample.txt")
        print(f"Fine-tuned model folder exists: {MODEL_DIR.exists()}")
        print("=" * 60)

        questions = generate_short_answer_questions(text, num_questions=5)

        print(f"\nGenerated {len(questions)} question(s):")
        for i, q in enumerate(questions, start=1):
            print(f"\n{i}. {q.get('question')}")
            print(f"   Topic:      {q.get('topic')}")
            print(f"   Difficulty: {q.get('difficulty')}")
            print(f"   Chunk:      {q.get('source_chunk')}")
        print("=" * 60)

        # Soft assertions: pipeline should return a list (may be empty on base model)
        assert isinstance(questions, list)
        for q in questions:
            assert "question" in q
            assert q["type"] == "short_answer"
