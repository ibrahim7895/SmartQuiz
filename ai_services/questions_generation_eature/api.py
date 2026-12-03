"""
Simple Flask API for short-answer question generation.

Routes stay thin: receive JSON -> normalize and generate -> return JSON.
All ML logic lives in question_generation.py.
"""

from flask import Flask, jsonify, request

from question_generation import (
    EmptyQuestionTextError,
    InsufficientQuestionsError,
    generate_questions_with_text,
)

app = Flask(__name__)

ERROR_AR = {
    "expected_json": "يجب إرسال طلب JSON صالح.",
    "missing_text": "النص مطلوب ولا يمكن أن يكون فارغًا.",
    "invalid_count": "يجب أن يكون عدد الأسئلة رقمًا صحيحًا بين 1 و10.",
    "no_text": "لم يتم العثور على نص صالح للقراءة.",
    "insufficient": "لم نتمكن من إنشاء أسئلة كافية ومختلفة من هذا المحتوى. جرّب عددًا أقل أو ملفًا تعليميًا أوضح.",
    "unavailable": "نموذج إنشاء الأسئلة غير متاح حاليًا.",
    "internal": "حدث خطأ داخلي غير متوقع أثناء إنشاء الأسئلة.",
}


class InvalidModelOutputError(ValueError):
    """Raised when generated questions do not match the public API contract."""


def error_response(error, error_ar, status):
    return jsonify({"success": False, "error": error, "errorAr": error_ar}), status


def serialize_questions(questions, requested_count):
    """Return JSON-safe short-answer questions or reject invalid model output."""
    if not isinstance(questions, list) or len(questions) != requested_count:
        raise InvalidModelOutputError

    serialized = []
    for item in questions:
        if not isinstance(item, dict):
            raise InvalidModelOutputError
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise InvalidModelOutputError
        if item.get("type") != "short_answer":
            raise InvalidModelOutputError

        result = {"question": question.strip(), "type": "short_answer"}
        for field in ("topic", "difficulty", "expected_answer", "correctAnswer"):
            value = item.get(field)
            if isinstance(value, str) and value.strip():
                result[field] = value.strip()
        source_chunk = item.get("source_chunk")
        if isinstance(source_chunk, int) and not isinstance(source_chunk, bool):
            result["source_chunk"] = source_chunk
        serialized.append(result)
    return serialized


@app.route("/", methods=["GET"])
def home():
    """Health check / simple status message."""
    return jsonify({"status": "Question Generation API is running."})


@app.route("/api/questions/generate", methods=["POST"])
def generate_questions():
    """
    POST /api/questions/generate
    Input JSON:  {"text": "...", "num_questions": 10}
    Output JSON: {"success": true, "normalized_text": "...", "questions": [...]}
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data:
        return error_response("Expected JSON body.", ERROR_AR["expected_json"], 400)

    text = data.get("text", "")
    if not isinstance(text, str):
        return error_response("Missing or empty 'text' field.", ERROR_AR["missing_text"], 400)
    if not text.strip():
        return error_response("No readable text was provided.", ERROR_AR["no_text"], 422)

    num_questions = data.get("num_questions", 10)
    try:
        num_questions = int(num_questions)
    except (TypeError, ValueError):
        return error_response("'num_questions' must be an integer.", ERROR_AR["invalid_count"], 400)

    if num_questions < 1 or num_questions > 10:
        return error_response("'num_questions' must be between 1 and 10.", ERROR_AR["invalid_count"], 400)

    try:
        normalized_text, questions = generate_questions_with_text(
            text=text,
            num_questions=num_questions,
        )
        if not isinstance(normalized_text, str) or not normalized_text.strip():
            raise InvalidModelOutputError
        safe_questions = serialize_questions(questions, num_questions)
        return jsonify({
            "success": True,
            "normalized_text": normalized_text,
            "requested_count": num_questions,
            "question_count": len(safe_questions),
            "questions": safe_questions,
        })
    except EmptyQuestionTextError:
        return error_response("No readable text was provided.", ERROR_AR["no_text"], 422)
    except (InsufficientQuestionsError, InvalidModelOutputError):
        return error_response(
            "We could not create enough distinct questions from this content. Try fewer questions or a clearer study document.",
            ERROR_AR["insufficient"],
            422,
        )
    except (FileNotFoundError, OSError):
        return error_response(
            "Trained question-generation model weights are required.",
            ERROR_AR["unavailable"],
            503,
        )
    except Exception:
        app.logger.exception("Unexpected question generation failure")
        return error_response(
            "Question generation failed because of an unexpected internal error.",
            ERROR_AR["internal"],
            500,
        )


if __name__ == "__main__":
    # Run locally for development / manual testing
    # Using port 5001 to avoid conflicts with other local services
    print("🚀 Starting Question Generation API on http://0.0.0.0:5001")
    app.run(host="0.0.0.0", port=5001, debug=False)
