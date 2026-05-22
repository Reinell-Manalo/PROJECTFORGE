import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from ml_engine import load_model, predict_careers

app = Flask(__name__)
CORS(app)

load_model()

CONVERSATION_STATES = {
    "greeting": "skills",
    "skills": "interests",
    "interests": "hobbies",
    "hobbies": "predict",
    "predict": "done",
    "done": "done",
}

BOT_MESSAGES = {
    "greeting": (
        "Hello! I'm CareerAI, your personal career advisor. "
        "I'll ask you a few questions about yourself to find the best career paths for you. "
        "Let's start — what are your top skills? "
        "(e.g. Python, Project Management, Graphic Design, Public Speaking)"
    ),
    "skills": (
        "Great skills! Now tell me about your interests — topics or fields that genuinely excite you. "
        "(e.g. Artificial Intelligence, Renewable Energy, Creative Writing, Entrepreneurship)"
    ),
    "interests": (
        "Excellent! One more question — what are your hobbies or things you enjoy doing in your free time? "
        "(e.g. Photography, Rock Climbing, Creative Writing, Chess)"
    ),
    "hobbies": (
        "Perfect, I have everything I need! Let me analyze your profile and find the best career matches for you..."
    ),
}

def parse_list_input(text: str) -> list:
    if not text:
        return []
    separators = [",", ";", "/", "\n", "|"]
    result = [text]
    for sep in separators:
        new_result = []
        for item in result:
            new_result.extend(item.split(sep))
        result = new_result
    cleaned = []
    for item in result:
        item = item.strip().strip("-").strip("•").strip()
        if item and len(item) > 1:
            cleaned.append(item)
    return cleaned[:15]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}

    state = data.get("state", "greeting")
    user_message = data.get("message", "").strip()
    collected = data.get("collected", {
        "skills": [],
        "interests": [],
        "hobbies": [],
    })

    if state == "greeting":
        return jsonify({
            "response": BOT_MESSAGES["greeting"],
            "state": "skills",
            "collected": collected,
            "predictions": None,
        })

    if state == "skills":
        if user_message:
            collected["skills"] = parse_list_input(user_message)
        return jsonify({
            "response": BOT_MESSAGES["skills"],
            "state": "interests",
            "collected": collected,
            "predictions": None,
        })

    if state == "interests":
        if user_message:
            collected["interests"] = parse_list_input(user_message)
        return jsonify({
            "response": BOT_MESSAGES["interests"],
            "state": "hobbies",
            "collected": collected,
            "predictions": None,
        })

    if state == "hobbies":
        if user_message:
            collected["hobbies"] = parse_list_input(user_message)

        predictions = predict_careers(
            skills=collected.get("skills", []),
            interests=collected.get("interests", []),
            hobbies=collected.get("hobbies", []),
            top_n=5,
        )

        summary_lines = []
        for i, p in enumerate(predictions[:3], 1):
            summary_lines.append(f"{i}. {p['career']} ({p['match_percentage']}% match)")

        summary = "\n".join(summary_lines)
        response_text = (
            f"Based on your profile, here are your top career recommendations:\n\n"
            f"{summary}\n\n"
            "Scroll down to see the full results with detailed match percentages. "
            "Would you like to start over with a new profile?"
        )

        return jsonify({
            "response": response_text,
            "state": "done",
            "collected": collected,
            "predictions": predictions,
        })

    if state == "done":
        if any(kw in user_message.lower() for kw in ["start", "again", "new", "restart", "yes", "reset"]):
            return jsonify({
                "response": BOT_MESSAGES["greeting"],
                "state": "skills",
                "collected": {"skills": [], "interests": [], "hobbies": []},
                "predictions": None,
            })
        return jsonify({
            "response": (
                "Your career recommendations are shown above! "
                "Type 'start over' if you'd like to try with a different profile."
            ),
            "state": "done",
            "collected": collected,
            "predictions": None,
        })

    return jsonify({
        "response": BOT_MESSAGES["greeting"],
        "state": "skills",
        "collected": {"skills": [], "interests": [], "hobbies": []},
        "predictions": None,
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True) or {}
    skills = data.get("skills", [])
    interests = data.get("interests", [])
    hobbies = data.get("hobbies", [])

    if isinstance(skills, str):
        skills = parse_list_input(skills)
    if isinstance(interests, str):
        interests = parse_list_input(interests)
    if isinstance(hobbies, str):
        hobbies = parse_list_input(hobbies)

    predictions = predict_careers(
        skills=skills,
        interests=interests,
        hobbies=hobbies,
        top_n=5,
    )

    return jsonify({"predictions": predictions})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=False)
