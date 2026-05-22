import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from ml_engine import load_model, predict_careers, get_career_context
import ollama_engine as llm

app = Flask(__name__)
CORS(app)

load_model()

# ── Fallback templates (used when Ollama is not running) ─────────────────────

GREETING_FALLBACK = (
    "Hello! I'm CareerAI, your personal career advisor. "
    "I'll help you discover the best career paths based on your unique profile. "
    "Let's start — what are your top skills? "
    "(e.g. Python, Project Management, Graphic Design, Public Speaking)"
)


def format_list(items: list) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def fallback_skills(skills):
    if not skills:
        return "Got it! Now tell me about your interests — topics or fields that excite you. (e.g. AI, Renewable Energy, Creative Writing)"
    return (f"Nice! {format_list(skills)} {'are' if len(skills) > 1 else 'is a'} great "
            f"{'skills' if len(skills) > 1 else 'skill'}. "
            "Now tell me about your interests — what topics genuinely excite you? "
            "(e.g. Artificial Intelligence, Renewable Energy, Entrepreneurship)")


def fallback_interests(interests):
    if not interests:
        return "Understood! Last question — what are your hobbies or things you enjoy in your free time? (e.g. Photography, Chess, Rock Climbing)"
    return (f"Interesting! A passion for {format_list(interests)} tells me a lot. "
            "Last question — what are your hobbies or things you enjoy in your free time? "
            "(e.g. Photography, Chess, Rock Climbing, Creative Writing)")


def fallback_hobbies(hobbies):
    if not hobbies:
        return "Perfect, let me analyze your profile now..."
    return (f"Love it — {format_list(hobbies)} outside of work really shapes who you are. "
            "Let me now analyze your full profile...")


def fallback_results(predictions, collected):
    all_items = collected.get("skills", []) + collected.get("interests", []) + collected.get("hobbies", [])
    note = f"Based on your background in {format_list(all_items[:4])}, " if all_items else "Based on your profile, "
    lines = []
    for i, p in enumerate(predictions[:3], 1):
        cs = p.get("common_skills", [])[:3]
        lines.append(f"{i}. {p['career']} ({p['match_percentage']}% match)"
                     + (f" — common skills: {', '.join(cs)}" if cs else ""))
    top = predictions[0]
    top_skills = top.get("common_skills", [])[:3]
    insight = (f"\n\nProfessionals in {top['career']} typically have skills in "
               f"{format_list(top_skills)} according to our dataset." if top_skills else "")
    return (f"{note}here are your top career matches:\n\n" +
            "\n".join(lines) + insight +
            "\n\nFull results are shown on the right. Type 'start over' to try again.")


# ── Helper ────────────────────────────────────────────────────────────────────

def parse_list_input(text: str) -> list:
    if not text:
        return []
    result = [text]
    for sep in [",", ";", "/", "\n", "|"]:
        result = [part for item in result for part in item.split(sep)]
    return [i.strip().strip("-•").strip() for i in result if i.strip() and len(i.strip()) > 1][:15]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    ollama_ok = llm.is_available()
    return jsonify({"status": "ok", "ollama": ollama_ok, "model": llm.OLLAMA_MODEL})


@app.route("/career-info", methods=["POST"])
def career_info():
    data = request.get_json(force=True, silent=True) or {}
    career = data.get("career", "").strip()
    if not career:
        return jsonify({"error": "career name required"}), 400
    ctx = get_career_context(career, top_n=6)
    return jsonify({"career": career, **ctx})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}

    state = data.get("state", "greeting")
    user_message = data.get("message", "").strip()
    session_id = data.get("sessionId", "default")
    collected = data.get("collected", {"skills": [], "interests": [], "hobbies": []})

    use_llm = llm.is_available()

    # ── GREETING ──────────────────────────────────────────────────────────────
    if state == "greeting":
        llm.clear_history(session_id)
        response = (llm.greet(session_id) if use_llm else None) or GREETING_FALLBACK
        llm.add_to_history(session_id, "assistant", response)
        return jsonify({"response": response, "state": "skills", "collected": collected, "predictions": None})

    # ── SKILLS ────────────────────────────────────────────────────────────────
    if state == "skills":
        if user_message:
            collected["skills"] = parse_list_input(user_message)
        llm.add_to_history(session_id, "user", user_message)
        response = (llm.respond_to_skills(session_id, user_message, collected["skills"]) if use_llm else None) \
                   or fallback_skills(collected["skills"])
        llm.add_to_history(session_id, "assistant", response)
        return jsonify({"response": response, "state": "interests", "collected": collected, "predictions": None})

    # ── INTERESTS ─────────────────────────────────────────────────────────────
    if state == "interests":
        if user_message:
            collected["interests"] = parse_list_input(user_message)
        llm.add_to_history(session_id, "user", user_message)
        response = (llm.respond_to_interests(session_id, user_message, collected["interests"], collected.get("skills", [])) if use_llm else None) \
                   or fallback_interests(collected["interests"])
        llm.add_to_history(session_id, "assistant", response)
        return jsonify({"response": response, "state": "hobbies", "collected": collected, "predictions": None})

    # ── HOBBIES ───────────────────────────────────────────────────────────────
    if state == "hobbies":
        if user_message:
            collected["hobbies"] = parse_list_input(user_message)
        llm.add_to_history(session_id, "user", user_message)

        # Acknowledge hobbies first
        ack = (llm.respond_to_hobbies(session_id, user_message, collected["hobbies"]) if use_llm else None) \
              or fallback_hobbies(collected["hobbies"])
        llm.add_to_history(session_id, "assistant", ack)

        # Run ML prediction and store for follow-up questions
        predictions = predict_careers(
            skills=collected.get("skills", []),
            interests=collected.get("interests", []),
            hobbies=collected.get("hobbies", []),
            top_n=5,
        )
        llm.store_predictions(session_id, predictions)

        # Generate results response
        result_response = (llm.respond_with_results(session_id, predictions, collected) if use_llm else None) \
                          or fallback_results(predictions, collected)
        llm.add_to_history(session_id, "assistant", result_response)

        # Send both messages joined
        full_response = f"{ack}\n\n{result_response}"

        return jsonify({"response": full_response, "state": "done", "collected": collected, "predictions": predictions})

    # ── DONE (follow-up questions) ────────────────────────────────────────────
    if state == "done":
        msg_lower = user_message.lower()
        if any(kw in msg_lower for kw in ["start", "again", "new", "restart", "reset"]):
            llm.clear_history(session_id)
            response = GREETING_FALLBACK
            llm.add_to_history(session_id, "assistant", response)
            return jsonify({
                "response": response,
                "state": "skills",
                "collected": {"skills": [], "interests": [], "hobbies": []},
                "predictions": None,
            })

        # Answer follow-up questions using the LLM with career context
        predictions = llm.get_stored_predictions(session_id)
        llm.add_to_history(session_id, "user", user_message)
        response = (llm.respond_to_followup(session_id, user_message, collected, predictions) if use_llm else None) \
                   or ("Your career recommendations are shown on the right. "
                       "Type 'start over' to explore a different profile.")
        llm.add_to_history(session_id, "assistant", response)
        return jsonify({"response": response, "state": "done", "collected": collected, "predictions": None})

    # Fallback
    llm.clear_history(session_id)
    return jsonify({"response": GREETING_FALLBACK, "state": "skills",
                    "collected": {"skills": [], "interests": [], "hobbies": []}, "predictions": None})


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
    predictions = predict_careers(skills=skills, interests=interests, hobbies=hobbies, top_n=5)
    return jsonify({"predictions": predictions})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=False)
