import requests
import os
from collections import defaultdict

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

# In-memory conversation history per session (role/content pairs)
_histories: dict = defaultdict(list)
# Store predictions per session so follow-up questions can reference them
_predictions: dict = {}

PERSONA = (
    "You are PROJECT FORGE, a sharp and insightful career intelligence engine. "
    "You help users discover ideal career paths by learning about their skills, interests, and hobbies. "
    "Rules: respond in 1-3 natural sentences only, no bullet points, no markdown, no asterisks. "
    "Always mention specific things the user said — never give a generic reply."
)


def is_available() -> bool:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def _call(messages: list, max_tokens: int = 250) -> str | None:
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.75, "num_predict": max_tokens},
            },
            timeout=45,
        )
        if resp.status_code == 200:
            return resp.json().get("message", {}).get("content", "").strip()
    except Exception as e:
        print(f"[Ollama] Error: {e}")
    return None


def add_to_history(session_id: str, role: str, content: str):
    _histories[session_id].append({"role": role, "content": content})
    # Keep last 10 turns to limit context size
    if len(_histories[session_id]) > 20:
        _histories[session_id] = _histories[session_id][-20:]


def clear_history(session_id: str):
    _histories.pop(session_id, None)
    _predictions.pop(session_id, None)


def store_predictions(session_id: str, predictions: list):
    _predictions[session_id] = predictions


def get_stored_predictions(session_id: str) -> list:
    return _predictions.get(session_id, [])


def get_history(session_id: str) -> list:
    return list(_histories.get(session_id, []))


def greet(session_id: str) -> str | None:
    system = (
        f"{PERSONA} "
        "This is the very start of the conversation. "
        "Greet the user warmly as PROJECT FORGE and ask for their top skills. "
        "Give 3-4 skill examples like: Python, Project Management, Graphic Design, Public Speaking."
    )
    return _call([{"role": "system", "content": system}])


def respond_to_skills(session_id: str, user_message: str, skills: list) -> str | None:
    skills_str = ", ".join(skills) if skills else user_message
    system = (
        f"{PERSONA} "
        f"The user just shared their skills: {skills_str}. "
        "Acknowledge 1-2 of their specific skills by name, say something genuine about them, "
        "then naturally ask about their professional interests — topics or fields that excite them. "
        "Give examples like: Artificial Intelligence, Renewable Energy, Creative Writing, Entrepreneurship."
    )
    history = get_history(session_id)
    msgs = [{"role": "system", "content": system}] + history[-4:] + [{"role": "user", "content": user_message}]
    return _call(msgs)


def respond_to_interests(session_id: str, user_message: str, interests: list, skills: list) -> str | None:
    interests_str = ", ".join(interests) if interests else user_message
    skills_str = ", ".join(skills[:3]) if skills else "various"
    system = (
        f"{PERSONA} "
        f"The user has skills in {skills_str} and just shared their interests: {interests_str}. "
        "Comment on how their interests connect with their skills, then ask about their hobbies — "
        "things they enjoy in their free time. Give examples like: Photography, Chess, Cooking, Rock Climbing."
    )
    history = get_history(session_id)
    msgs = [{"role": "system", "content": system}] + history[-4:] + [{"role": "user", "content": user_message}]
    return _call(msgs)


def respond_to_hobbies(session_id: str, user_message: str, hobbies: list) -> str | None:
    hobbies_str = ", ".join(hobbies) if hobbies else user_message
    system = (
        f"{PERSONA} "
        f"The user just shared their hobbies: {hobbies_str}. "
        "Briefly acknowledge their hobbies with a genuine comment, "
        "then tell them you now have everything needed to find their best career matches "
        "and that you're analyzing their profile now."
    )
    history = get_history(session_id)
    msgs = [{"role": "system", "content": system}] + history[-4:] + [{"role": "user", "content": user_message}]
    return _call(msgs)


def respond_with_results(session_id: str, predictions: list, collected: dict) -> str | None:
    skills = ", ".join(collected.get("skills", [])[:4]) or "your skills"
    interests = ", ".join(collected.get("interests", [])[:3]) or "your interests"
    hobbies = ", ".join(collected.get("hobbies", [])[:2]) or "your hobbies"

    top3 = predictions[:3]
    careers_str = ", ".join(
        f"{p['career']} ({p['match_percentage']}% match)" for p in top3
    )
    common_skills = top3[0].get("common_skills", [])[:3] if top3 else []
    common_skills_str = ", ".join(common_skills) if common_skills else ""

    system = (
        f"{PERSONA} "
        f"You've analyzed the user's profile: skills in {skills}, interests in {interests}, hobbies in {hobbies}. "
        f"The top career matches from the dataset of 1,000 profiles are: {careers_str}. "
        + (f"Professionals in the top match typically have skills in {common_skills_str}. " if common_skills_str else "")
        + "Write a 2-3 sentence response that: presents the top 3 careers enthusiastically, "
        "explains why they're a good fit based on the user's specific profile, "
        "and tells them to view the detailed results panel on the right. "
        "Do not use bullet points or numbered lists."
    )
    return _call([{"role": "system", "content": system}], max_tokens=300)


def respond_to_followup(session_id: str, user_message: str, collected: dict, predictions: list) -> str | None:
    skills = ", ".join(collected.get("skills", [])[:4]) or "various"
    top_career = predictions[0]["career"] if predictions else "your top match"
    careers_str = ", ".join(p["career"] for p in predictions[:3])
    common_skills = predictions[0].get("common_skills", [])[:4] if predictions else []
    common_interests = predictions[0].get("common_interests", [])[:3] if predictions else []

    system = (
        f"{PERSONA} "
        f"The user has completed their career analysis. Their skills: {skills}. "
        f"Their top career matches from our 1,000-profile dataset: {careers_str}. "
        f"The top match '{top_career}' commonly involves skills: {', '.join(common_skills)}. "
        f"Common interests in that field: {', '.join(common_interests)}. "
        "Answer the user's follow-up question conversationally using this career data. "
        "If they ask to start over, encourage them to click 'New Chat'."
    )
    history = get_history(session_id)
    msgs = [{"role": "system", "content": system}] + history[-6:] + [{"role": "user", "content": user_message}]
    return _call(msgs, max_tokens=300)
