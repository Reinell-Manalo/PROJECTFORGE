import os
import re
from flask import Flask, request, jsonify
from flask_cors import CORS
from ml_engine import (
    load_model, predict_careers as tfidf_predict,
    get_career_context, get_all_careers,
    expand_keywords, get_keyword_relations,
    append_profiles,
)
import ollama_engine as llm
import gpt2_engine as gpt2
import career_discovery_engine as discovery
from career_discovery_engine import generate_career_profile
import threading

app = Flask(__name__)
CORS(app)

load_model()


# ── Ensemble: TF-IDF + GPT-2 ──────────────────────────────────────────────────

def predict_careers(skills: list, interests: list, hobbies: list, top_n: int = 5) -> list:
    """
    Ensemble predictor: combines TF-IDF cosine similarity with fine-tuned GPT-2.
    When GPT-2 is available, careers that appear in both models are ranked higher.
    Falls back to TF-IDF alone when GPT-2 model has not been trained yet.
    """
    tfidf_results = tfidf_predict(skills=skills, interests=interests, hobbies=hobbies, top_n=top_n * 2)

    gpt2_results = []
    if gpt2.is_available():
        gpt2_results = gpt2.predict_careers(skills=skills, interests=interests, hobbies=hobbies, top_n=top_n * 2)

    if not gpt2_results:
        return tfidf_results[:top_n]

    # Build score maps
    from collections import defaultdict
    scores: dict[str, float] = defaultdict(float)

    max_tfidf = tfidf_results[0]["match_percentage"] if tfidf_results else 1
    for rank, r in enumerate(tfidf_results):
        # Normalise TF-IDF score and weight by rank
        norm = r["match_percentage"] / max_tfidf
        scores[r["career"]] += 0.6 * norm

    max_gpt2 = gpt2_results[0]["match_percentage"] if gpt2_results else 1
    for rank, r in enumerate(gpt2_results):
        norm = r["match_percentage"] / max_gpt2
        scores[r["career"]] += 0.4 * norm

    # Build result list using TF-IDF metadata for context
    tfidf_map = {r["career"]: r for r in tfidf_results}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

    max_score = ranked[0][1] if ranked else 1
    results = []
    for career, score in ranked:
        base = tfidf_map.get(career, {})
        pct  = min(99, int((score / max_score) * 90) + 10)
        results.append({
            "career":           career,
            "match_percentage": pct,
            "profile_count":    base.get("profile_count", 0),
            "common_skills":    base.get("common_skills", []),
            "common_interests": base.get("common_interests", []),
            "source":           "ensemble",
        })
    return results

# ── Fallback templates (used when Ollama is not running) ─────────────────────

GREETING_FALLBACK = (
    "Hello! I'm **PROJECT FORGE** — your Future Occupation & Role Guidance Engine. "
    "I can help you in two ways:\n\n"
    "**A)** Discover which careers best match your skills, interests, and hobbies\n"
    "**B)** Find out what skills and traits are typically needed for a specific career you have in mind\n\n"
    "Which would you prefer? (Type **A** or **B**, or just tell me which career you're aiming for!)"
)

SKILLS_PROMPT = (
    "Great! Let's build your profile. What are your top skills? "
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
    for sep in [",", ";", "/", "\n", "|", " and "]:
        result = [part for item in result for part in item.split(sep)]
    return [i.strip().strip("-•").strip() for i in result if i.strip()][:15]


_SOCIAL_WORDS = {
    "hi", "hello", "hey", "hiya", "howdy", "greetings", "sup", "yo",
    "thanks", "thank", "thankyou", "ty", "thx",
    "ok", "okay", "k", "kk", "alright", "alrighty",
    "sure", "yep", "yeah", "yes", "yup", "yea",
    "nope", "no", "nah",
    "great", "cool", "nice", "awesome", "wow", "amazing", "fantastic",
    "lol", "haha", "hehe", "lmao", "rofl",
    "bye", "goodbye", "cya", "later",
    "good morning", "good afternoon", "good evening", "good night",
    "sounds good", "got it", "understood", "i see",
    "interesting", "oh", "ah", "uh", "hmm", "hm",
    "what", "okay thanks", "ok thanks", "oops", "sorry", "excuse me",
}

_SOCIAL_RESPONSES = {
    "skills": [
        "Hey, great to meet you! I'm CareerAI — I match your profile against 1,000 real career profiles. To get started, what are your top skills? For example: Python, Project Management, or Graphic Design.",
        "Hello! I'm here to help you find your ideal career path. First up — what skills do you have? Feel free to list them: e.g. Data Analysis, Leadership, or UX Design.",
        "Hi there! Let's discover your best career matches. Could you share your skills? For example: Python, Marketing, Public Speaking, or Software Engineering.",
    ],
    "interests": [
        "Got your skills — now let's talk about what you love! What topics or fields genuinely excite you? For example: Artificial Intelligence, Renewable Energy, or Creative Writing.",
        "Thanks! Now I'd love to know what makes you tick. What are your interests or passions? For example: AI, Entrepreneurship, Healthcare, or Design.",
        "Appreciated! One more area — what topics genuinely interest you? For example: Technology, Finance, Science, or the Arts.",
    ],
    "hobbies": [
        "Almost there! What do you enjoy doing in your free time? For example: Photography, Chess, Rock Climbing, or Gaming.",
        "We're nearly done! What are your hobbies? For example: Reading, Music, Travel, or Cooking.",
        "Just one more thing — what hobbies or activities do you enjoy outside of work? For example: Photography, Chess, or Coding.",
    ],
}

# Known single-word skill tokens (multi-word phrases always pass automatically)
_SKILL_TOKENS = {
    "python", "java", "javascript", "typescript", "sql", "html", "css",
    "react", "node", "django", "flask", "ruby", "swift", "kotlin", "go",
    "rust", "matlab", "scala", "php", "bash", "git", "docker", "kubernetes",
    "aws", "azure", "gcp", "linux", "excel", "tableau", "powerbi",
    "tensorflow", "pytorch", "hadoop", "spark", "r",
    "communication", "leadership", "management", "negotiation",
    "presentation", "research", "writing", "editing", "teaching",
    "coaching", "analysis", "planning", "budgeting", "marketing",
    "sales", "accounting", "finance", "recruiting", "networking",
    "troubleshooting", "design", "illustration", "photography",
    "videography", "animation", "drawing", "painting", "music",
    "facilitation", "mentoring", "strategy", "consulting",
}

_QUESTION_STARTERS = (
    "i'd like", "i would like", "i want to", "i want a", "i need",
    "can you", "could you", "would you", "should i", "will you",
    "what ", "how ", "why ", "when ", "where ", "who ", "which ",
    "tell me", "show me", "help me", "give me", "find me",
    "please ", "do you", "are you", "is it", "i don't know",
    "i'm not sure", "i have no", "not sure", "i'm unsure",
    "predict", "predict my", "my future", "my career", "find my",
)


def is_social(text: str) -> bool:
    """Return True when the message is a greeting, acknowledgement, or social filler.
    Note: does NOT blanket-block short inputs — 'Go', 'AI', 'R' are valid terms.
    """
    t = text.lower().strip().rstrip("!.,?").strip()
    return t in _SOCIAL_WORDS


def is_off_topic(text: str, parsed: list) -> bool:
    """Return True when the user typed a question/statement instead of list items."""
    if not text:
        return False
    if is_social(text):
        return True
    t = text.lower().strip()
    if any(t.startswith(s) for s in _QUESTION_STARTERS):
        return True
    if parsed and max(len(item.split()) for item in parsed) > 6:
        return True
    return False


def social_response(state: str) -> str:
    """Warm, conversational reply for greetings/social inputs that redirects to the question."""
    import random
    options = _SOCIAL_RESPONSES.get(state, [
        "Nice to chat! Let's keep going — I need a bit more info to find your best career matches."
    ])
    return random.choice(options)


_INTEREST_TOKENS = {
    "ai", "tech", "technology", "science", "finance", "medicine", "healthcare",
    "law", "education", "environment", "sustainability", "energy", "space",
    "art", "design", "music", "sports", "gaming", "travel", "fashion",
    "food", "cooking", "business", "entrepreneurship", "economics",
    "psychology", "philosophy", "history", "politics", "religion",
    "astronomy", "biology", "chemistry", "physics", "mathematics", "maths",
    "literature", "writing", "journalism", "media", "film", "animation",
    "architecture", "engineering", "robotics", "blockchain", "crypto",
    "cybersecurity", "research", "data", "analytics", "marketing", "sales",
}

_HOBBY_TOKENS = {
    "chess", "gaming", "cooking", "reading", "writing", "painting",
    "photography", "running", "cycling", "yoga", "meditation", "hiking",
    "climbing", "swimming", "dancing", "singing", "drawing", "sculpting",
    "knitting", "sewing", "gardening", "fishing", "hunting", "camping",
    "traveling", "travel", "surfing", "skateboarding", "boxing", "wrestling",
    "football", "basketball", "baseball", "tennis", "golf", "cricket",
    "badminton", "volleyball", "coding", "programming", "blogging",
    "podcasting", "vlogging", "streaming", "baking", "brewing", "woodworking",
    "crafting", "collecting", "origami", "calligraphy", "archery", "fencing",
}


def _has_real_items(parsed: list, token_set: set) -> bool:
    """Generic check: at least one item is multi-word OR in the given token set."""
    for item in parsed:
        words = item.lower().strip().split()
        if len(words) > 1:
            return True
        if words and words[0] in token_set:
            return True
    return False


def has_real_skills(parsed: list) -> bool:
    """Return True if at least one parsed item looks like a real skill."""
    return _has_real_items(parsed, _SKILL_TOKENS)


def has_real_interests(parsed: list) -> bool:
    """Return True if at least one parsed item looks like a real interest."""
    return _has_real_items(parsed, _INTEREST_TOKENS)


def has_real_hobbies(parsed: list) -> bool:
    """Return True if at least one parsed item looks like a real hobby."""
    return _has_real_items(parsed, _HOBBY_TOKENS)


_CAREER_LIST_TRIGGERS = (
    "what careers", "what career", "which careers", "which career",
    "available careers", "career options", "career paths", "career list",
    "all careers", "list careers", "list of careers", "show careers",
    "recommended careers", "recommend careers", "suggest careers",
    "any careers", "what jobs", "job options", "job paths", "all jobs",
    "what can i be", "what can i become", "what fields", "career suggestions",
)


def is_asking_about_careers(msg: str) -> bool:
    """Return True when the user is asking to see available career options."""
    ml = msg.lower()
    return any(t in ml for t in _CAREER_LIST_TRIGGERS)


# ── Career intent detection ───────────────────────────────────────────────────

_CAREER_INTENT_RE = re.compile(
    r"(?:"
    r"i(?:'d| would)?(?:\s+really)?\s+(?:like|want|hope|plan|love)\s+to\s+(?:be(?:come)?|work as|get into|pursue)|"
    r"i(?:'m| am)\s+(?:interested in (?:being|becoming)|aspiring to be(?:come)?)|"
    r"my\s+(?:goal|dream|aspiration)(?:\s+is)?\s+(?:to be(?:come)?|to work as)|"
    r"i\s+aspire\s+to\s+be(?:come)?|"
    r"i(?:'d| would)\s+love\s+to\s+be(?:come)?"
    r")"
    r"(?:\s+a(?:n)?)?\s+(.+?)(?:\s*$|[.,!?])",
    re.IGNORECASE,
)


def extract_desired_career(msg: str) -> str | None:
    """Return the best-matching CSV career if the user expresses a career intent."""
    m = _CAREER_INTENT_RE.search(msg)
    if not m:
        return None
    candidate = m.group(1).strip().lower()
    if not candidate or len(candidate) < 2:
        return None
    careers = get_all_careers()
    candidate_words = {w for w in candidate.split() if len(w) > 2}
    best, best_score = None, 0
    for career in careers:
        career_words = {w.lower() for w in career.split() if len(w) > 2}
        overlap = len(candidate_words & career_words)
        if overlap > best_score:
            best_score, best = overlap, career
    if best_score > 0:
        return best
    for career in careers:
        if any(w in career.lower() for w in candidate.split() if len(w) > 3):
            return career
    return None


def format_career_traits(career: str) -> str:
    """Format get_career_context() output into a readable trait summary."""
    ctx = get_career_context(career, top_n=5)
    lines = [f"Here's what our dataset shows for **{career}** professionals:\n"]
    if ctx["skills"]:
        lines.append(f"- **Skills:** {', '.join(ctx['skills'])}")
    if ctx["interests"]:
        lines.append(f"- **Interests:** {', '.join(ctx['interests'])}")
    if ctx["hobbies"]:
        lines.append(f"- **Hobbies:** {', '.join(ctx['hobbies'])}")
    lines.append(f"\n_(Based on {ctx['total_profiles']} matching profiles in our dataset)_")
    return "\n".join(lines)


def career_choice_prompt(career: str) -> str:
    """Ask the user whether they want traits or career discovery for a detected career."""
    return (
        f"It sounds like you're aiming to become a **{career}**! Would you like me to:\n\n"
        f"**A)** Show what skills and traits are typically needed to become a {career} (from our dataset)\n"
        f"**B)** Continue discovering which careers best match your overall profile\n\n"
        f"(Either way, I'll keep building your career profile!)"
    )


def career_list_response(state: str, predictions: list | None = None) -> str:
    """Build a response listing all careers from the dataset."""
    careers = get_all_careers()
    career_str = ", ".join(careers)
    count = len(careers)
    if state == "done" and predictions:
        top = predictions[0]["career"] if predictions else "your top match"
        pct = predictions[0]["match_percentage"] if predictions else 0
        return (
            f"Our database covers {count} career paths:\n\n"
            f"{career_str}.\n\n"
            f"Based on your profile, **{top}** is your best fit at {pct}% match. "
            "Want to know more about any of these careers? Just ask!"
        )
    steps_left = {"skills": "your skills, interests, and hobbies",
                  "interests": "your interests and hobbies",
                  "hobbies": "your hobbies"}.get(state, "a few more details")
    return (
        f"Great question! Our database covers {count} career paths:\n\n"
        f"{career_str}.\n\n"
        f"Share {steps_left} and I'll show you exactly which ones match your profile best!"
    )


def clarify_response(state: str, user_message: str) -> str:
    """A concise, friendly redirect when the user typed a question instead of list items."""
    labels = {"skills": ("skills", "Python, Data Analysis, or Project Management"),
               "interests": ("interests", "Artificial Intelligence, Renewable Energy, or Creative Writing"),
               "hobbies": ("hobbies", "Photography, Chess, or Rock Climbing")}
    label, example = labels.get(state, ("details", "anything relevant"))
    msg_lower = user_message.lower()
    if "career" in msg_lower or "future" in msg_lower or "predict" in msg_lower:
        return (
            f"I'd love to predict your career! To do that accurately, I first need to learn "
            f"a bit about you. Could you share your {label}? "
            f"For example: {example}."
        )
    return (
        f"I want to make sure I give you the most accurate career matches! "
        f"Could you share your {label}? Just list them — for example: {example}."
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    ollama_ok = llm.is_available()
    return jsonify({
        "status": "ok",
        "ollama": ollama_ok,
        "model": llm.OLLAMA_MODEL,
        "gpt2": gpt2.status(),
    })


@app.route("/gpt2-status", methods=["GET"])
def gpt2_status():
    """Check GPT-2 training status and model readiness."""
    import json
    s = gpt2.status()

    # Read training metadata if available
    meta_path = os.path.join(os.path.dirname(__file__), "artifacts/flask-backend/gpt2_model/training_metadata.json")
    alt_meta  = os.path.join(os.path.dirname(__file__), "gpt2_model/training_metadata.json")
    metadata  = {}
    for p in [meta_path, alt_meta]:
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    metadata = json.load(f)
            except Exception:
                pass
            break

    # Check if training is still running
    log_path    = os.path.join(os.path.dirname(__file__), "gpt2_training.log")
    log_snippet = ""
    if os.path.isfile(log_path):
        with open(log_path, "r") as f:
            lines = f.readlines()
        log_snippet = "".join(lines[-10:]).strip()

    return jsonify({
        **s,
        "training_metadata": metadata,
        "log_tail": log_snippet,
    })


@app.route("/careers", methods=["GET"])
def careers():
    return jsonify({"careers": get_all_careers(), "total": len(get_all_careers())})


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
        return jsonify({"response": response, "state": "mode_choice", "collected": collected, "predictions": None})

    # ── MODE CHOICE (A: discover / B: learn traits for specific career) ────────
    if state == "mode_choice":
        ml = user_message.lower()
        # User directly expresses a career intent (e.g. "I want to be a data scientist")
        detected = extract_desired_career(user_message)
        if detected:
            traits = format_career_traits(detected)
            response = f"{traits}\n\nNow let's build your profile to find your best matches! {SKILLS_PROMPT}"
            llm.add_to_history(session_id, "assistant", response)
            return jsonify({"response": response, "state": "skills", "collected": collected, "predictions": None})
        # User picks B — wants traits for a specific career
        wants_traits = (
            ml.strip() in {"b", "b)", "2"}
            or any(w in ml for w in [
                "b)", "trait", "specific", "need", "require", "learn",
                "what it take", "what do i need", "skill needed", "skills needed",
                "how to become", "how do i become", "what should",
            ])
        )
        if wants_traits:
            response = "Which career are you aiming for? (e.g. Software Engineer, Data Scientist, Product Manager)"
            llm.add_to_history(session_id, "assistant", response)
            return jsonify({"response": response, "state": "career_name", "collected": collected, "predictions": None})
        # Default / A — discover careers via profile
        response = SKILLS_PROMPT
        llm.add_to_history(session_id, "assistant", response)
        return jsonify({"response": response, "state": "skills", "collected": collected, "predictions": None})

    # ── CAREER NAME (user names a specific career for trait lookup) ────────────
    if state == "career_name":
        # Try to extract via intent pattern first, then direct name matching
        detected = extract_desired_career(user_message)
        if not detected:
            msg_lower = user_message.lower().strip()
            all_careers = get_all_careers()

            # 1. Exact case-insensitive match wins immediately
            for career in all_careers:
                if career.lower() == msg_lower:
                    detected = career
                    break

            if not detected:
                # 2. Word-overlap scoring — include short words (≥2 chars) so
                #    abbreviations like "nlp", "ux", "ar" are captured.
                #    Require ALL input words to appear in the matched career.
                user_sig_words = [w for w in msg_lower.split() if len(w) >= 2]
                required = max(1, len(user_sig_words))
                best, best_score = None, 0
                for career in all_careers:
                    career_lower = career.lower()
                    score = sum(1 for w in user_sig_words if w in career_lower)
                    if score > best_score:
                        best_score, best = score, career
                # Accept only if every sig word matched
                if best_score >= required:
                    detected = best
        if detected:
            traits = format_career_traits(detected)
            response = f"{traits}\n\nNow let's discover how well your profile matches this and other careers! {SKILLS_PROMPT}"
            llm.add_to_history(session_id, "assistant", response)
            return jsonify({"response": response, "state": "skills", "collected": collected, "predictions": None})
        # Career not in dataset — use AI to generate and add it
        raw_career = user_message.strip().title()
        print(f"[app] Career '{raw_career}' not in dataset — calling generate_career_profile.")
        profile = generate_career_profile(raw_career)
        if profile:
            career_title = profile.get("career", raw_career)
            description  = profile.get("description", "")
            skills_list  = profile.get("required_skills", [])
            interests_list = profile.get("required_interests", [])
            hobbies_list   = profile.get("required_hobbies", [])

            # Append to dataset so it becomes searchable in future sessions
            synthetic_rows = []
            import random as _rand
            all_sk = skills_list + ["Analytical Thinking", "Communication", "Problem Solving", "Teamwork"]
            all_in = interests_list + ["Professional Development", "Innovation"]
            all_ho = hobbies_list + ["Reading Non-Fiction", "Networking"]
            for _ in range(10):
                row_skills    = ", ".join(_rand.sample(all_sk, min(4, len(all_sk))))
                row_interests = ", ".join(_rand.sample(all_in, min(3, len(all_in))))
                row_hobbies   = ", ".join(_rand.sample(all_ho, min(2, len(all_ho))))
                synthetic_rows.append({
                    "skills":    row_skills,
                    "interests": row_interests,
                    "hobbies":   row_hobbies,
                    "careers":   career_title,
                })

            def _append_bg():
                try:
                    append_profiles(synthetic_rows)
                    print(f"[app] Appended 10 profiles for '{career_title}' to dataset.")
                except Exception as exc:
                    print(f"[app] append_profiles error: {exc}")

            t = threading.Thread(target=_append_bg, daemon=True)
            t.start()
            t.join(timeout=8)

            # Build a rich response showing the AI-found career details
            lines = [
                f"Great news! **{career_title}** isn't in our dataset yet, but I've looked it up and I'm adding it now.\n",
                f"_{description}_\n",
            ]
            if skills_list:
                lines.append(f"**Key Skills:** {', '.join(skills_list)}")
            if interests_list:
                lines.append(f"**Typical Interests:** {', '.join(interests_list)}")
            if hobbies_list:
                lines.append(f"**Common Hobbies:** {', '.join(hobbies_list)}")
            lines.append(
                f"\n**{career_title}** has been added to the dataset — it'll appear in future career matches! "
                f"Now let's build your profile to see how well you align. {SKILLS_PROMPT}"
            )
            response = "\n".join(lines)
            llm.add_to_history(session_id, "assistant", response)
            return jsonify({"response": response, "state": "skills", "collected": collected, "predictions": None})

        # Absolute last resort — shouldn't normally reach here
        response = (
            "I couldn't find enough information about that career. Could you double-check the name, "
            "or pick from a career I know? Here are some examples: "
            + ", ".join(list(get_all_careers())[:10]) + ", and more."
        )
        llm.add_to_history(session_id, "assistant", response)
        return jsonify({"response": response, "state": "career_name", "collected": collected, "predictions": None})

    # ── CAREER CHOICE (mid-conversation A/B for a detected career intent) ──────
    if state == "career_choice":
        ml = user_message.lower()
        pending_career = collected.get("_pending_career", "")
        return_state = collected.get("_return_state", "skills")
        # Clean up temporary keys before returning
        collected.pop("_pending_career", None)
        collected.pop("_return_state", None)
        wants_traits = any(w in ml for w in [
            "a)", "a ", " a", "trait", "skill", "need", "require", "learn",
            "what it take", "how to become", "show me", "tell me",
        ])
        if wants_traits and pending_career:
            traits = format_career_traits(pending_career)
            state_labels = {"skills": "skills", "interests": "interests", "hobbies": "hobbies"}
            cont = state_labels.get(return_state, "profile info")
            response = f"{traits}\n\nGreat insight! Now, back to building your profile — what are your {cont}?"
            llm.add_to_history(session_id, "assistant", response)
        else:
            labels = {"skills": "skills", "interests": "interests", "hobbies": "hobbies"}
            cont = labels.get(return_state, "profile info")
            response = f"No problem — let's focus on finding your best career matches! What are your {cont}?"
            llm.add_to_history(session_id, "assistant", response)
        return jsonify({"response": response, "state": return_state, "collected": collected, "predictions": None})

    # ── SKILLS ────────────────────────────────────────────────────────────────
    if state == "skills":
        parsed = parse_list_input(user_message)
        if user_message and extract_desired_career(user_message):
            career = extract_desired_career(user_message)
            collected["_pending_career"] = career
            collected["_return_state"] = "skills"
            return jsonify({"response": career_choice_prompt(career), "state": "career_choice", "collected": collected, "predictions": None})
        if user_message and is_asking_about_careers(user_message):
            return jsonify({"response": career_list_response("skills"), "state": "skills", "collected": collected, "predictions": None})
        if user_message and is_social(user_message):
            return jsonify({"response": social_response("skills"), "state": "skills", "collected": collected, "predictions": None})
        if user_message and is_off_topic(user_message, parsed):
            response = clarify_response("skills", user_message)
            return jsonify({"response": response, "state": "skills", "collected": collected, "predictions": None})
        if user_message and parsed and not has_real_skills(parsed):
            response = clarify_response("skills", user_message)
            return jsonify({"response": response, "state": "skills", "collected": collected, "predictions": None})
        if user_message:
            collected["skills"] = parsed
        llm.add_to_history(session_id, "user", user_message)
        response = (llm.respond_to_skills(session_id, user_message, collected["skills"]) if use_llm else None) \
                   or fallback_skills(collected["skills"])
        llm.add_to_history(session_id, "assistant", response)
        return jsonify({"response": response, "state": "interests", "collected": collected, "predictions": None})

    # ── INTERESTS ─────────────────────────────────────────────────────────────
    if state == "interests":
        parsed = parse_list_input(user_message)
        if user_message and extract_desired_career(user_message):
            career = extract_desired_career(user_message)
            collected["_pending_career"] = career
            collected["_return_state"] = "interests"
            return jsonify({"response": career_choice_prompt(career), "state": "career_choice", "collected": collected, "predictions": None})
        if user_message and is_asking_about_careers(user_message):
            return jsonify({"response": career_list_response("interests"), "state": "interests", "collected": collected, "predictions": None})
        if user_message and is_social(user_message):
            return jsonify({"response": social_response("interests"), "state": "interests", "collected": collected, "predictions": None})
        if user_message and is_off_topic(user_message, parsed):
            response = clarify_response("interests", user_message)
            return jsonify({"response": response, "state": "interests", "collected": collected, "predictions": None})
        if user_message and parsed and not has_real_interests(parsed):
            response = clarify_response("interests", user_message)
            return jsonify({"response": response, "state": "interests", "collected": collected, "predictions": None})
        if user_message:
            collected["interests"] = parsed
        llm.add_to_history(session_id, "user", user_message)
        response = (llm.respond_to_interests(session_id, user_message, collected["interests"], collected.get("skills", [])) if use_llm else None) \
                   or fallback_interests(collected["interests"])
        llm.add_to_history(session_id, "assistant", response)
        return jsonify({"response": response, "state": "hobbies", "collected": collected, "predictions": None})

    # ── HOBBIES ───────────────────────────────────────────────────────────────
    if state == "hobbies":
        parsed = parse_list_input(user_message)
        if user_message and extract_desired_career(user_message):
            career = extract_desired_career(user_message)
            collected["_pending_career"] = career
            collected["_return_state"] = "hobbies"
            return jsonify({"response": career_choice_prompt(career), "state": "career_choice", "collected": collected, "predictions": None})
        if user_message and is_asking_about_careers(user_message):
            return jsonify({"response": career_list_response("hobbies"), "state": "hobbies", "collected": collected, "predictions": None})
        if user_message and is_social(user_message):
            return jsonify({"response": social_response("hobbies"), "state": "hobbies", "collected": collected, "predictions": None})
        if user_message and is_off_topic(user_message, parsed):
            response = clarify_response("hobbies", user_message)
            return jsonify({"response": response, "state": "hobbies", "collected": collected, "predictions": None})
        if user_message and parsed and not has_real_hobbies(parsed):
            response = clarify_response("hobbies", user_message)
            return jsonify({"response": response, "state": "hobbies", "collected": collected, "predictions": None})
        if user_message:
            collected["hobbies"] = parsed
        llm.add_to_history(session_id, "user", user_message)

        # Acknowledge hobbies first
        ack = (llm.respond_to_hobbies(session_id, user_message, collected["hobbies"]) if use_llm else None) \
              or fallback_hobbies(collected["hobbies"])
        llm.add_to_history(session_id, "assistant", ack)

        # Run ML prediction and store for follow-up questions
        skills_arg    = collected.get("skills", [])
        interests_arg = collected.get("interests", [])
        hobbies_arg   = collected.get("hobbies", [])

        predictions = predict_careers(
            skills=skills_arg,
            interests=interests_arg,
            hobbies=hobbies_arg,
            top_n=5,
        )
        llm.store_predictions(session_id, predictions)

        # AI career discovery — runs synchronously so we can return results immediately
        discovered = []
        try:
            discovered = discovery.discover_careers(skills_arg, interests_arg, hobbies_arg)
        except Exception as exc:
            print(f"[Discovery] Failed: {exc}")

        # Persist new profiles to CSV + hot-reload ML in background thread
        # Track which careers were skipped (already in dataset) so frontend can reflect it
        _skipped_careers: list[str] = []

        if discovered:
            def _bg_append(careers, skipped_out):
                try:
                    result = append_profiles(careers)
                    skipped_out.extend(result.get("skipped_careers", []))
                    print(f"[Discovery] Added {result['appended']} rows. "
                          f"Skipped: {result['skipped_careers']}. Added: {result['added_careers']}.")
                except Exception as e:
                    print(f"[Discovery] Append error: {e}")

            t = threading.Thread(target=_bg_append, args=(discovered, _skipped_careers), daemon=True)
            t.start()
            t.join(timeout=8)  # wait up to 8s so skipped info is available in response

        # Generate results response
        result_response = (llm.respond_with_results(session_id, predictions, collected) if use_llm else None) \
                          or fallback_results(predictions, collected)
        llm.add_to_history(session_id, "assistant", result_response)

        # Send both messages joined
        full_response = f"{ack}\n\n{result_response}"

        # Tag each discovered career with whether it was already in the dataset
        for dc in discovered:
            dc["already_in_dataset"] = dc.get("career", "") in _skipped_careers

        return jsonify({
            "response":          full_response,
            "state":             "done",
            "collected":         collected,
            "predictions":       predictions,
            "discovered_careers": discovered,
        })

    # ── DONE (follow-up questions) ────────────────────────────────────────────
    if state == "done":
        msg_lower = user_message.lower()
        if any(kw in msg_lower for kw in ["start", "again", "new", "restart", "reset"]):
            llm.clear_history(session_id)
            response = GREETING_FALLBACK
            llm.add_to_history(session_id, "assistant", response)
            return jsonify({
                "response": response,
                "state": "mode_choice",
                "collected": {"skills": [], "interests": [], "hobbies": []},
                "predictions": None,
            })

        predictions = llm.get_stored_predictions(session_id)

        # Show full career list when user asks about available careers
        if is_asking_about_careers(user_message):
            response = career_list_response("done", predictions)
            llm.add_to_history(session_id, "assistant", response)
            return jsonify({"response": response, "state": "done", "collected": collected, "predictions": None})

        # Answer follow-up questions using the LLM with career context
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


@app.route("/keyword-relations", methods=["GET", "POST"])
def keyword_relations():
    """
    Returns dataset terms related to a given keyword via co-occurrence.
    GET  ?keyword=leadership
    POST { "keyword": "leadership" }
    """
    if request.method == "POST":
        data = request.get_json(force=True, silent=True) or {}
        keyword = data.get("keyword", "").strip()
    else:
        keyword = request.args.get("keyword", "").strip()
    if not keyword:
        return jsonify({"error": "keyword is required"}), 400
    result = get_keyword_relations(keyword)
    expanded = expand_keywords([keyword])
    result["expanded_query_terms"] = expanded
    return jsonify(result)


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
