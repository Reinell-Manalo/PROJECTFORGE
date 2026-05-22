"""
GPT-2 inference engine for career prediction and response generation.
Loads the fine-tuned model from ./gpt2_model/ (produced by gpt2_trainer.py).
Falls back gracefully when the model has not yet been trained.
"""
import os
import re
import logging

logging.getLogger("transformers").setLevel(logging.ERROR)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "gpt2_model")

_model     = None
_tokenizer = None
_loaded    = False

KNOWN_CAREERS = [
    "Bioinformatics Specialist", "Biomedical Researcher", "Brand Identity Specialist",
    "Business Intelligence Architect", "Clinical Data Manager", "Cloud Solutions Architect",
    "Community Relations Manager", "Corporate Trainer", "Creative Director",
    "Customer Success Director", "Cybersecurity Analyst", "Data Engineer",
    "Data Scientist", "Devops Engineer", "Digital Marketing Strategist",
    "Environmental Scientist", "Financial Analyst", "Full-Stack Developer",
    "Human Resources Manager", "Machine Learning Engineer", "Management Consultant",
    "Multimedia Animator", "Product Designer", "Product Manager",
    "Quantitative Analyst", "R&D Chemist", "Seo Manager", "Software Engineer",
    "Talent Acquisition Specialist", "Ui/Ux Designer",
]


# ── Model lifecycle ───────────────────────────────────────────────────────────

def is_available() -> bool:
    """Return True when a trained model exists on disk."""
    return (
        os.path.isdir(MODEL_DIR)
        and os.path.isfile(os.path.join(MODEL_DIR, "config.json"))
        and os.path.isfile(os.path.join(MODEL_DIR, "training_metadata.json"))
    )


def load() -> bool:
    """Load the fine-tuned GPT-2 model into memory (idempotent)."""
    global _model, _tokenizer, _loaded
    if _loaded:
        return True
    if not is_available():
        return False
    try:
        from transformers import GPT2LMHeadModel, GPT2Tokenizer
        print("[GPT-2 Engine] Loading fine-tuned model from disk...")
        _tokenizer = GPT2Tokenizer.from_pretrained(MODEL_DIR)
        _tokenizer.pad_token = _tokenizer.eos_token
        _model = GPT2LMHeadModel.from_pretrained(MODEL_DIR)
        _model.eval()
        _loaded = True
        print("[GPT-2 Engine] Model ready.")
        return True
    except Exception as e:
        print(f"[GPT-2 Engine] Load error: {e}")
        return False


# ── Career prediction ─────────────────────────────────────────────────────────

def predict_careers(
    skills: list[str],
    interests: list[str],
    hobbies: list[str],
    top_n: int = 5,
) -> list[dict]:
    """
    Use the fine-tuned GPT-2 to predict careers from a user profile.
    Returns a list of dicts with 'career', 'match_percentage', 'source'.
    Returns [] if the model is not available.
    """
    if not load():
        return []

    import torch
    from collections import Counter

    skills_str    = ", ".join(skills)    if skills    else "various skills"
    interests_str = ", ".join(interests) if interests else "various interests"
    hobbies_str   = ", ".join(hobbies)  if hobbies   else "various hobbies"

    prompt = (
        f"<|profile|>Skills: {skills_str}. "
        f"Interests: {interests_str}. "
        f"Hobbies: {hobbies_str}.<|career|>"
    )

    career_counts: Counter = Counter()

    # Sample at three temperatures for diversity
    for temperature in [0.3, 0.6, 1.0]:
        try:
            inputs = _tokenizer(
                prompt,
                return_tensors="pt",
                max_length=200,
                truncation=True,
            )
            with torch.no_grad():
                output_ids = _model.generate(
                    **inputs,
                    max_new_tokens=25,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=_tokenizer.eos_token_id,
                    num_return_sequences=4,
                    repetition_penalty=1.1,
                )
            for seq in output_ids:
                text = _tokenizer.decode(seq, skip_special_tokens=False)
                # Extract text between <|career|> and <|endoftext|>
                m = re.search(r"<\|career\|>(.*?)(?:<\|endoftext\|>|$)", text)
                if m:
                    candidate = m.group(1).strip()
                    matched   = _match_career(candidate)
                    if matched:
                        career_counts[matched] += 1
        except Exception as e:
            print(f"[GPT-2 Engine] Generation error at temp={temperature}: {e}")

    if not career_counts:
        return []

    max_count = max(career_counts.values())
    results   = []
    for career, count in career_counts.most_common(top_n):
        pct = min(99, int((count / max_count) * 85) + 15)
        results.append({
            "career":           career,
            "match_percentage": pct,
            "profile_count":    0,
            "common_skills":    [],
            "common_interests": [],
            "source":           "gpt2",
        })
    return results


def _match_career(candidate: str) -> str | None:
    """Fuzzy-match a raw generated string to a known career name."""
    cl = candidate.lower().strip()
    if not cl:
        return None
    # Exact match
    for c in KNOWN_CAREERS:
        if c.lower() == cl:
            return c
    # Word-overlap scoring
    cand_words = set(cl.split())
    best, best_score = None, 0
    for c in KNOWN_CAREERS:
        overlap = len(cand_words & set(c.lower().split()))
        if overlap > best_score:
            best_score, best = overlap, c
    return best if best_score > 0 else None


# ── Conversational generation ─────────────────────────────────────────────────

def generate_insight(
    top_career: str,
    skills: list[str],
    interests: list[str],
) -> str | None:
    """
    Generate a short, career-specific insight sentence using fine-tuned GPT-2.
    Returns None when the model is not loaded.
    """
    if not load():
        return None

    import torch

    skills_str    = ", ".join(skills[:3])    if skills    else "various skills"
    interests_str = ", ".join(interests[:2]) if interests else "various interests"

    prompt = (
        f"A professional with skills in {skills_str} and interests in {interests_str} "
        f"is well suited for a career as {top_career} because"
    )

    try:
        inputs = _tokenizer(prompt, return_tensors="pt", max_length=150, truncation=True)
        with torch.no_grad():
            output_ids = _model.generate(
                **inputs,
                max_new_tokens=60,
                temperature=0.75,
                do_sample=True,
                pad_token_id=_tokenizer.eos_token_id,
                repetition_penalty=1.3,
            )
        full_text = _tokenizer.decode(output_ids[0], skip_special_tokens=True)
        # Return only the completion after the prompt
        new_text = full_text[len(prompt):].strip()
        # Take first complete sentence
        sentences = re.split(r"(?<=[.!?])\s+", new_text)
        result    = sentences[0].strip() if sentences else new_text[:120].strip()
        return f"...{result}" if result else None
    except Exception as e:
        print(f"[GPT-2 Engine] Insight generation error: {e}")
        return None


# ── Status ────────────────────────────────────────────────────────────────────

def status() -> dict:
    return {
        "available":   is_available(),
        "loaded":      _loaded,
        "model_dir":   MODEL_DIR,
        "num_careers": len(KNOWN_CAREERS),
    }
