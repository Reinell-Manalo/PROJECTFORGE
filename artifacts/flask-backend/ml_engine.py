import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
from collections import Counter

CSV_PATH = os.path.join(os.path.dirname(__file__), "../../attached_assets/Transformed_Data_Career_Recommendations_1779429022837.csv")

_df = None
_vectorizer = None
_tfidf_matrix = None
_career_index = None


def _normalize_text(text):
    if not isinstance(text, str):
        return ""
    return text.lower().strip()


def _combine_features(row):
    parts = [
        _normalize_text(row.get("Skills", "")),
        _normalize_text(row.get("Interests", "")),
        _normalize_text(row.get("Hobbies", "")),
    ]
    return " ".join(parts)


def _build_career_index(df):
    career_map = {}
    for _, row in df.iterrows():
        careers = [c.strip() for c in str(row["Recommended_Careers"]).split(";")]
        combined = _combine_features(row)
        for career in careers:
            if career not in career_map:
                career_map[career] = []
            career_map[career].append(combined)
    return career_map


def get_all_careers() -> list[str]:
    """Return sorted list of all unique career names from the dataset."""
    global _career_index
    if _career_index is None:
        load_model()
    return sorted(_career_index.keys())


def load_model():
    global _df, _vectorizer, _tfidf_matrix, _career_index

    df = pd.read_csv(CSV_PATH)
    df["combined"] = df.apply(_combine_features, axis=1)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(df["combined"])

    _df = df
    _vectorizer = vectorizer
    _tfidf_matrix = tfidf_matrix
    _career_index = _build_career_index(df)

    print(f"[ML] Loaded {len(df)} profiles, {len(_career_index)} unique careers")
    return True


def get_career_context(career: str, top_n: int = 5) -> dict:
    """Returns skills and interests most commonly associated with a career in the dataset."""
    if _df is None:
        load_model()

    matching_rows = []
    for _, row in _df.iterrows():
        careers = [c.strip() for c in str(row["Recommended_Careers"]).split(";")]
        if career in careers:
            matching_rows.append(row)

    if not matching_rows:
        return {"skills": [], "interests": [], "hobbies": [], "total_profiles": 0}

    all_skills = []
    all_interests = []
    all_hobbies = []

    for row in matching_rows:
        skills = [s.strip() for s in str(row.get("Skills", "")).split(",") if s.strip()]
        interests = [i.strip() for i in str(row.get("Interests", "")).split(",") if i.strip()]
        hobbies = [h.strip() for h in str(row.get("Hobbies", "")).split(",") if h.strip()]
        all_skills.extend(skills)
        all_interests.extend(interests)
        all_hobbies.extend(hobbies)

    skill_counter = Counter(all_skills)
    interest_counter = Counter(all_interests)
    hobby_counter = Counter(all_hobbies)

    return {
        "skills": [s for s, _ in skill_counter.most_common(top_n)],
        "interests": [i for i, _ in interest_counter.most_common(top_n)],
        "hobbies": [h for h, _ in hobby_counter.most_common(3)],
        "total_profiles": len(matching_rows),
    }


def predict_careers(skills: list, interests: list, hobbies: list, top_n: int = 5):
    global _df, _vectorizer, _tfidf_matrix

    if _vectorizer is None:
        load_model()

    query_parts = [
        ", ".join(s.lower() for s in skills),
        ", ".join(i.lower() for i in interests),
        ", ".join(h.lower() for h in hobbies),
    ]
    query_text = " ".join(query_parts)

    query_vec = _vectorizer.transform([query_text])
    similarities = cosine_similarity(query_vec, _tfidf_matrix).flatten()

    top_indices = similarities.argsort()[::-1][:20]

    career_scores = Counter()
    career_profile_count = Counter()

    for idx in top_indices:
        sim = float(similarities[idx])
        if sim < 0.01:
            continue
        row = _df.iloc[idx]
        careers = [c.strip() for c in str(row["Recommended_Careers"]).split(";")]
        for career in careers:
            career_scores[career] += sim
            career_profile_count[career] += 1

    if not career_scores:
        all_career_counts = Counter()
        for _, row in _df.iterrows():
            for c in str(row["Recommended_Careers"]).split(";"):
                all_career_counts[c.strip()] += 1
        results = []
        for career, count in all_career_counts.most_common(top_n):
            ctx = get_career_context(career, top_n=4)
            results.append({
                "career": career,
                "match_percentage": 50,
                "profile_count": count,
                "common_skills": ctx["skills"],
                "common_interests": ctx["interests"],
            })
        return results

    max_score = max(career_scores.values()) if career_scores else 1
    results = []
    for career, score in career_scores.most_common(top_n):
        pct = min(99, int((score / max_score) * 95) + 5)
        ctx = get_career_context(career, top_n=4)
        results.append({
            "career": career,
            "match_percentage": pct,
            "profile_count": career_profile_count[career],
            "common_skills": ctx["skills"],
            "common_interests": ctx["interests"],
        })

    return results
