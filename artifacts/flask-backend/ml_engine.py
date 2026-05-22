import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import re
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
        from collections import defaultdict
        all_career_counts = Counter()
        for _, row in _df.iterrows():
            for c in str(row["Recommended_Careers"]).split(";"):
                all_career_counts[c.strip()] += 1
        results = []
        for career, count in all_career_counts.most_common(top_n):
            results.append({"career": career, "match_percentage": 50, "profile_count": count})
        return results

    max_score = max(career_scores.values()) if career_scores else 1
    results = []
    for career, score in career_scores.most_common(top_n):
        pct = min(99, int((score / max_score) * 95) + 5)
        results.append({
            "career": career,
            "match_percentage": pct,
            "profile_count": career_profile_count[career],
        })

    return results
