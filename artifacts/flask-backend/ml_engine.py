import re
import os
import threading
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter, defaultdict

_model_lock = threading.Lock()

CSV_PATH = os.path.join(
    os.path.dirname(__file__),
    "../../attached_assets/Transformed_Data_Career_Recommendations_1779429022837.csv",
)

# ── Curated synonym / alias map ────────────────────────────────────────────────
# Maps common user words → actual terms that exist in the dataset vocabulary.
# This is the primary expansion layer; co-occurrence adds secondary enrichment.
KEYWORD_ALIASES: dict[str, list[str]] = {
    # Leadership / management
    "leadership":       ["team leadership", "project management", "strategic planning",
                         "cross-functional collaboration", "conflict resolution"],
    "management":       ["project management", "team leadership", "strategic planning",
                         "corporate strategy", "training & mentoring"],
    "managing":         ["project management", "team leadership", "strategic planning"],
    "leader":           ["team leadership", "project management", "cross-functional collaboration"],
    "teamwork":         ["cross-functional collaboration", "team leadership", "conflict resolution",
                         "interpersonal communication"],
    "collaboration":    ["cross-functional collaboration", "team leadership", "conflict resolution"],

    # Communication
    "communication":    ["interpersonal communication", "public speaking", "active listening",
                         "conflict resolution", "negotiation"],
    "presenting":       ["public speaking", "interpersonal communication"],
    "speaking":         ["public speaking", "interpersonal communication"],
    "listening":        ["active listening", "empathy", "conflict resolution"],
    "writing":          ["creative writing", "copywriting", "technical writing",
                         "creative writing/blogging"],
    "blogging":         ["creative writing/blogging", "copywriting", "seo optimization"],

    # Programming / engineering
    "coding":           ["python", "javascript", "java", "software engineering",
                         "html/css", "node.js", "react", "c++", "api development"],
    "programming":      ["python", "javascript", "java", "software engineering",
                         "c++", "api development", "git"],
    "developer":        ["software engineering", "python", "javascript", "react",
                         "node.js", "api development", "html/css"],
    "software":         ["software engineering", "python", "javascript", "api development",
                         "system architecture", "agile/scrum"],
    "engineering":      ["software engineering", "system architecture", "api development",
                         "machine learning"],
    "web":              ["html/css", "javascript", "react", "node.js", "seo optimization"],
    "frontend":         ["html/css", "javascript", "react", "ui/ux design", "figma"],
    "backend":          ["python", "node.js", "java", "sql", "api development",
                         "system architecture"],
    "devops":           ["cloud computing (aws/gcp)", "cloud solutions", "automation",
                         "git", "agile/scrum"],
    "mobile":           ["mobile app trends", "javascript", "react", "api development"],

    # Data / AI / ML
    "data":             ["machine learning", "data visualization", "predictive analytics",
                         "statistical modeling", "big data analytics", "sql", "data interpretation"],
    "analytics":        ["predictive analytics", "data visualization", "statistical modeling",
                         "big data analytics", "google analytics", "data interpretation"],
    "analysis":         ["data interpretation", "statistical modeling", "predictive analytics",
                         "market research", "financial modeling"],
    "statistics":       ["statistical modeling", "statistical software", "data interpretation",
                         "experimental design"],
    "math":             ["statistical modeling", "financial modeling", "data interpretation",
                         "machine learning", "statistical software"],
    "mathematics":      ["statistical modeling", "financial modeling", "statistical software",
                         "experimental design"],
    "ai":               ["artificial intelligence", "machine learning", "deep learning",
                         "predictive analytics"],
    "ml":               ["machine learning", "deep learning", "artificial intelligence",
                         "predictive analytics", "python"],
    "research":         ["scientific research", "market research", "experimental design",
                         "data interpretation", "bioinformatics"],

    # Design / creative
    "design":           ["graphic design", "ui/ux design", "illustration", "figma",
                         "animation", "digital art", "human-computer interaction"],
    "art":              ["illustration", "graphic design", "digital art", "animation",
                         "painting", "creative writing"],
    "creative":         ["creative writing", "illustration", "graphic design", "animation",
                         "digital art", "copywriting"],
    "ux":               ["ui/ux design", "human-computer interaction", "figma"],
    "ui":               ["ui/ux design", "figma", "human-computer interaction"],
    "visual":           ["graphic design", "illustration", "digital art", "figma", "animation"],
    "video":            ["video editing", "cinematography", "animation"],
    "photography":      ["photography", "cinematography", "video editing"],
    "music":            ["playing musical instruments"],
    "art direction":    ["graphic design", "illustration", "brand strategy", "animation"],

    # Business / finance
    "business":         ["entrepreneurship", "corporate strategy", "market research",
                         "brand strategy", "strategic planning"],
    "finance":          ["financial modeling", "algorithmic trading", "cryptocurrency trading",
                         "fintech", "venture capital", "global markets"],
    "marketing":        ["brand strategy", "seo optimization", "market research",
                         "consumer behavior", "public relations", "copywriting"],
    "sales":            ["customer relationship management", "crm software",
                         "negotiation", "consumer behavior"],
    "entrepreneurship": ["entrepreneurship", "venture capital", "corporate strategy",
                         "brand strategy"],
    "startup":          ["entrepreneurship", "venture capital", "corporate strategy"],
    "investing":        ["algorithmic trading", "cryptocurrency trading", "venture capital",
                         "financial modeling", "fintech"],

    # Technology domains
    "cloud":            ["cloud computing (aws/gcp)", "cloud solutions", "automation",
                         "system architecture"],
    "security":         ["cybersecurity", "data privacy", "blockchain"],
    "blockchain":       ["blockchain", "cryptocurrency trading", "web3", "fintech"],
    "iot":              ["iot", "automation", "cloud computing (aws/gcp)"],
    "automation":       ["automation", "agile/scrum", "system architecture"],
    "database":         ["sql", "big data analytics", "data visualization"],

    # Health / science
    "health":           ["mental health", "wellness", "neuroscience", "bioinformatics"],
    "medicine":         ["bioinformatics", "neuroscience", "laboratory techniques",
                         "experimental design", "genetics"],
    "biology":          ["bioinformatics", "genetics", "laboratory techniques",
                         "experimental design", "ecology"],
    "science":          ["scientific research", "experimental design", "data interpretation",
                         "machine learning", "bioinformatics"],

    # Environment / sustainability
    "environment":      ["renewable energy", "ecology", "climate change mitigation",
                         "sustainability metrics", "gardening/hydroponics"],
    "sustainability":   ["sustainability metrics", "renewable energy", "climate change mitigation",
                         "ecology"],
    "green":            ["renewable energy", "climate change mitigation", "sustainability metrics",
                         "ecology"],
    "energy":           ["renewable energy", "climate change mitigation", "sustainability metrics"],

    # Teaching / mentoring
    "teaching":         ["training & mentoring", "education reform", "coaching youth sports",
                         "public speaking"],
    "mentoring":        ["training & mentoring", "coaching youth sports", "conflict resolution"],
    "coaching":         ["coaching youth sports", "training & mentoring", "conflict resolution"],
    "education":        ["education reform", "training & mentoring", "teaching"],

    # Soft skills
    "problem solving":  ["machine learning", "software engineering", "data interpretation",
                         "strategic planning"],
    "critical thinking":["data interpretation", "strategic planning", "market research"],
    "empathy":          ["empathy", "mental health", "conflict resolution", "active listening"],
    "adaptability":     ["cross-functional collaboration", "agile/scrum", "team leadership"],
    "creativity":       ["creative writing", "illustration", "digital art", "animation",
                         "graphic design"],
    "organisation":     ["project management", "strategic planning", "agile/scrum"],
    "organization":     ["project management", "strategic planning", "agile/scrum"],

    # Hobbies / activities
    "gaming":           ["strategy video games", "solving riddles/puzzles"],
    "travel":           ["traveling"],
    "sports":           ["coaching youth sports", "fantasy sports analytics",
                         "cycling", "running", "rock climbing"],
    "reading":          ["reading non-fiction", "book clubs"],
    "cooking":          ["gardening/hydroponics"],
    "fitness":          ["running", "cycling", "rock climbing", "yoga"],
    "meditation":       ["yoga", "wellness", "mental health"],
    "social media":     ["seo optimization", "brand strategy", "public relations", "copywriting"],
    "community":        ["community building", "organizing community events",
                         "volunteering", "social justice"],
    "volunteering":     ["volunteering", "community building", "social justice",
                         "organizing community events"],
}

_df             = None
_vectorizer     = None
_tfidf_matrix   = None
_career_index   = None
_term_relations = None   # term -> [related_term, ...]
_vocab_terms    = None   # all unique terms from dataset


# ── helpers ────────────────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return text.lower().strip()


def _split_terms(text: str) -> list[str]:
    """Split a comma/semicolon separated string into individual terms."""
    return [t.strip().lower() for t in re.split(r"[,;]+", text) if t.strip()]


def _combine_features(row) -> str:
    return " ".join([
        _normalize(row.get("Skills", "")),
        _normalize(row.get("Interests", "")),
        _normalize(row.get("Hobbies", "")),
    ])


def _build_career_index(df):
    career_map = {}
    for _, row in df.iterrows():
        careers = [c.strip() for c in str(row["Recommended_Careers"]).split(";")]
        combined = _combine_features(row)
        for career in careers:
            career_map.setdefault(career, []).append(combined)
    return career_map


def _build_term_relations(df) -> dict:
    """
    Build a co-occurrence index from the dataset.

    For every profile, collect all terms (skills + interests + hobbies).
    Two terms that appear in the same profile are 'related'.
    Returns: { term: [related_term_1, related_term_2, ...] }
    """
    profile_terms = []
    for _, row in df.iterrows():
        terms = set()
        for col in ("Skills", "Interests", "Hobbies"):
            terms.update(_split_terms(str(row.get(col, ""))))
        profile_terms.append(terms)

    cooccur: dict[str, Counter] = defaultdict(Counter)
    for terms in profile_terms:
        term_list = list(terms)
        for i, t1 in enumerate(term_list):
            for t2 in term_list[i + 1:]:
                cooccur[t1][t2] += 1
                cooccur[t2][t1] += 1

    relations = {
        term: [t for t, _ in counter.most_common(12)]
        for term, counter in cooccur.items()
    }
    return relations


# ── public API ─────────────────────────────────────────────────────────────────

def load_model():
    global _df, _vectorizer, _tfidf_matrix, _career_index, _term_relations, _vocab_terms

    df = pd.read_csv(CSV_PATH)
    df["combined"] = df.apply(_combine_features, axis=1)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(df["combined"])

    _df           = df
    _vectorizer   = vectorizer
    _tfidf_matrix = tfidf_matrix
    _career_index = _build_career_index(df)
    _term_relations = _build_term_relations(df)

    # full vocabulary of individual terms from the dataset
    all_terms = set()
    for _, row in df.iterrows():
        for col in ("Skills", "Interests", "Hobbies"):
            all_terms.update(_split_terms(str(row.get(col, ""))))
    _vocab_terms = all_terms

    print(
        f"[ML] Loaded {len(df)} profiles | "
        f"{len(_career_index)} careers | "
        f"{len(_vocab_terms)} unique terms | "
        f"{len(_term_relations)} term relations"
    )
    return True


def expand_keywords(keywords: list[str], top_related: int = 5) -> list[str]:
    """
    Expand user keywords with related terms found in the dataset.

    Three-layer strategy applied in order, results merged:
      1. Curated alias map  — deterministic, high-precision synonyms
         e.g. "leadership" → ["team leadership", "project management", ...]
      2. Co-occurrence map  — data-driven; terms that share the same profiles
      3. Substring / word-overlap fallback — catches partial matches
         e.g. "cloud" → "cloud computing (aws/gcp)"
    """
    if _term_relations is None:
        load_model()

    expanded: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        t = term.strip().lower()
        if t and t not in seen:
            expanded.append(t)
            seen.add(t)

    def add_cooccur(term: str, limit: int = top_related) -> None:
        for rel in _term_relations.get(term, [])[:limit]:
            add(rel)

    kw_lower = [k.strip().lower() for k in keywords if k.strip()]

    for kw in kw_lower:
        add(kw)

        matched = False

        # ── Layer 1: curated alias map ─────────────────────────────────────────
        if kw in KEYWORD_ALIASES:
            for alias_term in KEYWORD_ALIASES[kw]:
                add(alias_term)
                add_cooccur(alias_term, limit=2)
            matched = True

        # ── Layer 2: co-occurrence map (exact vocab match) ─────────────────────
        if kw in _term_relations:
            add_cooccur(kw, limit=top_related)
            matched = True

        if matched:
            continue

        # ── Layer 3: substring / word-overlap fallback ─────────────────────────
        for vocab_term in _vocab_terms:
            if kw in vocab_term or vocab_term in kw:
                add(vocab_term)
                add_cooccur(vocab_term, limit=2)
                matched = True

        if not matched:
            kw_words = {w for w in kw.split() if len(w) >= 4}
            for vocab_term in _vocab_terms:
                vt_words = {w for w in vocab_term.split() if len(w) >= 4}
                if kw_words & vt_words:
                    add(vocab_term)
                    add_cooccur(vocab_term, limit=2)

    return expanded


def get_keyword_relations(keyword: str, top_n: int = 10) -> dict:
    """
    Return the dataset terms most related to a given keyword.
    Useful for the /keyword-relations endpoint.
    """
    if _term_relations is None:
        load_model()
    keyword = keyword.strip().lower()
    related = []
    if keyword in _term_relations:
        related = _term_relations[keyword][:top_n]
    else:
        # partial match
        for vocab_term in _vocab_terms:
            if keyword in vocab_term or vocab_term in keyword:
                related.extend(_term_relations.get(vocab_term, [])[:5])
        related = list(dict.fromkeys(related))[:top_n]   # deduplicate, preserve order
    return {"keyword": keyword, "related": related}


def get_all_careers() -> list[str]:
    global _career_index
    if _career_index is None:
        load_model()
    return sorted(_career_index.keys())


def get_career_context(career: str, top_n: int = 5) -> dict:
    if _df is None:
        load_model()
    matching = [
        row for _, row in _df.iterrows()
        if career in [c.strip() for c in str(row["Recommended_Careers"]).split(";")]
    ]
    if not matching:
        return {"skills": [], "interests": [], "hobbies": [], "total_profiles": 0}

    skills_all, interests_all, hobbies_all = [], [], []
    for row in matching:
        skills_all.extend(_split_terms(str(row.get("Skills", ""))))
        interests_all.extend(_split_terms(str(row.get("Interests", ""))))
        hobbies_all.extend(_split_terms(str(row.get("Hobbies", ""))))

    return {
        "skills":         [s for s, _ in Counter(skills_all).most_common(top_n)],
        "interests":      [i for i, _ in Counter(interests_all).most_common(top_n)],
        "hobbies":        [h for h, _ in Counter(hobbies_all).most_common(3)],
        "total_profiles": len(matching),
    }


def reload_model():
    """Hot-reload the TF-IDF model from the current state of _df + CSV.
    Called after new profiles are appended so the updated dataset is indexed."""
    global _df, _vectorizer, _tfidf_matrix, _career_index, _term_relations, _vocab_terms

    if _df is None:
        load_model()
        return

    _df["combined"] = _df.apply(_combine_features, axis=1)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(_df["combined"])

    _vectorizer   = vectorizer
    _tfidf_matrix = tfidf_matrix
    _career_index = _build_career_index(_df)
    _term_relations = _build_term_relations(_df)

    all_terms = set()
    for _, row in _df.iterrows():
        for col in ("Skills", "Interests", "Hobbies"):
            all_terms.update(_split_terms(str(row.get(col, ""))))
    _vocab_terms = all_terms

    print(
        f"[ML] Reloaded — {len(_df)} profiles | "
        f"{len(_career_index)} careers | "
        f"{len(_vocab_terms)} unique terms"
    )


def append_profiles(discovered_careers: list[dict]) -> dict:
    """
    Append synthetic profile rows for newly discovered careers to the CSV and
    update the live in-memory dataframe + TF-IDF model.

    Each dict in discovered_careers must have:
      career, required_skills, required_interests, required_hobbies

    Generates PROFILES_PER_CAREER rows per career with slight skill variations.
    Skips careers that already have >= MIN_PROFILES_TO_SKIP rows in the dataset.

    Returns a dict:
      {
        "appended": int,           # number of rows written
        "skipped_careers": [str],  # career names skipped (already well-represented)
        "added_careers":   [str],  # career names for which rows were added
      }
    """
    global _df

    PROFILES_PER_CAREER  = 10
    MIN_PROFILES_TO_SKIP = 10   # skip if career already has this many profiles

    with _model_lock:
        if _df is None:
            load_model()

        # Build a count of existing profiles per career
        existing_counts: Counter = Counter()
        for _, row in _df.iterrows():
            for c in str(row["Recommended_Careers"]).split(";"):
                existing_counts[c.strip()] += 1

        # Find the current max Profile_ID number
        existing_ids = _df["Profile_ID"].astype(str).tolist()
        nums = []
        for pid in existing_ids:
            m = re.search(r"\d+", pid)
            if m:
                nums.append(int(m.group()))
        next_id = (max(nums) + 1) if nums else 1301

        import random as _rnd
        new_rows = []
        skipped: list[str] = []
        added:   list[str] = []

        for career_dict in discovered_careers:
            career_name = career_dict.get("career", "").strip()
            if not career_name:
                continue

            # Dedup: skip careers already well-represented in the dataset
            if existing_counts.get(career_name, 0) >= MIN_PROFILES_TO_SKIP:
                print(f"[ML] Skipping '{career_name}' — already has {existing_counts[career_name]} profiles.")
                skipped.append(career_name)
                continue

            base_skills    = career_dict.get("required_skills", []) or []
            base_interests = career_dict.get("required_interests", []) or []
            base_hobbies   = career_dict.get("required_hobbies", []) or []

            if not base_skills:
                skipped.append(career_name)
                continue

            for _ in range(PROFILES_PER_CAREER):
                n_skills    = max(2, len(base_skills)    - _rnd.randint(0, 1))
                n_interests = max(1, len(base_interests) - _rnd.randint(0, 1)) if base_interests else 0
                n_hobbies   = max(1, len(base_hobbies))                         if base_hobbies   else 0

                skills_row    = ", ".join(_rnd.sample(base_skills,    min(n_skills,    len(base_skills))))
                interests_row = ", ".join(_rnd.sample(base_interests, min(n_interests, len(base_interests)))) if n_interests else ""
                hobbies_row   = ", ".join(_rnd.sample(base_hobbies,   min(n_hobbies,   len(base_hobbies))))   if n_hobbies   else ""

                new_rows.append({
                    "Profile_ID":          f"Prof_{next_id}",
                    "Skills":              skills_row,
                    "Interests":           interests_row,
                    "Hobbies":             hobbies_row,
                    "Recommended_Careers": career_name,
                })
                next_id += 1

            added.append(career_name)

        if not new_rows:
            return {"appended": 0, "skipped_careers": skipped, "added_careers": added}

        new_df = pd.DataFrame(new_rows)
        _df = pd.concat([_df, new_df], ignore_index=True)

        # Persist to CSV
        try:
            _df.to_csv(CSV_PATH, index=False)
            print(f"[ML] Appended {len(new_rows)} profiles → CSV now has {len(_df)} rows.")
        except Exception as e:
            print(f"[ML] Warning: could not write CSV: {e}")

        # Hot-reload TF-IDF (still inside lock so _df is stable during rebuild)
        reload_model()

    return {"appended": len(new_rows), "skipped_careers": skipped, "added_careers": added}


def predict_careers(
    skills: list[str],
    interests: list[str],
    hobbies: list[str],
    top_n: int = 5,
) -> list[dict]:
    global _df, _vectorizer, _tfidf_matrix

    if _vectorizer is None:
        load_model()

    # ── Expand keywords with related dataset terms ──────────────────────────
    skills_exp    = expand_keywords(skills)
    interests_exp = expand_keywords(interests)
    hobbies_exp   = expand_keywords(hobbies)

    # Build query: original terms weighted 2× by repetition, expansions once
    original_text = " ".join([
        ", ".join(s.lower() for s in skills),
        ", ".join(i.lower() for i in interests),
        ", ".join(h.lower() for h in hobbies),
    ])
    expanded_text = " ".join([
        " ".join(skills_exp),
        " ".join(interests_exp),
        " ".join(hobbies_exp),
    ])
    # Repeat original so it outweighs expansions
    query_text = f"{original_text} {original_text} {expanded_text}"

    query_vec    = _vectorizer.transform([query_text])
    similarities = cosine_similarity(query_vec, _tfidf_matrix).flatten()

    top_indices = similarities.argsort()[::-1][:25]

    career_scores: Counter = Counter()
    career_profile_count: Counter = Counter()

    for idx in top_indices:
        sim = float(similarities[idx])
        if sim < 0.01:
            continue
        row = _df.iloc[idx]
        careers = [c.strip() for c in str(row["Recommended_Careers"]).split(";")]
        for career in careers:
            career_scores[career] += sim
            career_profile_count[career] += 1

    # Fallback: return most frequent careers if no good match
    if not career_scores:
        all_counts: Counter = Counter()
        for _, row in _df.iterrows():
            for c in str(row["Recommended_Careers"]).split(";"):
                all_counts[c.strip()] += 1
        results = []
        for career, count in all_counts.most_common(top_n):
            ctx = get_career_context(career, top_n=4)
            results.append({
                "career":           career,
                "match_percentage": 50,
                "profile_count":    count,
                "common_skills":    ctx["skills"],
                "common_interests": ctx["interests"],
                "expanded_terms":   [],
            })
        return results

    max_score = max(career_scores.values())
    results = []
    for career, score in career_scores.most_common(top_n):
        pct = min(99, int((score / max_score) * 95) + 5)
        ctx = get_career_context(career, top_n=4)
        results.append({
            "career":           career,
            "match_percentage": pct,
            "profile_count":    career_profile_count[career],
            "common_skills":    ctx["skills"],
            "common_interests": ctx["interests"],
            "expanded_terms":   skills_exp + interests_exp + hobbies_exp,
        })

    return results
