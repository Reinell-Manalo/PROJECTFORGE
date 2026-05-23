"""
Career Discovery Engine — AI-powered novel career suggestion.

Calls the Ollama /api/chat endpoint with a structured career_discovery prompt.
Falls back to a rule-based engine when Ollama is unavailable.
"""

import json
import os
import random
import re
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")

DISCOVERY_SYSTEM = (
    "career_discovery: You are a career discovery AI that suggests novel, emerging career paths "
    "that may not yet be well-represented in traditional career databases. "
    "Given a user's skills, interests, and hobbies, suggest exactly 3 career paths that:\n"
    "1. Are genuinely aligned with the user's profile\n"
    "2. May be niche, emerging, or interdisciplinary\n"
    "3. Are NOT generic (avoid Software Engineer, Data Scientist unless highly specialised)\n\n"
    "Respond ONLY with valid JSON — an array of exactly 3 objects. Each object must have:\n"
    "- career: string (the career title)\n"
    "- description: string (one sentence explaining why it fits this specific profile)\n"
    "- required_skills: array of 4-6 skill strings\n"
    "- required_interests: array of 2-4 interest strings\n"
    "- required_hobbies: array of 2-3 hobby strings\n\n"
    "Return ONLY the JSON array, no extra text."
)


def _call_ollama(skills: list, interests: list, hobbies: list) -> list[dict] | None:
    user_msg = (
        f"Skills: {', '.join(skills)}\n"
        f"Interests: {', '.join(interests)}\n"
        f"Hobbies: {', '.join(hobbies)}\n\n"
        "Suggest 3 novel career paths as a JSON array."
    )
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": DISCOVERY_SYSTEM},
                    {"role": "user",   "content": user_msg},
                ],
                "stream": False,
                "options": {"temperature": 0.85, "num_predict": 600},
            },
            timeout=30,
        )
        if resp.status_code != 200:
            return None
        content = resp.json().get("message", {}).get("content", "").strip()
        return _parse_json(content)
    except Exception as e:
        print(f"[CareerDiscovery] Ollama call failed: {e}")
        return None


def _parse_json(text: str) -> list[dict] | None:
    try:
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            data = json.loads(m.group(0))
            if isinstance(data, list):
                valid = []
                for item in data:
                    if isinstance(item, dict) and "career" in item:
                        valid.append({
                            "career":             str(item.get("career", "")).strip(),
                            "description":        str(item.get("description", "")).strip(),
                            "required_skills":    list(item.get("required_skills", [])),
                            "required_interests": list(item.get("required_interests", [])),
                            "required_hobbies":   list(item.get("required_hobbies", [])),
                        })
                return valid or None
    except Exception:
        pass
    return None


# ── Rule-based fallback ────────────────────────────────────────────────────────
# Curated pools of emerging careers keyed by domain signals in the user profile.

_DOMAIN_CAREERS: list[dict] = [
    # Tech + AI
    {
        "signals": ["python", "machine learning", "ai", "ml", "data", "analytics"],
        "career": "AI Ethics Consultant",
        "description": "Your data and ML background positions you to evaluate the fairness, transparency, and societal impact of AI systems.",
        "required_skills": ["Machine Learning", "Policy Analysis", "Technical Writing", "Stakeholder Communication"],
        "required_interests": ["Artificial Intelligence", "Ethics", "Social Impact"],
        "required_hobbies": ["Reading Non-Fiction", "Debate", "Volunteering"],
    },
    {
        "signals": ["python", "ml", "data", "statistics", "research"],
        "career": "MLOps Engineer",
        "description": "Combining your coding and analytical skills, you'd excel at operationalising ML models into production-grade pipelines.",
        "required_skills": ["Python", "Cloud Computing (AWS/GCP)", "Docker/Kubernetes", "Machine Learning", "Automation"],
        "required_interests": ["Artificial Intelligence", "Cloud Computing", "DevOps"],
        "required_hobbies": ["Open Source Contributing", "Strategy Video Games", "Tech Blogging"],
    },
    {
        "signals": ["python", "blockchain", "web3", "crypto", "finance"],
        "career": "DeFi Protocol Architect",
        "description": "Your finance and coding skills align perfectly with designing decentralised finance smart-contract ecosystems.",
        "required_skills": ["Blockchain", "Solidity", "Python", "Financial Modeling", "Cryptography"],
        "required_interests": ["Fintech", "Blockchain", "Entrepreneurship"],
        "required_hobbies": ["Cryptocurrency Trading", "Gaming", "Open Source Contributing"],
    },
    # Creative + Tech
    {
        "signals": ["design", "ux", "ui", "figma", "creative", "visual"],
        "career": "Immersive Experience Designer",
        "description": "Your design sensibility and creative drive suit you for crafting AR/VR environments that blur physical and digital worlds.",
        "required_skills": ["UI/UX Design", "3D Modeling", "Figma", "Unity/Unreal", "Human-Computer Interaction"],
        "required_interests": ["Virtual Reality", "Digital Art", "Human-Computer Interaction"],
        "required_hobbies": ["Gaming", "Digital Art", "Photography"],
    },
    {
        "signals": ["writing", "creative", "content", "copywriting", "blogging"],
        "career": "AI Content Strategist",
        "description": "Your writing talent combined with AI tools positions you to lead content strategy that scales with generative AI.",
        "required_skills": ["Copywriting", "SEO Optimization", "AI Prompt Engineering", "Brand Strategy", "Analytics"],
        "required_interests": ["Content Marketing", "Artificial Intelligence", "Brand Strategy"],
        "required_hobbies": ["Creative Writing/Blogging", "Podcast Hosting", "Social Media"],
    },
    # Health + Science
    {
        "signals": ["biology", "health", "medicine", "genetics", "science", "bioinformatics"],
        "career": "Precision Medicine Specialist",
        "description": "Your life science background aligns with the emerging field of tailoring medical treatments to individual genetic profiles.",
        "required_skills": ["Bioinformatics", "Genetics", "Statistical Modeling", "Laboratory Techniques", "Data Interpretation"],
        "required_interests": ["Neuroscience", "Genetics", "Healthcare Innovation"],
        "required_hobbies": ["Scientific Reading", "Volunteering", "Hiking"],
    },
    {
        "signals": ["psychology", "mental health", "empathy", "counselling", "wellbeing"],
        "career": "Digital Mental Health Architect",
        "description": "Your empathy and interest in wellbeing suit you for designing and deploying mental health tech platforms and programmes.",
        "required_skills": ["Mental Health", "UX Research", "Data Interpretation", "Coaching", "Programme Design"],
        "required_interests": ["Mental Health", "Healthcare Innovation", "Community Building"],
        "required_hobbies": ["Yoga", "Reading Non-Fiction", "Volunteering"],
    },
    # Business + Strategy
    {
        "signals": ["marketing", "brand", "strategy", "entrepreneurship", "business"],
        "career": "Growth Hacking Strategist",
        "description": "Your marketing instincts and strategic thinking are precisely what early-stage companies need to achieve rapid, data-driven growth.",
        "required_skills": ["Market Research", "SEO Optimization", "Consumer Behavior", "A/B Testing", "Brand Strategy"],
        "required_interests": ["Entrepreneurship", "Consumer Behavior", "Digital Marketing"],
        "required_hobbies": ["Reading Non-Fiction", "Networking Events", "Blogging"],
    },
    {
        "signals": ["finance", "investing", "trading", "economics", "fintech"],
        "career": "Quantitative Investment Analyst",
        "description": "Your finance and analytical skills suit specialised quant roles that model markets and automate investment decisions.",
        "required_skills": ["Financial Modeling", "Algorithmic Trading", "Python", "Statistical Modeling", "Risk Analysis"],
        "required_interests": ["Global Markets", "Fintech", "Cryptocurrency"],
        "required_hobbies": ["Chess", "Fantasy Sports Analytics", "Reading Non-Fiction"],
    },
    # Environment
    {
        "signals": ["environment", "sustainability", "renewable", "ecology", "climate", "green"],
        "career": "Climate Tech Entrepreneur",
        "description": "Your passion for sustainability combined with entrepreneurial thinking positions you to found or lead climate-tech startups.",
        "required_skills": ["Renewable Energy", "Sustainability Metrics", "Market Research", "Project Management", "Climate Change Mitigation"],
        "required_interests": ["Renewable Energy", "Entrepreneurship", "Climate Change Mitigation"],
        "required_hobbies": ["Gardening/Hydroponics", "Hiking", "Volunteering"],
    },
    # Education / Training
    {
        "signals": ["teaching", "education", "coaching", "mentoring", "training"],
        "career": "Corporate Learning Experience Designer",
        "description": "Your teaching instincts and training skills align with designing engaging, measurable employee development programmes.",
        "required_skills": ["Training & Mentoring", "Instructional Design", "Presentation", "E-Learning Authoring", "Data Interpretation"],
        "required_interests": ["Education Reform", "Human Resources", "Technology in Education"],
        "required_hobbies": ["Reading Non-Fiction", "Public Speaking", "Volunteering"],
    },
    # Security
    {
        "signals": ["security", "cybersecurity", "hacking", "network", "privacy"],
        "career": "Zero-Trust Security Architect",
        "description": "Your security mindset and technical depth suit designing enterprise-wide zero-trust network architectures.",
        "required_skills": ["Cybersecurity", "Network Architecture", "Identity Management", "Cloud Computing (AWS/GCP)", "Risk Assessment"],
        "required_interests": ["Cybersecurity", "Cloud Computing", "Data Privacy"],
        "required_hobbies": ["CTF Competitions", "Strategy Video Games", "Open Source Contributing"],
    },
    # Generic fallbacks always available
    {
        "signals": [],
        "career": "Digital Transformation Consultant",
        "description": "Your diverse skill set positions you to guide organisations through complex technology-driven change initiatives.",
        "required_skills": ["Strategic Planning", "Project Management", "Stakeholder Communication", "Data Interpretation", "Agile/Scrum"],
        "required_interests": ["Business Strategy", "Technology", "Entrepreneurship"],
        "required_hobbies": ["Reading Non-Fiction", "Networking Events", "Traveling"],
    },
    {
        "signals": [],
        "career": "Human-Centred AI Researcher",
        "description": "Your profile suggests a blend of technical curiosity and people-focus ideally suited for researching how humans and AI systems interact.",
        "required_skills": ["Machine Learning", "UX Research", "Statistical Modeling", "Technical Writing", "Human-Computer Interaction"],
        "required_interests": ["Artificial Intelligence", "Human-Computer Interaction", "Social Impact"],
        "required_hobbies": ["Reading Non-Fiction", "Volunteering", "Gaming"],
    },
    {
        "signals": [],
        "career": "Product Innovation Lead",
        "description": "Your blend of skills and curiosity makes you a natural fit for leading cross-functional teams that bring novel products from idea to market.",
        "required_skills": ["Product Strategy", "Market Research", "Cross-Functional Collaboration", "User Research", "Agile/Scrum"],
        "required_interests": ["Entrepreneurship", "Technology", "Consumer Behavior"],
        "required_hobbies": ["Traveling", "Reading Non-Fiction", "Strategy Video Games"],
    },
]


def _rule_based_fallback(skills: list, interests: list, hobbies: list) -> list[dict]:
    all_terms = set(
        t.lower()
        for t in skills + interests + hobbies
        for t in t.split()
    )

    def _score(entry: dict) -> int:
        return sum(1 for sig in entry["signals"] if any(sig in term for term in all_terms))

    scored = sorted(_DOMAIN_CAREERS, key=_score, reverse=True)
    seen: set[str] = set()
    result = []
    for entry in scored:
        if entry["career"] not in seen:
            seen.add(entry["career"])
            result.append({k: v for k, v in entry.items() if k != "signals"})
        if len(result) >= 3:
            break
    return result


# ── Public API ─────────────────────────────────────────────────────────────────

def discover_careers(skills: list, interests: list, hobbies: list) -> list[dict]:
    """
    Discover 2-3 novel career paths for a given user profile.
    Tries Ollama first; falls back to rule-based engine.
    Returns list of dicts with keys:
      career, description, required_skills, required_interests, required_hobbies
    """
    ollama_result = _call_ollama(skills, interests, hobbies)
    if ollama_result and len(ollama_result) >= 2:
        print(f"[CareerDiscovery] Ollama returned {len(ollama_result)} careers.")
        return ollama_result[:3]

    print("[CareerDiscovery] Using rule-based fallback.")
    return _rule_based_fallback(skills, interests, hobbies)
