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


# ── Career Profile Generation (single named career) ───────────────────────────

CAREER_PROFILE_SYSTEM = (
    "career_profile: You are a career data expert. Given a specific career title, generate a structured "
    "profile of the typical skills, interests, and hobbies of professionals in that field.\n\n"
    "Respond ONLY with valid JSON — a single object with these exact keys:\n"
    "- career: string (the career title, properly capitalised)\n"
    "- description: string (one sentence describing the career and what makes someone great at it)\n"
    "- required_skills: array of 5-7 skill strings\n"
    "- required_interests: array of 3-5 interest strings\n"
    "- required_hobbies: array of 2-4 hobby strings\n\n"
    "Return ONLY the JSON object, no extra text, no markdown."
)

# Import shared career library (130+ careers across all industries)
from career_profiles_data import get_profile as _shared_get_profile

# Legacy alias — kept for any external callers; new code uses _shared_get_profile
_KNOWN_CAREER_PROFILES: list[dict] = [
    {
        "keywords": ["mechanical", "mechanic"],
        "career": "Mechanical Engineer",
        "description": "Mechanical Engineers design, analyse, and manufacture mechanical systems — from engines and robotics to HVAC and consumer products.",
        "required_skills": ["CAD/SolidWorks", "Thermodynamics", "Fluid Mechanics", "Materials Science", "Manufacturing Processes", "FEA Simulation"],
        "required_interests": ["Engineering Design", "Robotics", "Renewable Energy", "Manufacturing"],
        "required_hobbies": ["3D Printing", "Building/Tinkering", "Rock Climbing"],
    },
    {
        "keywords": ["civil", "structural", "construction"],
        "career": "Civil Engineer",
        "description": "Civil Engineers plan, design, and oversee construction of infrastructure — roads, bridges, dams, and buildings.",
        "required_skills": ["Structural Analysis", "AutoCAD", "Project Management", "Materials Testing", "Geotechnical Engineering", "Cost Estimation"],
        "required_interests": ["Urban Planning", "Sustainable Infrastructure", "Environmental Science"],
        "required_hobbies": ["Hiking", "Photography", "Travelling"],
    },
    {
        "keywords": ["electrical", "electronics", "circuit"],
        "career": "Electrical Engineer",
        "description": "Electrical Engineers design and develop electrical systems, from power grids to embedded electronics and control systems.",
        "required_skills": ["Circuit Design", "Embedded Systems", "MATLAB/Simulink", "Power Systems", "Signal Processing", "PCB Design"],
        "required_interests": ["Electronics", "Renewable Energy", "Automation", "IoT"],
        "required_hobbies": ["Electronics Tinkering", "Amateur Radio", "Gaming"],
    },
    {
        "keywords": ["chemical", "chemistry", "process"],
        "career": "Chemical Engineer",
        "description": "Chemical Engineers develop processes to convert raw materials into useful products, working across pharmaceuticals, energy, and materials.",
        "required_skills": ["Process Design", "Thermodynamics", "Chemical Reaction Engineering", "HYSYS/Aspen", "Lab Techniques", "Safety Analysis"],
        "required_interests": ["Chemistry", "Sustainable Energy", "Pharmaceutical Research"],
        "required_hobbies": ["Cooking", "Hiking", "Reading Non-Fiction"],
    },
    {
        "keywords": ["nurse", "nursing", "healthcare", "clinical"],
        "career": "Registered Nurse",
        "description": "Registered Nurses provide direct patient care, administer medications, and collaborate with medical teams to improve patient outcomes.",
        "required_skills": ["Patient Care", "Clinical Assessment", "Medical Documentation", "Medication Administration", "Empathy", "Critical Thinking"],
        "required_interests": ["Healthcare", "Mental Health", "Community Wellbeing"],
        "required_hobbies": ["Volunteering", "Yoga", "Reading"],
    },
    {
        "keywords": ["doctor", "physician", "medicine", "medical"],
        "career": "Physician",
        "description": "Physicians diagnose and treat illnesses, interpret diagnostic tests, and build long-term patient relationships across a medical specialty.",
        "required_skills": ["Clinical Diagnosis", "Medical Research", "Patient Communication", "Anatomy & Physiology", "Evidence-Based Medicine"],
        "required_interests": ["Medical Science", "Neuroscience", "Public Health"],
        "required_hobbies": ["Reading Non-Fiction", "Running", "Volunteering"],
    },
    {
        "keywords": ["teach", "teacher", "educator", "school", "professor", "lecturer"],
        "career": "Educator / Teacher",
        "description": "Educators design and deliver learning experiences that inspire students, develop critical thinking, and meet curriculum goals.",
        "required_skills": ["Curriculum Design", "Classroom Management", "Public Speaking", "Assessment Design", "Empathy", "Mentoring"],
        "required_interests": ["Education Reform", "Child Development", "Technology in Education"],
        "required_hobbies": ["Reading", "Creative Writing", "Volunteering"],
    },
    {
        "keywords": ["chef", "cook", "culinary", "kitchen", "pastry"],
        "career": "Chef",
        "description": "Chefs create menus, lead kitchen teams, and craft culinary experiences that balance flavour, presentation, and food safety.",
        "required_skills": ["Culinary Techniques", "Menu Planning", "Food Safety", "Kitchen Management", "Creativity", "Cost Control"],
        "required_interests": ["Gastronomy", "Cultural Cuisine", "Food Science"],
        "required_hobbies": ["Cooking", "Travelling", "Food Photography"],
    },
    {
        "keywords": ["lawyer", "attorney", "legal", "solicitor", "barrister"],
        "career": "Lawyer",
        "description": "Lawyers advise clients on legal matters, draft documents, and advocate in negotiations or court to protect their clients' interests.",
        "required_skills": ["Legal Research", "Negotiation", "Argumentation", "Contract Drafting", "Case Analysis", "Public Speaking"],
        "required_interests": ["Law & Justice", "Policy", "Ethics", "Business"],
        "required_hobbies": ["Debate", "Reading Non-Fiction", "Chess"],
    },
    {
        "keywords": ["accountant", "accounting", "auditor", "audit", "bookkeeping"],
        "career": "Accountant",
        "description": "Accountants prepare financial records, ensure compliance, and provide strategic financial advice to individuals and organisations.",
        "required_skills": ["Financial Reporting", "Tax Compliance", "Auditing", "Excel/Spreadsheets", "Attention to Detail", "Regulatory Knowledge"],
        "required_interests": ["Finance", "Business Strategy", "Economics"],
        "required_hobbies": ["Chess", "Reading Non-Fiction", "Fantasy Sports Analytics"],
    },
    {
        "keywords": ["architect", "architecture", "building design"],
        "career": "Architect",
        "description": "Architects design buildings and spaces that are functional, safe, and aesthetically compelling — balancing creativity with engineering constraints.",
        "required_skills": ["Architectural Design", "AutoCAD/Revit", "Structural Knowledge", "3D Modelling", "Client Communication", "Urban Planning"],
        "required_interests": ["Architecture & Design", "Sustainability", "Urban Planning"],
        "required_hobbies": ["Sketching/Drawing", "Photography", "Travelling"],
    },
    {
        "keywords": ["journalist", "reporter", "news", "media", "editor"],
        "career": "Journalist",
        "description": "Journalists research, write, and publish stories that inform the public, holding institutions accountable and amplifying underreported voices.",
        "required_skills": ["Investigative Research", "Writing", "Interviewing", "Fact-Checking", "Digital Publishing", "SEO"],
        "required_interests": ["Current Events", "Politics", "Social Justice", "Media"],
        "required_hobbies": ["Creative Writing/Blogging", "Podcast Hosting", "Traveling"],
    },
    {
        "keywords": ["psycholog", "therapist", "counsell", "mental health"],
        "career": "Psychologist",
        "description": "Psychologists study human behaviour and mental processes, providing assessment, therapy, and research to support mental health.",
        "required_skills": ["Psychological Assessment", "Cognitive Behavioural Therapy", "Active Listening", "Research Methods", "Empathy", "Report Writing"],
        "required_interests": ["Mental Health", "Neuroscience", "Social Justice", "Research"],
        "required_hobbies": ["Reading Non-Fiction", "Yoga", "Volunteering"],
    },
    {
        "keywords": ["pharmacist", "pharmacy", "drug", "pharmaceutical"],
        "career": "Pharmacist",
        "description": "Pharmacists dispense medications, counsel patients on safe drug use, and collaborate with clinicians to optimise therapeutic outcomes.",
        "required_skills": ["Pharmacology", "Drug Interactions", "Patient Counselling", "Regulatory Compliance", "Attention to Detail"],
        "required_interests": ["Pharmaceutical Science", "Healthcare", "Chemistry"],
        "required_hobbies": ["Reading", "Hiking", "Community Volunteering"],
    },
    {
        "keywords": ["social work", "welfare", "community support"],
        "career": "Social Worker",
        "description": "Social Workers support individuals and families through crises, connecting them with resources and advocating for systemic change.",
        "required_skills": ["Case Management", "Active Listening", "Crisis Intervention", "Report Writing", "Empathy", "Cultural Competence"],
        "required_interests": ["Social Justice", "Community Building", "Mental Health"],
        "required_hobbies": ["Volunteering", "Community Organizing", "Reading"],
    },
    {
        "keywords": ["pilot", "aviation", "aircraft", "airline"],
        "career": "Pilot",
        "description": "Pilots operate aircraft safely, navigate complex airspace, and make real-time decisions to protect passengers and crew.",
        "required_skills": ["Navigation", "Instrument Reading", "Emergency Procedures", "Communication", "Meteorology", "Technical Knowledge"],
        "required_interests": ["Aviation", "Engineering", "Geography"],
        "required_hobbies": ["Flight Simulation", "Hiking", "Travel"],
    },
    {
        "keywords": ["veterinar", "vet", "animal"],
        "career": "Veterinarian",
        "description": "Veterinarians diagnose and treat animals, perform surgeries, and advise pet owners on preventative care and nutrition.",
        "required_skills": ["Animal Diagnosis", "Surgical Skills", "Pharmacology", "Client Communication", "Laboratory Techniques"],
        "required_interests": ["Animal Science", "Biology", "Conservation"],
        "required_hobbies": ["Hiking", "Animal Care", "Volunteering"],
    },
    {
        "keywords": ["dentist", "dental", "orthodont"],
        "career": "Dentist",
        "description": "Dentists examine and treat oral health conditions, perform procedures from fillings to complex surgery, and educate patients on hygiene.",
        "required_skills": ["Oral Examination", "Dental Procedures", "Patient Communication", "Radiology Interpretation", "Attention to Detail"],
        "required_interests": ["Healthcare", "Medical Science", "Community Wellbeing"],
        "required_hobbies": ["Running", "Reading", "Volunteering"],
    },
    {
        "keywords": ["police", "law enforcement", "officer", "detective"],
        "career": "Law Enforcement Officer",
        "description": "Law enforcement officers protect communities, investigate crimes, enforce laws, and build trust through community engagement.",
        "required_skills": ["Criminal Investigation", "Conflict Resolution", "Report Writing", "Physical Fitness", "Communication", "Legal Knowledge"],
        "required_interests": ["Public Safety", "Law & Justice", "Community Building"],
        "required_hobbies": ["Fitness Training", "Volunteering", "Martial Arts"],
    },
    {
        "keywords": ["firefighter", "fire", "emergency", "paramedic"],
        "career": "Firefighter / Paramedic",
        "description": "Firefighters and paramedics respond to emergencies, providing life-saving interventions and preventing fire and hazard spread.",
        "required_skills": ["Emergency Response", "First Aid / CPR", "Teamwork", "Physical Fitness", "Equipment Operation"],
        "required_interests": ["Public Safety", "Community Service", "Health"],
        "required_hobbies": ["Fitness Training", "Rock Climbing", "Volunteering"],
    },
    {
        "keywords": ["biolog", "ecolog", "wildlife", "conservation"],
        "career": "Biologist / Ecologist",
        "description": "Biologists study living organisms and ecosystems, conducting field and lab research to advance understanding of life and conservation.",
        "required_skills": ["Field Research", "Laboratory Techniques", "Data Analysis", "Scientific Writing", "Taxonomy", "GIS Mapping"],
        "required_interests": ["Ecology", "Conservation", "Climate Science", "Research"],
        "required_hobbies": ["Hiking", "Nature Photography", "Birdwatching"],
    },
    {
        "keywords": ["physicist", "physics"],
        "career": "Physicist",
        "description": "Physicists study the fundamental laws of nature, conducting experiments and developing theoretical models across research and applied sectors.",
        "required_skills": ["Mathematical Modelling", "Experimental Design", "Python/MATLAB", "Statistical Analysis", "Technical Writing"],
        "required_interests": ["Fundamental Science", "Quantum Computing", "Engineering"],
        "required_hobbies": ["Chess", "Reading Non-Fiction", "Amateur Astronomy"],
    },
    {
        "keywords": ["economist", "economics"],
        "career": "Economist",
        "description": "Economists analyse data and trends to understand how resources are produced and distributed, advising policy and business strategy.",
        "required_skills": ["Econometrics", "Statistical Modelling", "Policy Analysis", "Data Visualisation", "Research", "Report Writing"],
        "required_interests": ["Global Markets", "Policy", "Social Impact", "Finance"],
        "required_hobbies": ["Reading Non-Fiction", "Chess", "Investing"],
    },
]


def _career_profile_fallback(career_name: str) -> dict | None:
    """
    Rule-based lookup for a named career.
    First checks the shared 130+ career library (career_profiles_data),
    then falls back to the legacy inline list for any edge cases.
    """
    # Try the shared library first (130+ careers, superior fuzzy matching)
    result = _shared_get_profile(career_name)
    if result:
        return result

    # Legacy fallback against the inline list
    name_lower = career_name.lower()
    name_words = set(name_lower.split())
    best, best_score = None, 0.0
    for entry in _KNOWN_CAREER_PROFILES:
        score = sum(1.0 for kw in entry["keywords"] if kw in name_lower)
        for kw in entry["keywords"]:
            for w in kw.split():
                if w in name_words and len(w) > 3:
                    score += 0.5
        if score > best_score:
            best_score, best = score, entry
    if best_score > 0 and best:
        return {
            "career":             best["career"],
            "description":        best["description"],
            "required_skills":    best["required_skills"],
            "required_interests": best["required_interests"],
            "required_hobbies":   best["required_hobbies"],
        }
    return None


def _call_ollama_career_profile(career_name: str) -> dict | None:
    """Ask Ollama to generate a career profile for a specific named career."""
    user_msg = f"Generate a career profile for: {career_name}"
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": CAREER_PROFILE_SYSTEM},
                    {"role": "user",   "content": user_msg},
                ],
                "stream": False,
                "options": {"temperature": 0.6, "num_predict": 500},
            },
            timeout=25,
        )
        if resp.status_code != 200:
            return None
        content = resp.json().get("message", {}).get("content", "").strip()
        # Parse as single JSON object
        try:
            m = re.search(r"\{.*\}", content, re.DOTALL)
            if m:
                data = json.loads(m.group(0))
                if isinstance(data, dict) and "career" in data:
                    return {
                        "career":             str(data.get("career", career_name)).strip(),
                        "description":        str(data.get("description", "")).strip(),
                        "required_skills":    list(data.get("required_skills", [])),
                        "required_interests": list(data.get("required_interests", [])),
                        "required_hobbies":   list(data.get("required_hobbies", [])),
                    }
        except Exception:
            pass
    except Exception as e:
        print(f"[CareerDiscovery] career_profile Ollama call failed: {e}")
    return None


def generate_career_profile(career_name: str) -> dict | None:
    """
    Generate a profile (skills/interests/hobbies) for a specific named career.
    Tries Ollama first, then falls back to the curated lookup table.
    Returns a dict with keys: career, description, required_skills, required_interests, required_hobbies.
    Returns None only if career is completely unrecognisable.
    """
    # Try Ollama (mock server has a handler for career_profile prompts)
    result = _call_ollama_career_profile(career_name)
    if result and result.get("required_skills"):
        print(f"[CareerDiscovery] Ollama generated profile for '{career_name}'.")
        return result

    # Fall back to curated lookup
    result = _career_profile_fallback(career_name)
    if result:
        print(f"[CareerDiscovery] Rule-based profile for '{career_name}'.")
        return result

    # Generic last-resort profile so we never completely fail
    print(f"[CareerDiscovery] No profile found for '{career_name}' — using generic.")
    return {
        "career":             career_name,
        "description":        f"{career_name} professionals combine technical expertise with strong communication and problem-solving skills.",
        "required_skills":    ["Analytical Thinking", "Communication", "Project Management", "Domain Expertise", "Problem Solving"],
        "required_interests": ["Professional Development", "Innovation", "Collaboration"],
        "required_hobbies":   ["Reading Non-Fiction", "Networking", "Traveling"],
    }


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
