"""
Ollama-compatible mock server for testing the CareerAI Ollama integration.
Listens on port 11434 — the career Flask app connects to it automatically.
Replace with a real Ollama server in production: just set OLLAMA_URL env var.
"""

import json
import re
import time
import os
import random
from flask import Flask, request, jsonify, Response
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL_NAME = "llama3.2:latest"


# ── Ollama API surface ─────────────────────────────────────────────────────────

@app.route("/api/tags", methods=["GET"])
def tags():
    return jsonify({
        "models": [{"name": MODEL_NAME, "model": MODEL_NAME, "size": 2019393189,
                    "modified_at": "2025-01-01T00:00:00Z"}]
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}
    messages = data.get("messages", [])
    stream = data.get("stream", False)

    system_content = next((m["content"] for m in messages if m["role"] == "system"), "")
    user_content = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

    response_text = _generate(system_content, user_content)

    if stream:
        def _stream():
            words = response_text.split()
            for i, word in enumerate(words):
                chunk = {
                    "model": MODEL_NAME,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "message": {"role": "assistant", "content": word + (" " if i < len(words) - 1 else "")},
                    "done": False,
                }
                yield json.dumps(chunk) + "\n"
            yield json.dumps({"model": MODEL_NAME, "done": True,
                              "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ")}) + "\n"
        return Response(_stream(), mimetype="application/x-ndjson")

    return jsonify({
        "model": MODEL_NAME,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "message": {"role": "assistant", "content": response_text},
        "done": True,
    })


# ── Response generation ────────────────────────────────────────────────────────

def _extract(pattern: str, text: str, default: str = "") -> str:
    m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else default


def _list_from(text: str) -> list[str]:
    items = [i.strip().rstrip(".") for i in re.split(r"[,;]", text) if i.strip()]
    return [i for i in items if len(i) > 1][:5]


def _oxford(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _discovery_careers(user_msg: str) -> list[dict]:
    """
    Rule-based career discovery for the mock server.
    Looks for keyword signals in the user message and returns 3 career dicts.
    """
    msg = user_msg.lower()

    pool = [
        {
            "signals": ["python", "machine learning", "ml", "data", "ai", "analytics", "statistics"],
            "career": "AI Ethics Consultant",
            "description": "Your data and ML background positions you to evaluate the fairness, transparency, and societal impact of AI systems.",
            "required_skills": ["Machine Learning", "Policy Analysis", "Technical Writing", "Stakeholder Communication"],
            "required_interests": ["Artificial Intelligence", "Ethics", "Social Impact"],
            "required_hobbies": ["Reading Non-Fiction", "Volunteering"],
        },
        {
            "signals": ["python", "cloud", "devops", "automation", "infrastructure"],
            "career": "MLOps Engineer",
            "description": "Combining your coding and analytical skills, you'd excel at operationalising ML models into production pipelines.",
            "required_skills": ["Python", "Cloud Computing (AWS/GCP)", "Docker/Kubernetes", "Machine Learning", "Automation"],
            "required_interests": ["Artificial Intelligence", "Cloud Computing", "DevOps"],
            "required_hobbies": ["Open Source Contributing", "Strategy Video Games"],
        },
        {
            "signals": ["blockchain", "crypto", "web3", "defi", "finance", "trading"],
            "career": "DeFi Protocol Architect",
            "description": "Your finance and coding skills align with designing decentralised finance smart-contract ecosystems.",
            "required_skills": ["Blockchain", "Solidity", "Python", "Financial Modeling", "Cryptography"],
            "required_interests": ["Fintech", "Blockchain", "Entrepreneurship"],
            "required_hobbies": ["Cryptocurrency Trading", "Gaming"],
        },
        {
            "signals": ["design", "ux", "ui", "figma", "vr", "ar", "3d", "visual", "creative"],
            "career": "Immersive Experience Designer",
            "description": "Your design sensibility and creative drive suit crafting AR/VR environments that blend physical and digital worlds.",
            "required_skills": ["UI/UX Design", "3D Modeling", "Figma", "Unity/Unreal", "Human-Computer Interaction"],
            "required_interests": ["Virtual Reality", "Digital Art", "Human-Computer Interaction"],
            "required_hobbies": ["Gaming", "Digital Art", "Photography"],
        },
        {
            "signals": ["writing", "content", "copy", "blog", "seo", "marketing"],
            "career": "AI Content Strategist",
            "description": "Your writing talent combined with AI tools positions you to lead content strategy that scales with generative AI.",
            "required_skills": ["Copywriting", "SEO Optimization", "AI Prompt Engineering", "Brand Strategy", "Analytics"],
            "required_interests": ["Content Marketing", "Artificial Intelligence", "Brand Strategy"],
            "required_hobbies": ["Creative Writing/Blogging", "Podcast Hosting"],
        },
        {
            "signals": ["biology", "health", "medicine", "genetics", "science", "bioinformatics", "lab"],
            "career": "Precision Medicine Specialist",
            "description": "Your life science background aligns with tailoring medical treatments to individual genetic profiles.",
            "required_skills": ["Bioinformatics", "Genetics", "Statistical Modeling", "Laboratory Techniques"],
            "required_interests": ["Neuroscience", "Genetics", "Healthcare Innovation"],
            "required_hobbies": ["Scientific Reading", "Volunteering"],
        },
        {
            "signals": ["psychology", "mental health", "empathy", "counselling", "wellbeing", "therapy"],
            "career": "Digital Mental Health Architect",
            "description": "Your empathy and wellbeing focus suit designing and deploying mental health tech platforms.",
            "required_skills": ["Mental Health", "UX Research", "Data Interpretation", "Coaching"],
            "required_interests": ["Mental Health", "Healthcare Innovation", "Community Building"],
            "required_hobbies": ["Yoga", "Reading Non-Fiction"],
        },
        {
            "signals": ["marketing", "brand", "strategy", "growth", "entrepreneur", "startup"],
            "career": "Growth Hacking Strategist",
            "description": "Your marketing instincts and strategic thinking are what early-stage companies need for rapid, data-driven growth.",
            "required_skills": ["Market Research", "SEO Optimization", "Consumer Behavior", "A/B Testing", "Brand Strategy"],
            "required_interests": ["Entrepreneurship", "Consumer Behavior", "Digital Marketing"],
            "required_hobbies": ["Reading Non-Fiction", "Networking Events"],
        },
        {
            "signals": ["environment", "sustainability", "renewable", "ecology", "climate", "green"],
            "career": "Climate Tech Entrepreneur",
            "description": "Your passion for sustainability and entrepreneurial thinking positions you to lead climate-tech ventures.",
            "required_skills": ["Renewable Energy", "Sustainability Metrics", "Market Research", "Project Management"],
            "required_interests": ["Renewable Energy", "Entrepreneurship", "Climate Change Mitigation"],
            "required_hobbies": ["Gardening/Hydroponics", "Hiking"],
        },
        {
            "signals": ["security", "cybersecurity", "hacking", "network", "privacy", "pentest"],
            "career": "Zero-Trust Security Architect",
            "description": "Your security mindset and technical depth suit designing enterprise-wide zero-trust network architectures.",
            "required_skills": ["Cybersecurity", "Network Architecture", "Identity Management", "Cloud Computing (AWS/GCP)"],
            "required_interests": ["Cybersecurity", "Cloud Computing", "Data Privacy"],
            "required_hobbies": ["CTF Competitions", "Strategy Video Games"],
        },
        # generic fallbacks
        {
            "signals": [],
            "career": "Digital Transformation Consultant",
            "description": "Your diverse skill set positions you to guide organisations through technology-driven change initiatives.",
            "required_skills": ["Strategic Planning", "Project Management", "Stakeholder Communication", "Agile/Scrum"],
            "required_interests": ["Business Strategy", "Technology", "Entrepreneurship"],
            "required_hobbies": ["Reading Non-Fiction", "Traveling"],
        },
        {
            "signals": [],
            "career": "Human-Centred AI Researcher",
            "description": "Your curiosity and people-focus are ideally suited for researching how humans and AI systems interact.",
            "required_skills": ["Machine Learning", "UX Research", "Statistical Modeling", "Technical Writing"],
            "required_interests": ["Artificial Intelligence", "Human-Computer Interaction", "Social Impact"],
            "required_hobbies": ["Reading Non-Fiction", "Gaming"],
        },
        {
            "signals": [],
            "career": "Product Innovation Lead",
            "description": "Your blend of skills and curiosity makes you a natural fit for bringing novel products from idea to market.",
            "required_skills": ["Product Strategy", "Market Research", "Cross-Functional Collaboration", "Agile/Scrum"],
            "required_interests": ["Entrepreneurship", "Technology", "Consumer Behavior"],
            "required_hobbies": ["Traveling", "Strategy Video Games"],
        },
    ]

    def _score(entry):
        return sum(1 for sig in entry["signals"] if sig in msg)

    scored = sorted(pool, key=_score, reverse=True)
    seen = set()
    result = []
    for entry in scored:
        name = entry["career"]
        if name not in seen:
            seen.add(name)
            result.append({k: v for k, v in entry.items() if k != "signals"})
        if len(result) >= 3:
            break
    return result


from career_profiles_data import get_profile as _shared_get_profile

# Legacy compact DB kept only for exact-key lookups on very short names
_CAREER_PROFILE_DB: dict[str, dict] = {
    "mechanical engineer": {
        "career": "Mechanical Engineer",
        "description": "Mechanical Engineers design, analyse, and manufacture mechanical systems — from engines and robotics to HVAC and consumer products.",
        "required_skills": ["CAD/SolidWorks", "Thermodynamics", "Fluid Mechanics", "Materials Science", "Manufacturing Processes", "FEA Simulation"],
        "required_interests": ["Engineering Design", "Robotics", "Renewable Energy", "Manufacturing"],
        "required_hobbies": ["3D Printing", "Building/Tinkering", "Rock Climbing"],
    },
    "civil engineer": {
        "career": "Civil Engineer",
        "description": "Civil Engineers plan, design, and oversee construction of infrastructure — roads, bridges, dams, and buildings.",
        "required_skills": ["Structural Analysis", "AutoCAD", "Project Management", "Materials Testing", "Geotechnical Engineering", "Cost Estimation"],
        "required_interests": ["Urban Planning", "Sustainable Infrastructure", "Environmental Science"],
        "required_hobbies": ["Hiking", "Photography", "Travelling"],
    },
    "electrical engineer": {
        "career": "Electrical Engineer",
        "description": "Electrical Engineers design and develop electrical systems, from power grids to embedded electronics and control systems.",
        "required_skills": ["Circuit Design", "Embedded Systems", "MATLAB/Simulink", "Power Systems", "Signal Processing", "PCB Design"],
        "required_interests": ["Electronics", "Renewable Energy", "Automation", "IoT"],
        "required_hobbies": ["Electronics Tinkering", "Amateur Radio", "Gaming"],
    },
    "chemical engineer": {
        "career": "Chemical Engineer",
        "description": "Chemical Engineers develop processes to convert raw materials into useful products across pharmaceuticals, energy, and materials.",
        "required_skills": ["Process Design", "Thermodynamics", "Chemical Reaction Engineering", "HYSYS/Aspen", "Lab Techniques", "Safety Analysis"],
        "required_interests": ["Chemistry", "Sustainable Energy", "Pharmaceutical Research"],
        "required_hobbies": ["Cooking", "Hiking", "Reading Non-Fiction"],
    },
    "nurse": {
        "career": "Registered Nurse",
        "description": "Registered Nurses provide direct patient care, administer medications, and collaborate with medical teams to improve patient outcomes.",
        "required_skills": ["Patient Care", "Clinical Assessment", "Medical Documentation", "Medication Administration", "Empathy", "Critical Thinking"],
        "required_interests": ["Healthcare", "Mental Health", "Community Wellbeing"],
        "required_hobbies": ["Volunteering", "Yoga", "Reading"],
    },
    "doctor": {
        "career": "Physician",
        "description": "Physicians diagnose and treat illnesses, interpret diagnostic tests, and build long-term patient relationships across a medical specialty.",
        "required_skills": ["Clinical Diagnosis", "Medical Research", "Patient Communication", "Anatomy & Physiology", "Evidence-Based Medicine"],
        "required_interests": ["Medical Science", "Neuroscience", "Public Health"],
        "required_hobbies": ["Reading Non-Fiction", "Running", "Volunteering"],
    },
    "teacher": {
        "career": "Educator / Teacher",
        "description": "Educators design and deliver learning experiences that inspire students, develop critical thinking, and meet curriculum goals.",
        "required_skills": ["Curriculum Design", "Classroom Management", "Public Speaking", "Assessment Design", "Empathy", "Mentoring"],
        "required_interests": ["Education Reform", "Child Development", "Technology in Education"],
        "required_hobbies": ["Reading", "Creative Writing", "Volunteering"],
    },
    "lawyer": {
        "career": "Lawyer",
        "description": "Lawyers advise clients on legal matters, draft documents, and advocate in negotiations or court to protect their clients' interests.",
        "required_skills": ["Legal Research", "Negotiation", "Argumentation", "Contract Drafting", "Case Analysis", "Public Speaking"],
        "required_interests": ["Law & Justice", "Policy", "Ethics", "Business"],
        "required_hobbies": ["Debate", "Reading Non-Fiction", "Chess"],
    },
    "accountant": {
        "career": "Accountant",
        "description": "Accountants prepare financial records, ensure compliance, and provide strategic financial advice to individuals and organisations.",
        "required_skills": ["Financial Reporting", "Tax Compliance", "Auditing", "Excel/Spreadsheets", "Attention to Detail", "Regulatory Knowledge"],
        "required_interests": ["Finance", "Business Strategy", "Economics"],
        "required_hobbies": ["Chess", "Reading Non-Fiction", "Fantasy Sports Analytics"],
    },
    "architect": {
        "career": "Architect",
        "description": "Architects design buildings and spaces that are functional, safe, and aesthetically compelling — balancing creativity with engineering constraints.",
        "required_skills": ["Architectural Design", "AutoCAD/Revit", "Structural Knowledge", "3D Modelling", "Client Communication", "Urban Planning"],
        "required_interests": ["Architecture & Design", "Sustainability", "Urban Planning"],
        "required_hobbies": ["Sketching/Drawing", "Photography", "Travelling"],
    },
    "pilot": {
        "career": "Pilot",
        "description": "Pilots operate aircraft safely, navigate complex airspace, and make real-time decisions to protect passengers and crew.",
        "required_skills": ["Navigation", "Instrument Reading", "Emergency Procedures", "Communication", "Meteorology", "Technical Knowledge"],
        "required_interests": ["Aviation", "Engineering", "Geography"],
        "required_hobbies": ["Flight Simulation", "Hiking", "Travel"],
    },
    "chef": {
        "career": "Chef",
        "description": "Chefs create menus, lead kitchen teams, and craft culinary experiences that balance flavour, presentation, and food safety.",
        "required_skills": ["Culinary Techniques", "Menu Planning", "Food Safety", "Kitchen Management", "Creativity", "Cost Control"],
        "required_interests": ["Gastronomy", "Cultural Cuisine", "Food Science"],
        "required_hobbies": ["Cooking", "Travelling", "Food Photography"],
    },
    "journalist": {
        "career": "Journalist",
        "description": "Journalists research, write, and publish stories that inform the public, holding institutions accountable and amplifying underreported voices.",
        "required_skills": ["Investigative Research", "Writing", "Interviewing", "Fact-Checking", "Digital Publishing", "SEO"],
        "required_interests": ["Current Events", "Politics", "Social Justice", "Media"],
        "required_hobbies": ["Creative Writing/Blogging", "Podcast Hosting", "Traveling"],
    },
    "psychologist": {
        "career": "Psychologist",
        "description": "Psychologists study human behaviour and mental processes, providing assessment, therapy, and research to support mental health.",
        "required_skills": ["Psychological Assessment", "Cognitive Behavioural Therapy", "Active Listening", "Research Methods", "Empathy", "Report Writing"],
        "required_interests": ["Mental Health", "Neuroscience", "Social Justice", "Research"],
        "required_hobbies": ["Reading Non-Fiction", "Yoga", "Volunteering"],
    },
    "pharmacist": {
        "career": "Pharmacist",
        "description": "Pharmacists dispense medications, counsel patients on safe drug use, and collaborate with clinicians to optimise therapeutic outcomes.",
        "required_skills": ["Pharmacology", "Drug Interactions", "Patient Counselling", "Regulatory Compliance", "Attention to Detail"],
        "required_interests": ["Pharmaceutical Science", "Healthcare", "Chemistry"],
        "required_hobbies": ["Reading", "Hiking", "Community Volunteering"],
    },
    "veterinarian": {
        "career": "Veterinarian",
        "description": "Veterinarians diagnose and treat animals, perform surgeries, and advise pet owners on preventative care and nutrition.",
        "required_skills": ["Animal Diagnosis", "Surgical Skills", "Pharmacology", "Client Communication", "Laboratory Techniques"],
        "required_interests": ["Animal Science", "Biology", "Conservation"],
        "required_hobbies": ["Hiking", "Animal Care", "Volunteering"],
    },
    "economist": {
        "career": "Economist",
        "description": "Economists analyse data and trends to understand resource allocation, advising policy-makers and businesses on strategy.",
        "required_skills": ["Econometrics", "Statistical Modelling", "Policy Analysis", "Data Visualisation", "Research", "Report Writing"],
        "required_interests": ["Global Markets", "Policy", "Social Impact", "Finance"],
        "required_hobbies": ["Reading Non-Fiction", "Chess", "Investing"],
    },
}


def _generate_career_profile(career_name: str) -> dict:
    """
    Return a profile dict for a named career.
    Checks the shared 130+ career library first, then the legacy DB, then generic fallback.
    """
    career_lower = career_name.lower().strip()

    # 1. Shared library — 130+ careers with superior fuzzy matching
    shared = _shared_get_profile(career_name)
    if shared:
        return shared

    # 2. Legacy exact-key match
    if career_lower in _CAREER_PROFILE_DB:
        return _CAREER_PROFILE_DB[career_lower]

    # 3. Legacy keyword substring match
    for key, profile in _CAREER_PROFILE_DB.items():
        key_words = key.split()
        if any(w in career_lower for w in key_words if len(w) > 3):
            result = dict(profile)
            result["career"] = career_name.title()
            return result

    # 4. Generic last-resort fallback
    return {
        "career": career_name.title(),
        "description": f"{career_name.title()} professionals combine domain expertise with strong communication, analytical thinking, and continuous learning.",
        "required_skills": ["Analytical Thinking", "Communication", "Project Management", "Domain Expertise", "Problem Solving", "Attention to Detail"],
        "required_interests": ["Professional Development", "Innovation", "Collaboration"],
        "required_hobbies": ["Reading Non-Fiction", "Networking Events", "Traveling"],
    }


def _generate(system: str, user_msg: str) -> str:
    s = system.lower()

    # ── Career Profile (single named career lookup) ───────────────────────────
    if "career_profile" in s or "generate a career profile for" in user_msg.lower():
        career_name = re.sub(r"(?i)generate a career profile for\s*:?\s*", "", user_msg).strip()
        if not career_name:
            career_name = user_msg.strip()
        profile = _generate_career_profile(career_name)
        return json.dumps(profile)

    # ── Career Discovery ──────────────────────────────────────────────────────
    if "career_discovery" in s or "novel career" in s or "novel, emerging" in s:
        careers = _discovery_careers(user_msg)
        return json.dumps(careers)

    # ── Greeting ──────────────────────────────────────────────────────────────
    if "very start of the conversation" in s or "greet the user" in s:
        openers = [
            "Hey! I'm **PROJECT FORGE** — your Future Occupation & Role Guidance Engine.",
            "Hello! I'm **PROJECT FORGE**, your career intelligence engine.",
            "Hi! I'm **PROJECT FORGE**, here to help you find your ideal career path.",
        ]
        return (
            f"{random.choice(openers)} I match your profile against a database "
            "of 1,300 real career profiles across 50 career paths. I can help you in two ways:\n\n"
            "**A)** Discover which careers best match your skills, interests, and hobbies\n"
            "**B)** Find out what skills and traits are typically needed for a specific career you have in mind\n\n"
            "Which would you prefer? (Type **A** or **B**, or just tell me the career you're aiming for!)"
        )

    # ── Mode choice ────────────────────────────────────────────────────────────
    if "mode_choice" in s or "asking the user to choose" in s:
        msg_lower = user_msg.lower()
        wants_traits = any(w in msg_lower for w in ["b", "trait", "specific", "need", "learn", "how to"])
        if wants_traits:
            return "Which career are you aiming for? (e.g. Software Engineer, Data Scientist, Product Manager)"
        return (
            "Let's start building your profile! What are your top skills? "
            "For example: Python, Project Management, Graphic Design, or Data Analysis."
        )

    # ── Career name lookup ─────────────────────────────────────────────────────
    if "career_name" in s or "which career are you aiming" in s:
        career_raw = user_msg.strip().rstrip(".,!")
        return (
            f"Let me pull up what our dataset shows for **{career_raw}** professionals — "
            "skills, interests, and hobbies that are common in that field. "
            "Now let's also build your profile to find your best-fit careers overall!"
        )

    # ── Skills acknowledgement ─────────────────────────────────────────────────
    if "just shared their skills" in s:
        skills_raw = _extract(r"just shared their skills:\s*([^\n.]+)", system)
        skills = _list_from(skills_raw) if skills_raw else _list_from(user_msg)

        # Validate that skills look like actual professional/technical skills.
        # A "real" skill must either be multi-word OR match a known skill keyword.
        _SKILL_KEYWORDS = {
            # Programming / tech
            "python", "java", "javascript", "typescript", "sql", "html", "css",
            "react", "node", "django", "flask", "ruby", "swift", "kotlin", "go",
            "rust", "c", "cpp", "r", "matlab", "scala", "php", "bash", "git",
            "docker", "kubernetes", "aws", "azure", "gcp", "linux", "excel",
            "tableau", "powerbi", "tensorflow", "pytorch", "hadoop", "spark",
            # Professional / soft skills
            "communication", "leadership", "management", "negotiation",
            "presentation", "research", "writing", "editing", "teaching",
            "coaching", "analysis", "planning", "budgeting", "marketing",
            "sales", "accounting", "finance", "recruiting", "networking",
            "troubleshooting", "design", "illustration", "photography",
            "videography", "animation", "drawing", "painting", "music",
            "facilitation", "mentoring", "strategy", "consulting",
        }

        def _is_real_skill(sk: str) -> bool:
            sk_clean = sk.lower().strip()
            # Multi-word phrase → almost certainly a real skill
            if len(sk_clean.split()) > 1:
                return True
            # Single word must match the known skill lexicon
            return sk_clean in _SKILL_KEYWORDS

        real_skills = [sk for sk in skills if _is_real_skill(sk)]

        if not real_skills:
            return ("I didn't quite catch that — could you list your actual skills? "
                    "For example: Python, Project Management, Data Analysis, or Graphic Design.")

        highlight = real_skills[:2]
        compliments = {
            "python": "Python is huge right now",
            "machine learning": "Machine Learning opens so many doors",
            "data": "data skills are in massive demand",
            "design": "design talent is always valuable",
            "management": "project management is a universal skill",
            "communication": "strong communication sets you apart",
            "leadership": "leadership is rare and highly valued",
            "writing": "writing well is a superpower",
            "marketing": "marketing skills translate across industries",
            "java": "Java remains a powerhouse language",
            "javascript": "JavaScript is everywhere these days",
            "sql": "SQL is one of the most in-demand skills",
            "excel": "Excel proficiency is valued across every industry",
            "research": "research skills are the backbone of great decisions",
            "finance": "finance skills open doors in nearly every sector",
        }
        comment = next(
            (v for k, v in compliments.items() if any(k in sk.lower() for sk in highlight)),
            f"{highlight[0]} is a solid skill to build on"
        )
        return (
            f"Nice! {comment}. "
            f"With {_oxford(highlight)} in your toolkit, you're already in a strong position. "
            "Now — what topics or fields genuinely excite you? "
            "Think about things like Artificial Intelligence, Renewable Energy, "
            "Creative Writing, Entrepreneurship, or anything else that draws you in."
        )

    # ── Interests acknowledgement ──────────────────────────────────────────────
    if "just shared their interests" in s:
        interests_raw = _extract(r"just shared their interests:\s*([^\n.]+)", system)
        interests = _list_from(interests_raw) if interests_raw else _list_from(user_msg)
        skills_raw = _extract(r"skills in\s*([^\n.]+)", system)
        skills = _list_from(skills_raw)[:2] if skills_raw else []

        if not interests:
            return ("Got it! Last question — what are your hobbies? Things you enjoy in your free time, "
                    "like Photography, Chess, Rock Climbing, or Cooking.")

        top_interest = interests[0]
        connection = ""
        if skills:
            connection = f" That pairs really well with your {skills[0]} skills."

        return (
            f"A passion for {_oxford(interests[:2])} is really telling.{connection} "
            "People who love {top} often thrive in careers that let them explore that curiosity every day. "
            "Last question — what are your hobbies or things you enjoy in your free time? "
            "Things like Photography, Chess, Rock Climbing, Gaming, or Cooking."
        ).format(top=top_interest)

    # ── Hobbies acknowledgement ────────────────────────────────────────────────
    if "just shared their hobbies" in s:
        hobbies_raw = _extract(r"just shared their hobbies:\s*([^\n.]+)", system)
        hobbies = _list_from(hobbies_raw) if hobbies_raw else _list_from(user_msg)
        if not hobbies:
            return ("Perfect! I now have a complete picture of your profile. "
                    "Give me a moment to analyze your skills, interests, and hobbies "
                    "against our database of 1,000 career profiles...")
        hobby_comment = {
            "chess": "Chess tells me you think several moves ahead",
            "photography": "Photography shows a great eye for detail",
            "gaming": "Gaming builds strategic thinking and fast problem-solving",
            "reading": "Reading means you're always learning",
            "cooking": "Cooking shows creativity and precision",
            "rock climbing": "Rock Climbing shows persistence and a love of challenge",
            "writing": "Writing means you can express complex ideas clearly",
            "music": "Music shows discipline and creativity",
            "travel": "Travel brings adaptability and global perspective",
            "coding": "Coding as a hobby shows genuine passion for the craft",
        }
        comment = next(
            (v for k, v in hobby_comment.items() if any(k in h.lower() for h in hobbies)),
            f"{hobbies[0]} reveals something interesting about how you think"
        )
        return (
            f"{comment} — I love that. "
            "Now I have everything I need. Let me run your full profile through our career matching engine..."
        )

    # ── Career results ─────────────────────────────────────────────────────────
    if "top career matches" in s and "analyzed the user" in s:
        careers_raw = _extract(r"top career matches[^:]*:\s*([^\n]+)", system)
        careers = [c.strip() for c in careers_raw.split(",") if c.strip()][:3] if careers_raw else []
        top = careers[0].split("(")[0].strip() if careers else "your top match"
        pct = _extract(r"\((\d+)%", careers_raw) if careers_raw else "95"
        skills_raw = _extract(r"skills in\s*([^.]+)\.", system)
        skills = _list_from(skills_raw)[:2] if skills_raw else []

        skill_note = f" Your {_oxford(skills)} background is exactly what these roles look for." if skills else ""
        return (
            f"Your results are in! Based on your profile, {top} is your strongest match at {pct}%.{skill_note} "
            f"I've found {len(careers)} great fits for you overall — check the results panel on the right "
            "to see the full breakdown with match percentages and the common skills for each career."
        )

    # ── Follow-up / done state ─────────────────────────────────────────────────
    if "completed their career analysis" in s or "follow-up" in s.lower():
        careers_raw = _extract(r"top career matches[^:]*:\s*([^\n]+)", system)
        careers = [c.strip().split("(")[0].strip() for c in careers_raw.split(",")][:3] if careers_raw else []
        common_skills_raw = _extract(r"commonly involves skills:\s*([^\n.]+)", system)
        common_skills = _list_from(common_skills_raw)[:3] if common_skills_raw else []
        top = careers[0] if careers else "your top career"
        msg_lower = user_msg.lower()

        _CAREER_LIST_TRIGGERS = (
            "what careers", "which careers", "available careers", "career options",
            "career paths", "all careers", "career list", "recommended careers",
            "suggest careers", "any careers", "what jobs", "job options",
            "what can i be", "what fields",
        )
        if any(t in msg_lower for t in _CAREER_LIST_TRIGGERS):
            all_careers = (
                "Bioinformatics Specialist, Biomedical Researcher, Brand Identity Specialist, "
                "Business Intelligence Architect, Clinical Data Manager, Cloud Solutions Architect, "
                "Community Relations Manager, Corporate Trainer, Creative Director, "
                "Customer Success Director, Cybersecurity Analyst, Data Engineer, Data Scientist, "
                "Devops Engineer, Digital Marketing Strategist, Environmental Scientist, "
                "Financial Analyst, Full-Stack Developer, Human Resources Manager, "
                "Machine Learning Engineer, Management Consultant, Multimedia Animator, "
                "Product Designer, Product Manager, Quantitative Analyst, R&D Chemist, "
                "Seo Manager, Software Engineer, Talent Acquisition Specialist, Ui/Ux Designer"
            )
            top_str = f" Based on your profile, **{top}** is your strongest fit." if top != "your top career" else ""
            return (
                f"Our database covers 30 career paths: {all_careers}.{top_str} "
                "Would you like to know more about any of them? Just ask!"
            )

        if any(w in msg_lower for w in ["salary", "pay", "earn", "money", "income"]):
            return (
                f"{top} roles typically offer competitive salaries that vary widely by location, "
                "experience, and specialization. Entry-level positions usually start around $50–70K, "
                "while senior roles can exceed $120K in major tech hubs. "
                "I'd recommend checking LinkedIn Salary or Glassdoor for your specific region."
            )
        if any(w in msg_lower for w in ["skill", "learn", "study", "course", "how"]):
            skills_str = _oxford(common_skills) if common_skills else "the core technical skills for this field"
            return (
                f"To break into {top}, focus on building {skills_str}. "
                "Online platforms like Coursera, Udemy, and LinkedIn Learning have excellent courses. "
                "Building a portfolio of real projects is just as important as certifications."
            )
        if any(w in msg_lower for w in ["why", "reason", "because", "explain", "tell me more"]):
            return (
                f"Your combination of skills, interests, and hobbies creates a profile that strongly "
                f"aligns with what {top} professionals look like in our dataset. "
                "The match is based on 1,000 real career profiles — people with similar backgrounds "
                "consistently land in roles like this."
            )
        if any(w in msg_lower for w in ["other", "alternative", "different", "else"]):
            alts = careers[1:3] if len(careers) > 1 else ["related fields"]
            return (
                f"Beyond {top}, your profile also aligns well with {_oxford(alts)}. "
                "Each of these taps into different aspects of your background — "
                "the results panel shows the full breakdown with match percentages."
            )

        # Generic follow-up
        return (
            f"Great question! Based on your analysis, {top} emerged as your strongest match. "
            "The full career panel on the right has detailed breakdowns. "
            "If you'd like to explore a different profile, click 'New Chat' to start fresh."
        )

    # ── Generic fallback ───────────────────────────────────────────────────────
    return (
        "That's a great point! Tell me a bit more about yourself — "
        "your skills, interests, and hobbies help me find the best career paths for you."
    )


if __name__ == "__main__":
    port = int(os.environ.get("MOCK_OLLAMA_PORT", 11434))
    print(f"[MockOllama] Starting Ollama-compatible server on port {port}")
    print(f"[MockOllama] Model: {MODEL_NAME}")
    print(f"[MockOllama] Set OLLAMA_URL=http://localhost:{port} in your career Flask app")
    app.run(host="0.0.0.0", port=port, debug=False)
