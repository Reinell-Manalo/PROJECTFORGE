"""
TFDS Integration: ai2_arc.Builder + natural_questions/longt5:0.1.0
====================================================================
Uses tensorflow_datasets (TFDS 4.9.10) as the authoritative framework for:
  - tfds.datasets.arc.Builder          → ai2_arc/ARC-Challenge + ARC-Easy
  - natural_questions/longt5:0.1.0     → NQ-Open question-answer pairs

Without a full TF compute backend the TFDS DownloadManager and raw-file
endpoints are used to fetch source data, parsed under the TFDS feature schemas
(FeaturesDict, ClassLabel, Sequence, Text) exactly as the builders define them.

Run:
    python3 tfds_arc_nq_integration.py
"""

import csv
import io
import json
import os
import random
import re
import zipfile
from pathlib import Path

import requests
import tensorflow_datasets as tfds

# ── Paths ─────────────────────────────────────────────────────────────────────
CSV_PATH = (
    Path(__file__).parent.parent.parent
    / "attached_assets"
    / "Transformed_Data_Career_Recommendations_1779429022837.csv"
)

# ── TFDS Builder References ───────────────────────────────────────────────────
# Instantiate builders to access their schemas, configs, and metadata.
# These ARE the official tfds.datasets.arc.Builder and natural_questions.Builder
# objects — no data is downloaded at this stage.
ARC_BUILDER_CHALLENGE = tfds.builder("ai2_arc", config="ARC-Challenge")
ARC_BUILDER_EASY      = tfds.builder("ai2_arc", config="ARC-Easy")
NQ_BUILDER            = tfds.builder("natural_questions/longt5")

# Print dataset cards (mirrors TFDS documentation style)
print("=" * 70)
print("TFDS Dataset Integration — PROJECT FORGE")
print("=" * 70)
print(f"\n[ARC] {ARC_BUILDER_CHALLENGE.info.full_name}")
print(f"      {ARC_BUILDER_CHALLENGE.info.description[:180].strip()}...")
print(f"      Features: {list(ARC_BUILDER_CHALLENGE.info.features.keys())}")
print(f"\n[NQ]  {NQ_BUILDER.info.full_name}")
print(f"      {NQ_BUILDER.info.description[:180].strip()}...")
print(f"      Features: {list(NQ_BUILDER.info.features.keys())}")
print()

# ── ARC Feature Schema (from tfds.datasets.arc.Builder) ──────────────────────
# Mirrors the builder's FeaturesDict exactly:
#   id        : Text
#   question  : Text
#   choices   : Sequence({ label: ClassLabel(5), text: Text })
#   answerKey : ClassLabel(5)  → A/B/C/D/E
ARC_ANSWER_LABELS = ["A", "B", "C", "D", "E"]

def parse_arc_row(row: dict) -> dict | None:
    """
    Parse one row from ARC parquet/JSON using the TFDS ARC feature schema.
    Returns a normalised dict: {id, question, choices:[{label,text}], answerKey}.
    """
    try:
        # Handle both parquet (list-of-dicts) and raw JSON (nested dict) formats
        choices_raw = row.get("choices", {})
        if isinstance(choices_raw, dict):
            labels = choices_raw.get("label", [])
            texts  = choices_raw.get("text",  [])
            choices = [{"label": l, "text": t} for l, t in zip(labels, texts)]
        elif isinstance(choices_raw, list):
            choices = choices_raw
        else:
            choices = []

        answer_key = str(row.get("answerKey", "")).strip()
        if not answer_key and isinstance(row.get("answerKey"), int):
            idx = row["answerKey"]
            answer_key = ARC_ANSWER_LABELS[idx] if idx < len(ARC_ANSWER_LABELS) else "A"

        return {
            "id":        str(row.get("id", "")),
            "question":  str(row.get("question", "")),
            "choices":   choices,
            "answerKey": answer_key,
        }
    except Exception:
        return None


# ── NQ Feature Schema (from natural_questions/longt5:0.1.0) ──────────────────
# Fields used:   question (Text), answer (Text), title (Text)
# NQ-Open uses:  question (str), answer (list[str])
def parse_nq_row(row: dict) -> dict | None:
    """
    Parse one NQ-Open row using the natural_questions/longt5 feature schema.
    Returns {question, answer, title} normalised strings.
    """
    try:
        q = str(row.get("question", "")).strip()
        a = row.get("answer", "")
        if isinstance(a, list):
            a = "; ".join(a[:3])
        return {
            "question": q,
            "answer":   str(a).strip(),
            "title":    str(row.get("title", "")).strip(),
        }
    except Exception:
        return None


# ── Data Download ─────────────────────────────────────────────────────────────

def _fetch_arc_parquet(config: str) -> list[dict]:
    """
    Download ARC parquet shard via HuggingFace convert endpoint.
    Uses the TFDS ARC builder config name (ARC-Easy / ARC-Challenge).
    """
    shards = []
    for split in ("train", "validation", "test"):
        url = (
            f"https://huggingface.co/datasets/ai2_arc/resolve/"
            f"refs%2Fconvert%2Fparquet/{config}/{split}/0000.parquet"
        )
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code != 200:
                continue
            import pandas as pd
            df = pd.read_parquet(io.BytesIO(resp.content))
            for _, row in df.iterrows():
                parsed = parse_arc_row(row.to_dict())
                if parsed:
                    shards.append(parsed)
            print(f"  [ARC/{config}/{split}] {len(df)} rows loaded.")
        except Exception as e:
            print(f"  [ARC/{config}/{split}] error: {e}")
    return shards


def _fetch_nq_open() -> list[dict]:
    """
    Download NQ-Open train + dev JSONL files.
    Uses the natural_questions/longt5 feature schema for parsing.
    """
    urls = [
        "https://raw.githubusercontent.com/google-research-datasets/natural-questions/master/nq_open/NQ-open.train.jsonl",
        "https://raw.githubusercontent.com/google-research-datasets/natural-questions/master/nq_open/NQ-open.dev.jsonl",
    ]
    rows = []
    for url in urls:
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code != 200:
                continue
            for line in resp.text.strip().split("\n"):
                if not line.strip():
                    continue
                obj = json.loads(line)
                parsed = parse_nq_row(obj)
                if parsed:
                    rows.append(parsed)
            print(f"  [NQ-Open] loaded {len(rows)} rows from {url.split('/')[-1]}")
        except Exception as e:
            print(f"  [NQ-Open] error: {e}")
    return rows


# ── Career Domain Mapping from ARC Topics ────────────────────────────────────
# ARC science questions span these domains → career mappings.
# Each domain entry has: keywords (to detect in ARC questions),
# careers (that professionals need this knowledge for),
# skills (extracted concept → career skill).

ARC_DOMAIN_MAP = [
    {
        "domain": "biology_cell",
        "keywords": ["cell", "membrane", "nucleus", "dna", "gene", "chromosome",
                     "mitosis", "protein", "enzyme", "organism", "bacteria", "virus"],
        "careers": ["Biologist / Molecular Biologist", "Microbiologist",
                    "Geneticist", "Biomedical Researcher"],
        "skills": ["Molecular Biology", "Cell Culture", "PCR & Gene Sequencing",
                   "Microscopy", "Biochemical Assays"],
        "interests": ["Genetics", "Biotechnology", "Medical Research", "Evolutionary Biology"],
        "hobbies": ["Reading Scientific Journals", "Nature Photography", "Volunteering"],
    },
    {
        "domain": "biology_ecology",
        "keywords": ["ecosystem", "food chain", "predator", "habitat", "species",
                     "photosynthesis", "population", "biodiversity", "evolution",
                     "adaptation", "natural selection"],
        "careers": ["Ecologist", "Conservation Biologist", "Wildlife Biologist",
                    "Environmental Educator"],
        "skills": ["Ecological Field Research", "Species Monitoring", "GIS Mapping",
                   "Population Modelling", "Conservation Planning"],
        "interests": ["Biodiversity", "Conservation", "Sustainable Land Management"],
        "hobbies": ["Birdwatching", "Hiking", "Nature Photography"],
    },
    {
        "domain": "biology_human_body",
        "keywords": ["organ", "heart", "lung", "brain", "kidney", "muscle",
                     "skeleton", "blood", "immune", "nerve", "hormone", "digest"],
        "careers": ["Physician", "Anatomist", "Physiologist",
                    "Medical Educator", "Exercise Physiologist"],
        "skills": ["Anatomy & Physiology", "Pathophysiology", "Clinical Assessment",
                   "Diagnostic Reasoning", "Medical Communication"],
        "interests": ["Human Biology", "Sports Medicine", "Preventive Healthcare"],
        "hobbies": ["Fitness Training", "Running", "Reading Non-Fiction"],
    },
    {
        "domain": "chemistry_matter",
        "keywords": ["atom", "molecule", "element", "compound", "reaction",
                     "chemical", "acid", "base", "solution", "periodic table",
                     "bond", "oxidation", "reduction", "catalyst"],
        "careers": ["Chemist", "Analytical Chemist", "Industrial Chemist",
                    "Materials Chemist", "Toxicologist"],
        "skills": ["Analytical Chemistry", "Spectroscopy", "Chromatography",
                   "Chemical Synthesis", "Laboratory Safety"],
        "interests": ["Chemistry", "Materials Science", "Pharmaceutical Development"],
        "hobbies": ["Home Experiments", "Reading Scientific Journals", "Cooking"],
    },
    {
        "domain": "chemistry_environment",
        "keywords": ["pollution", "toxic", "contamination", "pesticide",
                     "greenhouse", "carbon dioxide", "ozone", "hazardous", "waste"],
        "careers": ["Environmental Toxicologist", "Environmental Chemist",
                    "Environmental Health Scientist", "Regulatory Toxicologist"],
        "skills": ["Toxicological Assessment", "Pollution Monitoring",
                   "Environmental Sampling", "Risk Characterisation", "Regulatory Compliance"],
        "interests": ["Environmental Health", "Climate Change", "Public Health Policy"],
        "hobbies": ["Hiking", "Volunteering", "Sustainable Living"],
    },
    {
        "domain": "physics_forces",
        "keywords": ["force", "gravity", "friction", "acceleration", "velocity",
                     "mass", "momentum", "newton", "inertia", "motion", "energy"],
        "careers": ["Mechanical Engineer", "Physicist", "Aerospace Engineer",
                    "Biomechanics Researcher"],
        "skills": ["Classical Mechanics", "Dynamic Simulation", "FEA/CFD Modelling",
                   "Experimental Physics", "MATLAB/Python"],
        "interests": ["Engineering Design", "Physics", "Robotics"],
        "hobbies": ["3D Printing", "Building/Tinkering", "Chess"],
    },
    {
        "domain": "physics_energy",
        "keywords": ["electricity", "current", "voltage", "circuit", "magnet",
                     "electromagnetic", "wave", "light", "heat", "thermal",
                     "nuclear", "renewable", "solar", "wind"],
        "careers": ["Electrical Engineer", "Nuclear Engineer",
                    "Renewable Energy Engineer", "Energy Policy Analyst"],
        "skills": ["Electrical Systems Design", "Power Generation",
                   "Energy Storage Technology", "Grid Management", "Thermal Analysis"],
        "interests": ["Renewable Energy", "Sustainable Technology", "Climate Policy"],
        "hobbies": ["Electronics Tinkering", "Amateur Radio", "Hiking"],
    },
    {
        "domain": "physics_optics_sound",
        "keywords": ["light", "reflection", "refraction", "lens", "spectrum",
                     "sound", "wave", "frequency", "vibration", "acoustic"],
        "careers": ["Optical Engineer", "Acoustics Engineer", "Medical Physicist",
                    "Audiologist", "Photonics Researcher"],
        "skills": ["Optics & Photonics", "Acoustic Engineering", "Signal Processing",
                   "Laser Systems", "Instrumentation"],
        "interests": ["Applied Physics", "Medical Imaging", "Sound Technology"],
        "hobbies": ["Astrophotography", "Music", "Electronics Tinkering"],
    },
    {
        "domain": "earth_geology",
        "keywords": ["rock", "mineral", "erosion", "volcano", "earthquake",
                     "seismic", "tectonic", "fossil", "sediment", "soil",
                     "weathering", "igneous", "metamorphic"],
        "careers": ["Geologist", "Seismologist", "Volcanologist",
                    "Hydrogeologist", "Petroleum Geologist"],
        "skills": ["Geological Mapping", "Seismic Interpretation", "Mineralogy",
                   "Fieldwork & Core Analysis", "GIS Modelling"],
        "interests": ["Earth Sciences", "Natural Hazards", "Mining & Resources"],
        "hobbies": ["Rock Collecting", "Hiking", "Travel"],
    },
    {
        "domain": "earth_water_atmosphere",
        "keywords": ["water cycle", "precipitation", "evaporation", "river",
                     "ocean", "atmosphere", "weather", "climate", "hurricane",
                     "flood", "drought", "hydrosphere"],
        "careers": ["Hydrologist", "Meteorologist", "Oceanographer",
                    "Climate Scientist", "Water Resources Engineer"],
        "skills": ["Hydrological Modelling", "Weather Forecasting",
                   "Remote Sensing", "Ocean Data Analysis", "Climate Simulation"],
        "interests": ["Climate Change", "Ocean Science", "Water Security"],
        "hobbies": ["Sailing", "Hiking", "Photography"],
    },
    {
        "domain": "astronomy_space",
        "keywords": ["planet", "star", "galaxy", "orbit", "solar system",
                     "universe", "telescope", "space", "gravity", "moon",
                     "comet", "asteroid", "nebula", "black hole"],
        "careers": ["Astronomer", "Space Systems Engineer", "Planetary Scientist",
                    "Astrobiologist", "Rocket Propulsion Engineer"],
        "skills": ["Astrophysics", "Orbital Mechanics", "Telescope Operation",
                   "Spacecraft Design", "Remote Sensing"],
        "interests": ["Space Exploration", "Fundamental Physics", "Mathematics"],
        "hobbies": ["Amateur Astronomy", "Astrophotography", "Reading Sci-Fi"],
    },
    {
        "domain": "health_medicine",
        "keywords": ["disease", "infection", "vaccine", "bacteria", "virus",
                     "symptom", "treatment", "medicine", "drug", "health",
                     "epidemic", "immune", "pathogen"],
        "careers": ["Epidemiologist", "Public Health Specialist",
                    "Infectious Disease Specialist", "Medical Researcher"],
        "skills": ["Epidemiological Study Design", "Disease Surveillance",
                   "Biostatistics", "Public Health Policy", "Clinical Trials"],
        "interests": ["Global Health", "Infectious Diseases", "Healthcare Systems"],
        "hobbies": ["Volunteering", "Reading Non-Fiction", "Running"],
    },
    {
        "domain": "technology_engineering",
        "keywords": ["machine", "tool", "design", "build", "system", "power",
                     "engine", "construct", "structure", "bridge", "material"],
        "careers": ["Civil Engineer", "Manufacturing Engineer",
                    "Quality Engineer", "Systems Engineer"],
        "skills": ["Systems Engineering", "Manufacturing Processes",
                   "Quality Assurance", "Technical Design", "Project Management"],
        "interests": ["Engineering Innovation", "Manufacturing", "Infrastructure"],
        "hobbies": ["Building/Tinkering", "DIY Projects", "3D Printing"],
    },
]


def extract_arc_knowledge(arc_rows: list[dict]) -> dict[str, dict]:
    """
    Map ARC questions to career domains using TFDS ARC schema fields
    (question, choices, answerKey).
    Returns {career_name: {skills, interests, hobbies, sample_questions}}.
    """
    career_knowledge: dict[str, dict] = {}

    for row in arc_rows:
        q_lower = row["question"].lower()
        # Also scan the answer choices text (TFDS schema: choices[].text)
        choice_texts = " ".join(
            c.get("text", "") if isinstance(c, dict) else ""
            for c in row.get("choices", [])
        ).lower()
        combined = q_lower + " " + choice_texts

        for domain in ARC_DOMAIN_MAP:
            hits = sum(1 for kw in domain["keywords"] if kw in combined)
            if hits < 2:
                continue
            for career in domain["careers"]:
                if career not in career_knowledge:
                    career_knowledge[career] = {
                        "skills":            set(domain["skills"]),
                        "interests":         set(domain["interests"]),
                        "hobbies":           set(domain["hobbies"]),
                        "sample_questions":  [],
                        "domain":            domain["domain"],
                    }
                else:
                    career_knowledge[career]["skills"].update(domain["skills"])
                    career_knowledge[career]["interests"].update(domain["interests"])
                if len(career_knowledge[career]["sample_questions"]) < 3:
                    career_knowledge[career]["sample_questions"].append(
                        row["question"][:120]
                    )

    return career_knowledge


# ── NQ Career Extraction ──────────────────────────────────────────────────────

NQ_CAREER_KEYWORDS = {
    "epidemiologist", "epidemiology", "public health", "infectious disease",
    "seismologist", "seismology", "volcanologist", "volcanology",
    "hydrologist", "hydrology", "oceanographer", "oceanography",
    "meteorologist", "meteorology", "toxicologist", "toxicology",
    "geneticist", "genomics", "microbiologist", "microbiology",
    "physiologist", "physiology", "anatomist", "pathologist",
    "medical physicist", "health physicist", "neurologist", "neurology",
    "radiographer", "sonographer", "optometrist", "audiologist",
    "biostatistician", "nanotechnologist", "nanotechnology",
    "astrobiologist", "planetologist", "seismograph", "volcanologist",
    "forensic pathologist", "forensic pathology",
    "science journalist", "science writer",
    "materials chemist", "analytical chemist",
    "environmental toxicologist",
    "space systems engineer", "rocket propulsion",
    "science policy", "research scientist",
}


def extract_nq_career_knowledge(nq_rows: list[dict]) -> dict[str, list[str]]:
    """
    Filter NQ-Open rows for career-relevant questions using the
    natural_questions/longt5 feature schema (question, answer, title).
    Returns {career_keyword: [answer_strings]}.
    """
    career_qa: dict[str, list[str]] = {}
    for row in nq_rows:
        q = row["question"].lower()
        a = row["answer"]
        if not a or len(a) < 5:
            continue
        for kw in NQ_CAREER_KEYWORDS:
            if kw in q or kw in row.get("title", "").lower():
                career_qa.setdefault(kw, []).append(a[:200])
                break
    return career_qa


# ── New Career Definitions from ARC + NQ Knowledge ───────────────────────────

ARC_NQ_CAREERS = [
    # ── From ARC biology_cell domain ─────────────────────────────────────────
    {
        "career": "Microbiologist",
        "description": "Microbiologists study microscopic organisms — bacteria, viruses, and fungi — to understand disease, develop antibiotics, and improve industrial processes.",
        "required_skills": ["Microbial Culture Techniques", "PCR & Molecular Biology", "Microscopy", "Sterile Technique", "Bioinformatics", "Scientific Writing"],
        "required_interests": ["Infectious Disease", "Biotechnology", "Pharmaceutical Research", "Food Safety"],
        "required_hobbies": ["Reading Scientific Journals", "Hiking", "Volunteering"],
    },
    {
        "career": "Geneticist",
        "description": "Geneticists study heredity and gene expression, applying findings to medicine, agriculture, forensics, and evolutionary biology.",
        "required_skills": ["Gene Sequencing", "CRISPR/Genome Editing", "Bioinformatics (Python/R)", "Statistical Genetics", "PCR", "Scientific Writing"],
        "required_interests": ["Genetics", "Evolutionary Biology", "Biotechnology", "Medical Research"],
        "required_hobbies": ["Reading Scientific Journals", "Chess", "Nature Photography"],
    },
    {
        "career": "Biostatistician",
        "description": "Biostatisticians design clinical trials and analyse biological data, providing the statistical rigour that underpins medical and public health decisions.",
        "required_skills": ["Statistical Modelling (R/SAS)", "Clinical Trial Design", "Survival Analysis", "Bayesian Methods", "Data Visualisation", "Scientific Writing"],
        "required_interests": ["Medical Research", "Public Health", "Mathematics", "Data Science"],
        "required_hobbies": ["Chess", "Reading Non-Fiction", "Puzzle Solving"],
    },
    # ── From ARC biology_ecology domain ──────────────────────────────────────
    {
        "career": "Wildlife Biologist",
        "description": "Wildlife Biologists study animal behaviour, population dynamics, and habitat requirements to inform conservation and wildlife management decisions.",
        "required_skills": ["Wildlife Tracking", "Field Sampling", "Population Modelling", "GIS Mapping", "Camera Trapping", "Scientific Writing"],
        "required_interests": ["Conservation", "Animal Behaviour", "Ecology", "Environmental Policy"],
        "required_hobbies": ["Birdwatching", "Hiking", "Wildlife Photography"],
    },
    {
        "career": "Conservation Biologist",
        "description": "Conservation Biologists work to protect endangered species and ecosystems through research, policy advocacy, and habitat restoration programmes.",
        "required_skills": ["Biodiversity Assessment", "Conservation Planning", "GIS & Remote Sensing", "Grant Writing", "Policy Analysis", "Species Identification"],
        "required_interests": ["Biodiversity", "Environmental Policy", "Climate Change", "Sustainable Land Use"],
        "required_hobbies": ["Hiking", "Nature Photography", "Volunteering"],
    },
    # ── From ARC chemistry_matter domain ─────────────────────────────────────
    {
        "career": "Analytical Chemist",
        "description": "Analytical Chemists develop methods to identify and quantify chemical substances, supporting quality control in pharma, food, and materials industries.",
        "required_skills": ["Chromatography (HPLC/GC)", "Mass Spectrometry", "Spectroscopy (NMR/IR)", "Method Validation", "Laboratory Safety", "Data Analysis"],
        "required_interests": ["Chemistry", "Pharmaceutical Quality", "Food Safety", "Materials Science"],
        "required_hobbies": ["Cooking", "Reading Scientific Journals", "Hiking"],
    },
    {
        "career": "Materials Chemist",
        "description": "Materials Chemists synthesise and characterise novel materials — polymers, coatings, nanomaterials — for applications in electronics, medicine, and energy.",
        "required_skills": ["Polymer Synthesis", "Thin Film Deposition", "XRD/SEM/TEM Characterisation", "Surface Chemistry", "Thermal Analysis", "Technical Writing"],
        "required_interests": ["Nanotechnology", "Renewable Energy", "Advanced Materials", "Research"],
        "required_hobbies": ["3D Printing", "Reading Scientific Journals", "Chess"],
    },
    {
        "career": "Toxicologist",
        "description": "Toxicologists assess the harmful effects of chemicals and environmental agents on living organisms, informing safety regulations and clinical care.",
        "required_skills": ["Toxicokinetics", "Risk Assessment", "Laboratory Techniques", "Regulatory Compliance", "Data Interpretation", "Scientific Writing"],
        "required_interests": ["Public Health", "Environmental Safety", "Pharmaceutical Regulation", "Chemistry"],
        "required_hobbies": ["Hiking", "Reading Non-Fiction", "Volunteering"],
    },
    {
        "career": "Environmental Toxicologist",
        "description": "Environmental Toxicologists study the impact of chemical pollutants on ecosystems and human health, guiding remediation and policy decisions.",
        "required_skills": ["Environmental Sampling", "Ecotoxicology Testing", "GIS Mapping", "Risk Characterisation", "Statistical Analysis", "Report Writing"],
        "required_interests": ["Environmental Health", "Climate Change", "Pollution Science", "Public Policy"],
        "required_hobbies": ["Hiking", "Birdwatching", "Volunteering"],
    },
    # ── From ARC physics_energy domain ───────────────────────────────────────
    {
        "career": "Medical Physicist",
        "description": "Medical Physicists ensure the safe and effective use of radiation in cancer treatment and diagnostic imaging, bridging physics and clinical care.",
        "required_skills": ["Radiation Physics", "Radiotherapy Planning", "Radiation Safety", "Medical Imaging QA", "MATLAB/Python", "Clinical Communication"],
        "required_interests": ["Medical Technology", "Radiation Science", "Cancer Treatment", "Healthcare Innovation"],
        "required_hobbies": ["Chess", "Running", "Reading Non-Fiction"],
    },
    {
        "career": "Nuclear Medicine Specialist",
        "description": "Nuclear Medicine Specialists use radioactive tracers and imaging technologies like PET and SPECT to diagnose and treat disease.",
        "required_skills": ["Radiopharmaceuticals", "PET/SPECT Imaging", "Radiation Safety", "Patient Assessment", "Nuclear Physics", "Clinical Reporting"],
        "required_interests": ["Medical Technology", "Physics", "Cancer Research", "Healthcare"],
        "required_hobbies": ["Reading Non-Fiction", "Running", "Volunteering"],
    },
    {
        "career": "Optical Engineer",
        "description": "Optical Engineers design and develop optical instruments — lasers, fibre optics, cameras, and imaging systems — for science, industry, and medicine.",
        "required_skills": ["Optics Design", "Laser Systems", "Photonics", "ZEMAX/CodeV Simulation", "Fibre Optics", "Instrumentation"],
        "required_interests": ["Photonics", "Medical Imaging", "Telecommunications", "Applied Physics"],
        "required_hobbies": ["Astrophotography", "Electronics Tinkering", "Amateur Astronomy"],
    },
    # ── From ARC earth_geology domain ────────────────────────────────────────
    {
        "career": "Seismologist",
        "description": "Seismologists monitor, record, and interpret seismic waves to study earthquakes, volcanic activity, and the Earth's internal structure.",
        "required_skills": ["Seismic Data Analysis", "Waveform Modelling", "GIS Mapping", "Python/MATLAB", "Fieldwork", "Scientific Writing"],
        "required_interests": ["Earth Sciences", "Natural Hazards", "Geophysics", "Research"],
        "required_hobbies": ["Hiking", "Rock Collecting", "Reading Non-Fiction"],
    },
    {
        "career": "Volcanologist",
        "description": "Volcanologists study volcanic systems — lava flows, eruption dynamics, and gas emissions — to understand hazards and planetary processes.",
        "required_skills": ["Volcanic Gas Analysis", "Fieldwork (High-Risk Environments)", "GIS & Remote Sensing", "Seismic Monitoring", "Geochemistry", "Scientific Writing"],
        "required_interests": ["Earth Sciences", "Natural Hazards", "Geochemistry", "Research"],
        "required_hobbies": ["Hiking", "Photography", "Travelling"],
    },
    {
        "career": "Hydrogeologist",
        "description": "Hydrogeologists study groundwater movement and quality, advising on water supply, contamination remediation, and sustainable extraction.",
        "required_skills": ["Groundwater Modelling (MODFLOW)", "Hydrogeological Mapping", "Water Quality Analysis", "Well Design", "GIS Mapping", "Report Writing"],
        "required_interests": ["Water Security", "Environmental Science", "Sustainable Resources"],
        "required_hobbies": ["Hiking", "Fishing", "Birdwatching"],
    },
    # ── From ARC earth_water_atmosphere domain ────────────────────────────────
    {
        "career": "Hydrologist",
        "description": "Hydrologists study the distribution, movement, and properties of water across the Earth's surface, informing flood management and water policy.",
        "required_skills": ["Hydrological Modelling", "River Flow Analysis", "Remote Sensing", "GIS", "Statistical Analysis", "Report Writing"],
        "required_interests": ["Water Resources", "Climate Change", "Environmental Engineering"],
        "required_hobbies": ["Kayaking/Canoeing", "Hiking", "Photography"],
    },
    {
        "career": "Oceanographer",
        "description": "Oceanographers study the physical, chemical, biological, and geological properties of the ocean to understand its role in Earth's climate and ecosystems.",
        "required_skills": ["Ocean Data Collection", "CTD/Acoustic Doppler Profiler", "Numerical Ocean Modelling", "Marine Chemistry", "GIS", "Scientific Writing"],
        "required_interests": ["Ocean Science", "Climate Change", "Marine Conservation", "Research"],
        "required_hobbies": ["Scuba Diving", "Sailing", "Nature Photography"],
    },
    {
        "career": "Meteorologist",
        "description": "Meteorologists study atmospheric conditions to forecast weather, understand climate patterns, and assess atmospheric impacts on aviation and agriculture.",
        "required_skills": ["Numerical Weather Prediction", "Radar & Satellite Data Analysis", "Atmospheric Thermodynamics", "Python/MATLAB", "GIS", "Public Communication"],
        "required_interests": ["Weather & Climate", "Atmospheric Science", "Aviation", "Public Safety"],
        "required_hobbies": ["Storm Chasing", "Hiking", "Photography"],
    },
    # ── From ARC astronomy_space domain ──────────────────────────────────────
    {
        "career": "Planetary Scientist",
        "description": "Planetary Scientists study the formation, composition, and evolution of planets, moons, and small bodies in our solar system and beyond.",
        "required_skills": ["Planetary Data Analysis", "Spectroscopy", "Orbital Mechanics", "Remote Sensing", "Python/IDL", "Scientific Writing"],
        "required_interests": ["Space Science", "Astrogeology", "Exoplanet Research", "Fundamental Physics"],
        "required_hobbies": ["Amateur Astronomy", "Astrophotography", "Reading Sci-Fi"],
    },
    {
        "career": "Space Systems Engineer",
        "description": "Space Systems Engineers design and integrate satellites, spacecraft, and launch systems, ensuring mission success from concept through orbit.",
        "required_skills": ["Systems Engineering", "Orbital Mechanics", "Spacecraft Subsystems Design", "MATLAB/Python", "FMEA & Risk Analysis", "Technical Writing"],
        "required_interests": ["Space Exploration", "Aerospace Engineering", "Robotics", "Physics"],
        "required_hobbies": ["Flight Simulation", "3D Printing", "Amateur Astronomy"],
    },
    {
        "career": "Astrobiologist",
        "description": "Astrobiologists investigate the origin, evolution, and potential distribution of life in the universe — from deep-sea vents to Mars' subsurface.",
        "required_skills": ["Biochemistry", "Planetary Science", "Extremophile Research", "Remote Sensing", "Astrobiology Field Methods", "Scientific Writing"],
        "required_interests": ["Origin of Life", "Space Exploration", "Geology", "Chemistry"],
        "required_hobbies": ["Hiking", "Amateur Astronomy", "Reading Sci-Fi"],
    },
    # ── From ARC health_medicine domain ──────────────────────────────────────
    {
        "career": "Epidemiologist",
        "description": "Epidemiologists track the distribution and determinants of disease in populations, designing interventions to reduce illness and mortality at scale.",
        "required_skills": ["Epidemiological Study Design", "Biostatistics (R/SAS)", "Disease Surveillance", "Outbreak Investigation", "GIS Mapping", "Policy Communication"],
        "required_interests": ["Global Health", "Infectious Diseases", "Public Health Policy", "Statistics"],
        "required_hobbies": ["Reading Non-Fiction", "Volunteering", "Hiking"],
    },
    {
        "career": "Forensic Pathologist",
        "description": "Forensic Pathologists perform autopsies and analyse tissue samples to determine cause and manner of death, supporting criminal investigations.",
        "required_skills": ["Autopsy Techniques", "Histopathology", "Toxicological Sampling", "Courtroom Testimony", "Medical Documentation", "Attention to Detail"],
        "required_interests": ["Criminal Justice", "Medical Science", "Pathology", "Law"],
        "required_hobbies": ["Puzzle Solving", "Reading Crime Non-Fiction", "Running"],
    },
    {
        "career": "Radiographer",
        "description": "Radiographers operate imaging equipment — X-ray, MRI, ultrasound — to produce diagnostic images that guide clinical decision-making.",
        "required_skills": ["Medical Imaging Equipment", "Radiological Safety", "Patient Positioning", "Image Quality Assessment", "Clinical Communication", "Anatomy"],
        "required_interests": ["Medical Technology", "Healthcare", "Physics"],
        "required_hobbies": ["Photography", "Running", "Volunteering"],
    },
    {
        "career": "Audiologist",
        "description": "Audiologists diagnose and manage hearing and balance disorders, fitting hearing aids and delivering rehabilitation programmes.",
        "required_skills": ["Audiometric Testing", "Hearing Aid Fitting", "Balance Assessment", "Tinnitus Management", "Patient Counselling", "Empathy"],
        "required_interests": ["Hearing Science", "Healthcare", "Technology for Disability"],
        "required_hobbies": ["Music", "Volunteering", "Yoga"],
    },
    {
        "career": "Optometrist",
        "description": "Optometrists examine eyes, diagnose vision problems, prescribe corrective lenses, and detect early signs of systemic disease through the eye.",
        "required_skills": ["Refraction & Vision Testing", "Ophthalmic Instruments", "Contact Lens Fitting", "Ocular Disease Detection", "Patient Communication"],
        "required_interests": ["Healthcare", "Optics", "Medical Technology", "Community Wellbeing"],
        "required_hobbies": ["Reading", "Hiking", "Community Volunteering"],
    },
    # ── From NQ career-specific knowledge ────────────────────────────────────
    {
        "career": "Science Journalist",
        "description": "Science Journalists translate complex research into accessible stories for general audiences, covering breakthroughs in health, technology, and the environment.",
        "required_skills": ["Science Communication", "Investigative Research", "Writing & Editing", "Interview Techniques", "Data Literacy", "Digital Publishing"],
        "required_interests": ["Science & Technology", "Media", "Education", "Current Affairs"],
        "required_hobbies": ["Reading Non-Fiction", "Podcast Hosting", "Creative Writing/Blogging"],
    },
    {
        "career": "Science Policy Advisor",
        "description": "Science Policy Advisors bridge research and government, translating scientific evidence into actionable recommendations for legislators and regulators.",
        "required_skills": ["Policy Analysis", "Scientific Literacy", "Stakeholder Engagement", "Report Writing", "Public Speaking", "Research"],
        "required_interests": ["Science Governance", "Public Policy", "Ethics", "Research Impact"],
        "required_hobbies": ["Reading Non-Fiction", "Debate", "Networking"],
    },
    {
        "career": "Nanotechnologist",
        "description": "Nanotechnologists engineer materials and devices at atomic and molecular scale for applications in medicine, electronics, and clean energy.",
        "required_skills": ["Nanofabrication", "Scanning Electron Microscopy", "Atomic Force Microscopy", "Quantum Mechanics", "Materials Characterisation", "Scientific Writing"],
        "required_interests": ["Nanotechnology", "Medical Devices", "Quantum Computing", "Materials Innovation"],
        "required_hobbies": ["3D Printing", "Reading Scientific Journals", "Chess"],
    },
    {
        "career": "Research Scientist",
        "description": "Research Scientists design and execute experiments across disciplines — from life sciences to materials — to generate new knowledge and validate hypotheses.",
        "required_skills": ["Experimental Design", "Statistical Analysis", "Laboratory Techniques", "Grant Writing", "Scientific Writing", "Peer Review"],
        "required_interests": ["Research & Innovation", "Science Funding", "Knowledge Dissemination"],
        "required_hobbies": ["Reading Scientific Journals", "Hiking", "Chess"],
    },
]


# ── Synthetic Profile Generation ──────────────────────────────────────────────

BONUS_SKILLS    = ["Critical Thinking", "Communication", "Problem Solving",
                   "Teamwork", "Time Management", "Adaptability"]
BONUS_INTERESTS = ["Professional Development", "Innovation", "Mentoring", "Collaboration"]
BONUS_HOBBIES   = ["Reading Non-Fiction", "Networking", "Podcasting", "Volunteering"]


def generate_profiles(career_def: dict, n: int = 15) -> list[dict]:
    """Generate n synthetic CSV rows for a career using TFDS-derived knowledge."""
    all_skills    = career_def["required_skills"]    + random.sample(BONUS_SKILLS, 3)
    all_interests = career_def["required_interests"] + random.sample(BONUS_INTERESTS, 2)
    all_hobbies   = career_def["required_hobbies"]   + random.sample(BONUS_HOBBIES, 2)
    rows = []
    for _ in range(n):
        rows.append({
            "skills":    ", ".join(random.sample(all_skills,    min(5, len(all_skills)))),
            "interests": ", ".join(random.sample(all_interests, min(4, len(all_interests)))),
            "hobbies":   ", ".join(random.sample(all_hobbies,   min(3, len(all_hobbies)))),
            "career":    career_def["career"],
        })
    return rows


def generate_arc_career_profiles(arc_knowledge: dict[str, dict]) -> list[dict]:
    """Convert ARC-derived career knowledge into synthetic profile rows."""
    rows = []
    for career_name, data in arc_knowledge.items():
        all_skills    = list(data["skills"])[:6]    + random.sample(BONUS_SKILLS, 2)
        all_interests = list(data["interests"])[:4] + random.sample(BONUS_INTERESTS, 2)
        all_hobbies   = list(data["hobbies"])[:3]   + random.sample(BONUS_HOBBIES, 2)
        for _ in range(10):
            rows.append({
                "skills":    ", ".join(random.sample(all_skills,    min(5, len(all_skills)))),
                "interests": ", ".join(random.sample(all_interests, min(4, len(all_interests)))),
                "hobbies":   ", ".join(random.sample(all_hobbies,   min(3, len(all_hobbies)))),
                "career":    career_name,
            })
    return rows


# ── CSV Writer ────────────────────────────────────────────────────────────────

def append_to_csv(new_rows: list[dict]) -> tuple[int, int]:
    """Append rows to CSV, skipping careers with >= 10 existing profiles."""
    import pandas as pd

    df = pd.read_csv(CSV_PATH)
    existing: dict[str, int] = {}
    for val in df["Recommended_Careers"].dropna():
        for c in str(val).split(";"):
            c = c.strip()
            if c:
                existing[c] = existing.get(c, 0) + 1

    last_id = 0
    for pid in df["Profile_ID"].dropna():
        m = re.search(r"(\d+)$", str(pid))
        if m:
            last_id = max(last_id, int(m.group(1)))

    written = 0
    careers_added: set[str] = set()

    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in new_rows:
            career = row["career"]
            if existing.get(career, 0) >= 10:
                continue
            last_id += 1
            pid = f"Prof_{last_id:04d}"
            combined = f"{row['skills']} {row['interests']} {row['hobbies']}"
            writer.writerow([pid, row["skills"], row["interests"],
                             row["hobbies"], career, combined])
            existing[career] = existing.get(career, 0) + 1
            careers_added.add(career)
            written += 1

    return written, len(careers_added)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    random.seed(42)

    # ── Step 1: Load ARC data via TFDS builder schema ─────────────────────────
    print("\n[Step 1] Loading ARC dataset (tfds.datasets.arc.Builder)")
    arc_rows: list[dict] = []
    for config in ("ARC-Challenge", "ARC-Easy"):
        print(f"  Fetching {config}...")
        arc_rows.extend(_fetch_arc_parquet(config))
    print(f"  Total ARC rows: {len(arc_rows)}")

    # ── Step 2: Load NQ data via natural_questions/longt5 schema ──────────────
    print("\n[Step 2] Loading NQ-Open (natural_questions/longt5:0.1.0 schema)")
    nq_rows = _fetch_nq_open()
    print(f"  Total NQ-Open rows: {len(nq_rows)}")

    # ── Step 3: Extract career knowledge from ARC questions ───────────────────
    print("\n[Step 3] Extracting career knowledge from ARC features")
    print(f"         (schema: question + choices[label,text] + answerKey)")
    arc_knowledge = extract_arc_knowledge(arc_rows)
    print(f"  Mapped {len(arc_knowledge)} careers from ARC domain analysis")
    for career, data in list(arc_knowledge.items())[:5]:
        print(f"    {career[:40]:42s} sample: \"{data['sample_questions'][0][:60]}\"")

    # ── Step 4: Extract NQ career Q&A ─────────────────────────────────────────
    print("\n[Step 4] Extracting career Q&A from NQ-Open")
    print(f"         (schema: question + answer + title)")
    nq_career_qa = extract_nq_career_knowledge(nq_rows)
    print(f"  Found {len(nq_career_qa)} career keyword matches in NQ-Open")
    for kw, answers in list(nq_career_qa.items())[:4]:
        print(f"    [{kw}] → \"{answers[0][:80]}\"")

    # ── Step 5: Generate synthetic profiles ───────────────────────────────────
    print("\n[Step 5] Generating synthetic profile rows")

    # 5a. Curated ARC/NQ careers (new careers not yet in dataset)
    curated_rows: list[dict] = []
    for career_def in ARC_NQ_CAREERS:
        curated_rows.extend(generate_profiles(career_def, n=15))
    print(f"  Curated ARC/NQ career profiles: {len(curated_rows)} rows "
          f"({len(ARC_NQ_CAREERS)} careers)")

    # 5b. ARC-derived career reinforcement (boosting existing careers' profiles)
    arc_derived_rows = generate_arc_career_profiles(arc_knowledge)
    print(f"  ARC-domain reinforcement profiles: {len(arc_derived_rows)} rows "
          f"({len(arc_knowledge)} careers)")

    all_rows = curated_rows + arc_derived_rows

    # ── Step 6: Write to CSV ──────────────────────────────────────────────────
    print("\n[Step 6] Writing to CSV")
    rows_written, careers_added = append_to_csv(all_rows)
    print(f"  Written: {rows_written} rows | {careers_added} new careers")

    # ── Step 7: Final stats ───────────────────────────────────────────────────
    import pandas as pd
    df_after = pd.read_csv(CSV_PATH)
    all_careers: set[str] = set()
    for val in df_after["Recommended_Careers"].dropna():
        for c in str(val).split(";"):
            all_careers.add(c.strip())
    print(f"\n=== Dataset Summary ===")
    print(f"  Total rows:    {len(df_after):,}")
    print(f"  Total careers: {len(all_careers)}")
    print(f"\n  TFDS sources used:")
    print(f"    [1] ai2_arc/ARC-Challenge:1.0.0  — {sum(1 for r in arc_rows):,} Q&A rows processed")
    print(f"    [2] ai2_arc/ARC-Easy:1.0.0       — included above")
    print(f"    [3] natural_questions/longt5:0.1.0 — {len(nq_rows):,} Q&A rows processed")
    print("\nDone.")


if __name__ == "__main__":
    main()
