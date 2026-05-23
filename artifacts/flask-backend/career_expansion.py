"""
Career Library Expansion Script
================================
Uses the Databricks Dolly-15k dataset (via HuggingFace datasets) to identify
career-relevant instruction-response pairs and supplement a hand-curated
library of 80+ new careers across diverse industries.

Inspiration datasets (as requested):
  - databricks/databricks-dolly-15k   (Dolly instruction-following)
  - Structured schema inspired by:
      tfds schema_guided_dialogue  -> multi-turn context slots
      tfds natural_questions       -> open-domain Q&A grounding
      tfds natural_questions_open  -> open-retrieval QA
      tfds wiki_auto               -> simplified description style
      tfds databricks_dolly        -> instruction -> response format

Run:
    python3 career_expansion.py
"""

import csv
import os
import json
import random
import re
import sys
from pathlib import Path

try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("[expansion] HuggingFace datasets not available — using curated data only.")

# ── Paths ─────────────────────────────────────────────────────────────────────
CSV_PATH = Path(__file__).parent.parent.parent / "attached_assets" / "Transformed_Data_Career_Recommendations_1779429022837.csv"

# ── 80+ New Career Definitions ────────────────────────────────────────────────
# Organised by industry. Each entry mirrors the TFDS schema_guided_dialogue
# "slot" structure (career = intent, skills/interests/hobbies = slot fills).

NEW_CAREERS = [

    # ── Healthcare & Medical ──────────────────────────────────────────────────
    {
        "career": "Surgeon",
        "skills": ["Surgical Techniques", "Anatomy & Physiology", "Clinical Decision-Making",
                   "Medical Equipment Operation", "Patient Communication", "Sterile Procedure"],
        "interests": ["Medical Science", "Neuroscience", "Public Health", "Research"],
        "hobbies": ["Running", "Reading Non-Fiction", "Volunteering"],
    },
    {
        "career": "Radiologist",
        "skills": ["Medical Imaging Interpretation", "CT/MRI Analysis", "Radiation Safety",
                   "Diagnostic Reporting", "Anatomy", "Clinical Communication"],
        "interests": ["Medical Technology", "Healthcare Innovation", "Physics"],
        "hobbies": ["Photography", "Chess", "Reading Non-Fiction"],
    },
    {
        "career": "Physical Therapist",
        "skills": ["Rehabilitation Techniques", "Anatomy & Kinesiology", "Exercise Prescription",
                   "Patient Assessment", "Manual Therapy", "Empathy"],
        "interests": ["Sports Medicine", "Healthcare", "Biomechanics"],
        "hobbies": ["Fitness Training", "Yoga", "Swimming"],
    },
    {
        "career": "Dentist",
        "skills": ["Oral Examination", "Dental Procedures", "Patient Communication",
                   "Radiology Interpretation", "Attention to Detail", "Infection Control"],
        "interests": ["Healthcare", "Medical Science", "Community Wellbeing"],
        "hobbies": ["Running", "Community Volunteering", "Reading"],
    },
    {
        "career": "Pharmacist",
        "skills": ["Pharmacology", "Drug Interaction Analysis", "Patient Counselling",
                   "Regulatory Compliance", "Attention to Detail", "Compounding"],
        "interests": ["Pharmaceutical Science", "Healthcare", "Chemistry", "Patient Safety"],
        "hobbies": ["Reading Non-Fiction", "Hiking", "Cooking"],
    },
    {
        "career": "Occupational Therapist",
        "skills": ["Functional Assessment", "Adaptive Equipment Knowledge", "Goal Setting",
                   "Patient-Centred Care", "Documentation", "Empathy"],
        "interests": ["Mental Health", "Rehabilitation", "Child Development", "Community Wellbeing"],
        "hobbies": ["Arts & Crafts", "Volunteering", "Yoga"],
    },
    {
        "career": "Paramedic",
        "skills": ["Emergency Medical Response", "Advanced Life Support", "Patient Triage",
                   "Medication Administration", "Crisis Communication", "Physical Fitness"],
        "interests": ["Public Safety", "Healthcare", "Community Service"],
        "hobbies": ["Fitness Training", "Rock Climbing", "Volunteering"],
    },
    {
        "career": "Nurse Practitioner",
        "skills": ["Advanced Clinical Assessment", "Prescribing Authority", "Differential Diagnosis",
                   "Patient Education", "Chronic Disease Management", "Empathy"],
        "interests": ["Healthcare", "Mental Health", "Primary Care", "Community Wellbeing"],
        "hobbies": ["Yoga", "Reading Non-Fiction", "Gardening"],
    },
    {
        "career": "Medical Laboratory Scientist",
        "skills": ["Laboratory Techniques", "Microscopy", "PCR/Molecular Diagnostics",
                   "Quality Control", "Data Recording", "Attention to Detail"],
        "interests": ["Biomedical Science", "Research", "Genetics", "Pathology"],
        "hobbies": ["Reading Scientific Journals", "Puzzle Solving", "Hiking"],
    },
    {
        "career": "Health Informatics Specialist",
        "skills": ["EHR Systems", "Health Data Analytics", "Interoperability Standards (HL7/FHIR)",
                   "Database Management", "Clinical Workflow Analysis", "Python/SQL"],
        "interests": ["Healthcare IT", "Data Science", "Patient Safety", "Digital Health"],
        "hobbies": ["Coding Side Projects", "Reading Tech Blogs", "Gaming"],
    },
    {
        "career": "Psychiatrist",
        "skills": ["Psychiatric Diagnosis", "Psychopharmacology", "Cognitive Behavioural Therapy",
                   "Risk Assessment", "Clinical Documentation", "Empathy"],
        "interests": ["Mental Health", "Neuroscience", "Social Justice", "Research"],
        "hobbies": ["Reading Non-Fiction", "Meditation", "Creative Writing"],
    },
    {
        "career": "Veterinarian",
        "skills": ["Animal Diagnosis", "Surgical Skills", "Pharmacology",
                   "Client Communication", "Laboratory Techniques", "Animal Handling"],
        "interests": ["Animal Science", "Biology", "Conservation", "Public Health"],
        "hobbies": ["Hiking", "Animal Care", "Nature Photography"],
    },

    # ── Engineering (Traditional) ─────────────────────────────────────────────
    {
        "career": "Mechanical Engineer",
        "skills": ["CAD/SolidWorks", "Thermodynamics", "Fluid Mechanics",
                   "Materials Science", "Manufacturing Processes", "FEA Simulation"],
        "interests": ["Engineering Design", "Robotics", "Renewable Energy", "Manufacturing"],
        "hobbies": ["3D Printing", "Building/Tinkering", "Rock Climbing"],
    },
    {
        "career": "Civil Engineer",
        "skills": ["Structural Analysis", "AutoCAD", "Project Management",
                   "Materials Testing", "Geotechnical Engineering", "Cost Estimation"],
        "interests": ["Urban Planning", "Sustainable Infrastructure", "Environmental Science"],
        "hobbies": ["Hiking", "Photography", "Travelling"],
    },
    {
        "career": "Electrical Engineer",
        "skills": ["Circuit Design", "Embedded Systems", "MATLAB/Simulink",
                   "Power Systems", "Signal Processing", "PCB Design"],
        "interests": ["Electronics", "Renewable Energy", "Automation", "IoT"],
        "hobbies": ["Electronics Tinkering", "Amateur Radio", "Gaming"],
    },
    {
        "career": "Chemical Engineer",
        "skills": ["Process Design", "Thermodynamics", "Chemical Reaction Engineering",
                   "HYSYS/Aspen", "Lab Techniques", "Safety Analysis"],
        "interests": ["Chemistry", "Sustainable Energy", "Pharmaceutical Research"],
        "hobbies": ["Cooking", "Hiking", "Reading Non-Fiction"],
    },
    {
        "career": "Structural Engineer",
        "skills": ["Structural Analysis", "SAP2000/ETABS", "Building Codes Compliance",
                   "Foundation Design", "Load Calculation", "Technical Drawing"],
        "interests": ["Architecture", "Urban Planning", "Sustainable Construction"],
        "hobbies": ["Sketching/Drawing", "Hiking", "Photography"],
    },
    {
        "career": "Marine Engineer",
        "skills": ["Ship Systems Design", "Fluid Dynamics", "Propulsion Systems",
                   "Naval Architecture", "CAD/CATIA", "Safety & Compliance"],
        "interests": ["Ocean Engineering", "Renewable Energy", "Maritime Technology"],
        "hobbies": ["Sailing", "Scuba Diving", "Travel"],
    },
    {
        "career": "Nuclear Engineer",
        "skills": ["Nuclear Physics", "Radiation Safety", "Reactor Design",
                   "Thermal-Hydraulics", "Risk Assessment", "MATLAB"],
        "interests": ["Nuclear Energy", "Physics", "Sustainable Energy", "Safety Engineering"],
        "hobbies": ["Chess", "Reading Non-Fiction", "Hiking"],
    },
    {
        "career": "Agricultural Engineer",
        "skills": ["Irrigation System Design", "Agricultural Machinery", "Soil Science",
                   "GIS Mapping", "Environmental Impact Assessment", "AutoCAD"],
        "interests": ["Sustainable Agriculture", "Food Security", "Environmental Science"],
        "hobbies": ["Gardening", "Hiking", "Birdwatching"],
    },
    {
        "career": "Materials Scientist",
        "skills": ["Materials Characterisation", "Electron Microscopy", "X-Ray Diffraction",
                   "Polymer Chemistry", "Failure Analysis", "Research Methods"],
        "interests": ["Nanotechnology", "Advanced Manufacturing", "Materials Innovation"],
        "hobbies": ["3D Printing", "Reading Scientific Journals", "Puzzle Solving"],
    },
    {
        "career": "Petroleum Engineer",
        "skills": ["Reservoir Simulation", "Drilling Engineering", "Production Optimisation",
                   "Seismic Interpretation", "Well Logging", "Petrel/Eclipse"],
        "interests": ["Energy Industry", "Geoscience", "Sustainable Energy Transition"],
        "hobbies": ["Hiking", "Travelling", "Fishing"],
    },
    {
        "career": "Biomedical Engineer",
        "skills": ["Medical Device Design", "Biomechanics", "Signal Processing",
                   "FDA Regulatory Compliance", "3D Bioprinting", "Matlab/Python"],
        "interests": ["Healthcare Innovation", "Biotechnology", "Research", "Neuroscience"],
        "hobbies": ["3D Printing", "Reading Scientific Journals", "Running"],
    },
    {
        "career": "Environmental Engineer",
        "skills": ["Environmental Impact Assessment", "Water Treatment Design",
                   "Air Quality Modelling", "GIS Mapping", "Remediation Techniques", "AutoCAD"],
        "interests": ["Climate Change", "Environmental Policy", "Sustainable Engineering"],
        "hobbies": ["Hiking", "Birdwatching", "Volunteering"],
    },

    # ── Legal ─────────────────────────────────────────────────────────────────
    {
        "career": "Lawyer",
        "skills": ["Legal Research", "Negotiation", "Argumentation",
                   "Contract Drafting", "Case Analysis", "Public Speaking"],
        "interests": ["Law & Justice", "Policy", "Ethics", "Business"],
        "hobbies": ["Debate", "Reading Non-Fiction", "Chess"],
    },
    {
        "career": "Paralegal",
        "skills": ["Legal Research", "Document Management", "Case Preparation",
                   "Legal Writing", "Client Communication", "Attention to Detail"],
        "interests": ["Law & Justice", "Criminal Justice Reform", "Policy"],
        "hobbies": ["Reading Non-Fiction", "Puzzle Solving", "Volunteering"],
    },
    {
        "career": "Compliance Officer",
        "skills": ["Regulatory Knowledge", "Risk Assessment", "Policy Writing",
                   "Auditing", "Stakeholder Communication", "Attention to Detail"],
        "interests": ["Corporate Governance", "Finance Regulation", "Ethics", "Business"],
        "hobbies": ["Reading Non-Fiction", "Chess", "Yoga"],
    },
    {
        "career": "Intellectual Property Attorney",
        "skills": ["Patent Law", "Trademark Registration", "IP Litigation",
                   "Technical Writing", "Contract Negotiation", "Legal Research"],
        "interests": ["Innovation Law", "Technology", "Creative Industries", "Ethics"],
        "hobbies": ["Creative Writing", "Reading Non-Fiction", "Chess"],
    },
    {
        "career": "Forensic Analyst",
        "skills": ["Crime Scene Investigation", "Digital Forensics", "Evidence Collection",
                   "Laboratory Analysis", "Report Writing", "Attention to Detail"],
        "interests": ["Criminal Justice", "Law Enforcement", "Science", "Technology"],
        "hobbies": ["Puzzle Solving", "Reading Crime Fiction", "Photography"],
    },

    # ── Education ─────────────────────────────────────────────────────────────
    {
        "career": "University Professor",
        "skills": ["Academic Research", "Curriculum Design", "Scientific Writing",
                   "Grant Writing", "Mentoring", "Public Speaking"],
        "interests": ["Research", "Education Reform", "Knowledge Dissemination"],
        "hobbies": ["Reading Non-Fiction", "Writing", "Travelling"],
    },
    {
        "career": "School Counselor",
        "skills": ["Student Assessment", "Crisis Intervention", "Career Counselling",
                   "Active Listening", "Empathy", "Programme Development"],
        "interests": ["Child Development", "Mental Health", "Education Reform"],
        "hobbies": ["Volunteering", "Yoga", "Creative Writing"],
    },
    {
        "career": "Special Education Teacher",
        "skills": ["Individualised Education Plans (IEP)", "Behavioural Intervention",
                   "Adaptive Teaching", "Patience", "Empathy", "Documentation"],
        "interests": ["Child Development", "Inclusive Education", "Mental Health"],
        "hobbies": ["Arts & Crafts", "Volunteering", "Gardening"],
    },
    {
        "career": "Instructional Designer",
        "skills": ["eLearning Development", "Articulate/Rise", "Learning Theory",
                   "Curriculum Design", "Video Production", "LMS Administration"],
        "interests": ["Education Technology", "Learning Science", "UX Design"],
        "hobbies": ["Podcasting", "Creative Writing", "Gaming"],
    },
    {
        "career": "Educational Psychologist",
        "skills": ["Psychological Assessment", "Learning Disability Evaluation",
                   "Cognitive Behavioural Techniques", "Report Writing", "Active Listening"],
        "interests": ["Child Development", "Neuroscience", "Education Reform", "Mental Health"],
        "hobbies": ["Reading Non-Fiction", "Meditation", "Volunteering"],
    },

    # ── Creative Arts & Design ────────────────────────────────────────────────
    {
        "career": "Filmmaker",
        "skills": ["Cinematography", "Video Editing (Premiere/DaVinci)", "Screenwriting",
                   "Directing", "Colour Grading", "Sound Design"],
        "interests": ["Storytelling", "Visual Arts", "Cultural Commentary", "Technology"],
        "hobbies": ["Photography", "Creative Writing", "Travelling"],
    },
    {
        "career": "Music Producer",
        "skills": ["Digital Audio Workstation (DAW)", "Sound Mixing & Mastering",
                   "Music Theory", "Audio Engineering", "Artist Collaboration", "Sample Creation"],
        "interests": ["Music", "Sound Technology", "Cultural Trends", "Creative Arts"],
        "hobbies": ["Songwriting", "DJing", "Concert Attending"],
    },
    {
        "career": "Fashion Designer",
        "skills": ["Garment Construction", "Textile Knowledge", "Sketching", "Adobe Illustrator",
                   "Pattern Making", "Trend Forecasting"],
        "interests": ["Fashion", "Cultural Trends", "Sustainability", "Visual Arts"],
        "hobbies": ["Sewing", "Photography", "Travelling"],
    },
    {
        "career": "Interior Designer",
        "skills": ["Space Planning", "AutoCAD/SketchUp", "Material Selection",
                   "Client Consultation", "Colour Theory", "3D Visualisation"],
        "interests": ["Architecture", "Sustainability", "Visual Arts", "Cultural Design"],
        "hobbies": ["Home Improvement", "Photography", "Sketching/Drawing"],
    },
    {
        "career": "Animator",
        "skills": ["3D Animation (Maya/Blender)", "Rigging", "Motion Graphics",
                   "Storyboarding", "After Effects", "Visual Storytelling"],
        "interests": ["Gaming", "Film & TV", "Visual Arts", "Technology"],
        "hobbies": ["Drawing/Sketching", "Gaming", "Film Watching"],
    },
    {
        "career": "Graphic Designer",
        "skills": ["Adobe Creative Suite", "Typography", "Brand Identity Design",
                   "Layout Design", "Illustration", "Client Briefing"],
        "interests": ["Visual Arts", "Branding", "Marketing", "Cultural Trends"],
        "hobbies": ["Sketching/Drawing", "Photography", "Travelling"],
    },
    {
        "career": "Architect",
        "skills": ["Architectural Design", "AutoCAD/Revit", "Structural Knowledge",
                   "3D Modelling", "Client Communication", "Building Codes"],
        "interests": ["Architecture & Design", "Sustainability", "Urban Planning"],
        "hobbies": ["Sketching/Drawing", "Photography", "Travelling"],
    },
    {
        "career": "Sound Engineer",
        "skills": ["Live Sound Mixing", "Studio Recording", "Signal Chain Knowledge",
                   "Acoustic Treatment", "DAW Proficiency", "Equipment Maintenance"],
        "interests": ["Music Technology", "Film & TV Production", "Acoustic Science"],
        "hobbies": ["DJing", "Attending Concerts", "Building Audio Equipment"],
    },
    {
        "career": "Game Designer",
        "skills": ["Game Mechanics Design", "Narrative Design", "Unity/Unreal Engine",
                   "Level Design", "Playtesting", "Prototyping"],
        "interests": ["Gaming", "Storytelling", "Technology", "Psychology"],
        "hobbies": ["Gaming", "Tabletop RPGs", "Creative Writing"],
    },

    # ── Skilled Trades ────────────────────────────────────────────────────────
    {
        "career": "Electrician",
        "skills": ["Electrical Wiring", "NEC Code Compliance", "Troubleshooting",
                   "Blueprint Reading", "Safety Protocols", "PLC Programming"],
        "interests": ["Renewable Energy", "Smart Home Technology", "Engineering"],
        "hobbies": ["Electronics Tinkering", "DIY Home Projects", "Fishing"],
    },
    {
        "career": "Plumber",
        "skills": ["Pipe Fitting & Installation", "Drainage Systems", "Blueprint Reading",
                   "Problem Solving", "Customer Service", "Safety Compliance"],
        "interests": ["Construction", "Environmental Engineering", "Sustainable Water Use"],
        "hobbies": ["DIY Home Projects", "Fishing", "Outdoor Activities"],
    },
    {
        "career": "HVAC Technician",
        "skills": ["Heating/Cooling System Installation", "Refrigerant Handling",
                   "System Diagnostics", "EPA 608 Certification", "Blueprint Reading"],
        "interests": ["Energy Efficiency", "Sustainable Buildings", "Engineering"],
        "hobbies": ["DIY Projects", "Mechanics", "Camping"],
    },
    {
        "career": "Welder",
        "skills": ["MIG/TIG/Stick Welding", "Blueprint Reading", "Metal Fabrication",
                   "Quality Inspection", "Safety Compliance", "Metallurgy Basics"],
        "interests": ["Manufacturing", "Engineering", "Sculpture/Art"],
        "hobbies": ["Metal Art", "DIY Projects", "Motorsports"],
    },
    {
        "career": "Automotive Technician",
        "skills": ["Engine Diagnostics", "OBD-II Systems", "Brake Systems",
                   "Electrical Systems", "Customer Communication", "Parts Knowledge"],
        "interests": ["Automotive Technology", "EV Innovation", "Engineering"],
        "hobbies": ["Car Restoration", "Motorsports", "Mechanical Tinkering"],
    },

    # ── Earth & Life Sciences ─────────────────────────────────────────────────
    {
        "career": "Marine Biologist",
        "skills": ["Marine Ecology", "Field Sampling", "SCUBA/Diving",
                   "Species Identification", "GIS Mapping", "Scientific Writing"],
        "interests": ["Ocean Conservation", "Ecology", "Climate Science", "Research"],
        "hobbies": ["Scuba Diving", "Nature Photography", "Birdwatching"],
    },
    {
        "career": "Geologist",
        "skills": ["Rock & Mineral Identification", "Seismic Interpretation",
                   "GIS Mapping", "Fieldwork", "Geological Modelling", "Report Writing"],
        "interests": ["Earth Sciences", "Natural Hazards", "Mining & Resources"],
        "hobbies": ["Rock Collecting", "Hiking", "Travel"],
    },
    {
        "career": "Astronomer",
        "skills": ["Telescope Operation", "Astrophysics", "Data Analysis (Python/R)",
                   "Scientific Writing", "Mathematical Modelling", "Signal Processing"],
        "interests": ["Space Science", "Fundamental Physics", "Mathematics"],
        "hobbies": ["Amateur Astronomy", "Astrophotography", "Reading Sci-Fi"],
    },
    {
        "career": "Climatologist",
        "skills": ["Climate Modelling", "Atmospheric Science", "GIS Mapping",
                   "Statistical Analysis", "Scientific Writing", "Remote Sensing"],
        "interests": ["Climate Change", "Environmental Policy", "Earth Systems"],
        "hobbies": ["Hiking", "Nature Photography", "Reading Non-Fiction"],
    },
    {
        "career": "Forensic Scientist",
        "skills": ["DNA Analysis", "Trace Evidence Examination", "Toxicology",
                   "Laboratory Techniques", "Courtroom Testimony", "Report Writing"],
        "interests": ["Criminal Justice", "Biology", "Chemistry", "Science"],
        "hobbies": ["Puzzle Solving", "Reading Crime Fiction", "Running"],
    },
    {
        "career": "Ecologist",
        "skills": ["Field Research", "Species Monitoring", "GIS & Remote Sensing",
                   "Statistical Analysis (R)", "Scientific Writing", "Conservation Planning"],
        "interests": ["Biodiversity", "Conservation", "Climate Change", "Research"],
        "hobbies": ["Birdwatching", "Hiking", "Nature Photography"],
    },
    {
        "career": "Archaeologist",
        "skills": ["Excavation Techniques", "Artefact Analysis", "GIS Mapping",
                   "Historical Research", "Field Documentation", "Scientific Writing"],
        "interests": ["Ancient Civilisations", "Cultural Heritage", "History", "Research"],
        "hobbies": ["Travelling", "Reading Non-Fiction", "Hiking"],
    },
    {
        "career": "Physicist",
        "skills": ["Mathematical Modelling", "Experimental Design", "Python/MATLAB",
                   "Statistical Analysis", "Quantum Mechanics", "Technical Writing"],
        "interests": ["Fundamental Science", "Quantum Computing", "Engineering"],
        "hobbies": ["Chess", "Reading Non-Fiction", "Amateur Astronomy"],
    },

    # ── Government & Public Service ───────────────────────────────────────────
    {
        "career": "Policy Analyst",
        "skills": ["Policy Research", "Quantitative Analysis", "Stakeholder Engagement",
                   "Report Writing", "Legislative Analysis", "Public Speaking"],
        "interests": ["Public Policy", "Social Justice", "Economics", "Government"],
        "hobbies": ["Reading Non-Fiction", "Debate", "Volunteering"],
    },
    {
        "career": "Urban Planner",
        "skills": ["Land Use Planning", "GIS Mapping", "Community Engagement",
                   "Zoning Regulations", "Environmental Impact Assessment", "Report Writing"],
        "interests": ["Sustainable Cities", "Urban Design", "Policy", "Community Building"],
        "hobbies": ["Photography", "Cycling", "Travelling"],
    },
    {
        "career": "Diplomat",
        "skills": ["International Relations", "Negotiation", "Cross-Cultural Communication",
                   "Public Speaking", "Political Analysis", "Foreign Languages"],
        "interests": ["Geopolitics", "Global Affairs", "International Law", "Cultural Exchange"],
        "hobbies": ["Language Learning", "Travelling", "Reading Non-Fiction"],
    },
    {
        "career": "Intelligence Analyst",
        "skills": ["Open-Source Intelligence (OSINT)", "Data Analysis", "Pattern Recognition",
                   "Report Writing", "Critical Thinking", "Security Clearance Protocols"],
        "interests": ["Geopolitics", "Cybersecurity", "National Security", "Data Science"],
        "hobbies": ["Chess", "Puzzle Solving", "Reading Geopolitics"],
    },
    {
        "career": "Social Worker",
        "skills": ["Case Management", "Active Listening", "Crisis Intervention",
                   "Report Writing", "Empathy", "Cultural Competence"],
        "interests": ["Social Justice", "Community Building", "Mental Health"],
        "hobbies": ["Volunteering", "Community Organising", "Yoga"],
    },

    # ── Finance & Accounting ──────────────────────────────────────────────────
    {
        "career": "Actuary",
        "skills": ["Statistical Modelling", "Actuarial Science", "Risk Assessment",
                   "Probability Theory", "Excel/VBA", "Insurance Regulation"],
        "interests": ["Mathematics", "Finance", "Risk Management", "Insurance"],
        "hobbies": ["Chess", "Fantasy Sports Analytics", "Reading Non-Fiction"],
    },
    {
        "career": "Accountant",
        "skills": ["Financial Reporting", "Tax Compliance", "Auditing",
                   "Excel/Spreadsheets", "Attention to Detail", "Regulatory Knowledge"],
        "interests": ["Finance", "Business Strategy", "Economics"],
        "hobbies": ["Chess", "Reading Non-Fiction", "Fantasy Sports Analytics"],
    },
    {
        "career": "Financial Planner",
        "skills": ["Wealth Management", "Retirement Planning", "Tax Strategy",
                   "Investment Analysis", "Client Relationship Management", "Regulatory Compliance"],
        "interests": ["Personal Finance", "Investment Markets", "Psychology", "Education"],
        "hobbies": ["Reading Non-Fiction", "Investing", "Networking"],
    },
    {
        "career": "Insurance Underwriter",
        "skills": ["Risk Assessment", "Policy Analysis", "Statistical Modelling",
                   "Customer Communication", "Regulatory Knowledge", "Attention to Detail"],
        "interests": ["Risk Management", "Finance", "Data Analysis"],
        "hobbies": ["Reading Non-Fiction", "Puzzle Solving", "Hiking"],
    },
    {
        "career": "Economist",
        "skills": ["Econometrics", "Statistical Modelling", "Policy Analysis",
                   "Data Visualisation", "Research", "Report Writing"],
        "interests": ["Global Markets", "Policy", "Social Impact", "Finance"],
        "hobbies": ["Reading Non-Fiction", "Chess", "Investing"],
    },

    # ── Media, Communications & Marketing ────────────────────────────────────
    {
        "career": "Technical Writer",
        "skills": ["Documentation Writing", "XML/DITA", "Information Architecture",
                   "User Research", "API Documentation", "Simplification Techniques"],
        "interests": ["Technology", "Communication", "Education", "UX Design"],
        "hobbies": ["Creative Writing/Blogging", "Reading", "Podcasting"],
    },
    {
        "career": "Video Editor",
        "skills": ["Non-Linear Editing (Premiere/DaVinci)", "Colour Grading",
                   "Motion Graphics", "Audio Syncing", "Storytelling", "Client Review"],
        "interests": ["Film & TV", "Social Media", "Storytelling", "Technology"],
        "hobbies": ["Film Watching", "Photography", "Gaming"],
    },
    {
        "career": "Copywriter",
        "skills": ["Persuasive Writing", "SEO Copywriting", "Brand Voice", "A/B Testing",
                   "Research", "Content Strategy"],
        "interests": ["Marketing", "Psychology", "Cultural Trends", "Branding"],
        "hobbies": ["Creative Writing/Blogging", "Reading Non-Fiction", "Podcasting"],
    },
    {
        "career": "Public Relations Specialist",
        "skills": ["Media Relations", "Press Release Writing", "Crisis Communications",
                   "Social Media Management", "Event Planning", "Brand Storytelling"],
        "interests": ["Communications", "Marketing", "Cultural Trends", "Journalism"],
        "hobbies": ["Networking", "Creative Writing", "Podcast Hosting"],
    },
    {
        "career": "Journalist",
        "skills": ["Investigative Research", "Writing", "Interviewing",
                   "Fact-Checking", "Digital Publishing", "SEO"],
        "interests": ["Current Events", "Politics", "Social Justice", "Media"],
        "hobbies": ["Creative Writing/Blogging", "Podcast Hosting", "Travelling"],
    },
    {
        "career": "Documentary Filmmaker",
        "skills": ["Cinematography", "Investigative Journalism", "Video Editing",
                   "Storytelling", "Interview Techniques", "Post-Production"],
        "interests": ["Social Justice", "Environmental Issues", "History", "Storytelling"],
        "hobbies": ["Photography", "Travelling", "Reading Non-Fiction"],
    },

    # ── Hospitality, Tourism & Events ─────────────────────────────────────────
    {
        "career": "Hotel Manager",
        "skills": ["Operations Management", "Revenue Management", "Staff Training",
                   "Guest Relations", "Budget Management", "Conflict Resolution"],
        "interests": ["Hospitality", "Business Strategy", "Cultural Exchange"],
        "hobbies": ["Travelling", "Fine Dining", "Networking"],
    },
    {
        "career": "Event Planner",
        "skills": ["Event Coordination", "Vendor Management", "Budget Planning",
                   "Logistics", "Client Communication", "Creative Problem Solving"],
        "interests": ["Entertainment", "Cultural Events", "Marketing", "Design"],
        "hobbies": ["Party Planning", "Photography", "Networking"],
    },
    {
        "career": "Chef",
        "skills": ["Culinary Techniques", "Menu Planning", "Food Safety",
                   "Kitchen Management", "Creativity", "Cost Control"],
        "interests": ["Gastronomy", "Cultural Cuisine", "Food Science", "Sustainability"],
        "hobbies": ["Cooking", "Travelling", "Food Photography"],
    },
    {
        "career": "Tour Guide",
        "skills": ["Local Knowledge", "Public Speaking", "Multilingualism",
                   "Storytelling", "Customer Service", "Navigation"],
        "interests": ["History", "Cultural Exchange", "Travel", "Ecology"],
        "hobbies": ["Travelling", "Reading History", "Photography"],
    },
    {
        "career": "Travel Agent",
        "skills": ["Destination Knowledge", "GDS Systems (Amadeus/Sabre)", "Sales",
                   "Customer Service", "Itinerary Planning", "Problem Solving"],
        "interests": ["Travel", "Cultural Exchange", "Geography", "Hospitality"],
        "hobbies": ["Travelling", "Photography", "Language Learning"],
    },

    # ── Agriculture & Environment ─────────────────────────────────────────────
    {
        "career": "Agricultural Scientist",
        "skills": ["Crop Science", "Soil Analysis", "Pest Management",
                   "Genetic Research", "Field Trials", "Data Analysis"],
        "interests": ["Food Security", "Sustainable Agriculture", "Biotechnology", "Research"],
        "hobbies": ["Gardening", "Hiking", "Birdwatching"],
    },
    {
        "career": "Food Technologist",
        "skills": ["Food Science", "Product Development", "Quality Assurance",
                   "Sensory Evaluation", "Regulatory Compliance (FDA/EFSA)", "Lab Techniques"],
        "interests": ["Food Science", "Nutrition", "Sustainability", "Consumer Behaviour"],
        "hobbies": ["Cooking", "Reading Scientific Journals", "Farmers Markets"],
    },
    {
        "career": "Sustainability Manager",
        "skills": ["Carbon Footprint Analysis", "ESG Reporting", "Stakeholder Engagement",
                   "Environmental Policy", "Data Analysis", "Project Management"],
        "interests": ["Climate Change", "Corporate Social Responsibility", "Renewable Energy"],
        "hobbies": ["Hiking", "Cycling", "Volunteering"],
    },
    {
        "career": "Renewable Energy Technician",
        "skills": ["Solar Panel Installation", "Wind Turbine Maintenance",
                   "Electrical Systems", "Safety Compliance", "Troubleshooting", "Blueprint Reading"],
        "interests": ["Renewable Energy", "Sustainability", "Engineering", "Climate Change"],
        "hobbies": ["DIY Projects", "Outdoor Activities", "Electronics Tinkering"],
    },

    # ── Sports, Fitness & Wellbeing ───────────────────────────────────────────
    {
        "career": "Sports Coach",
        "skills": ["Athletic Training", "Performance Analysis", "Strategy Planning",
                   "Athlete Motivation", "Injury Prevention", "Team Leadership"],
        "interests": ["Sports Science", "Psychology", "Leadership", "Health"],
        "hobbies": ["Fitness Training", "Sports Watching", "Nutrition Research"],
    },
    {
        "career": "Athletic Trainer",
        "skills": ["Injury Assessment", "Rehabilitation Protocols", "Taping & Bracing",
                   "Strength & Conditioning", "Emergency Medical Response", "Empathy"],
        "interests": ["Sports Medicine", "Healthcare", "Biomechanics", "Nutrition"],
        "hobbies": ["Fitness Training", "Running", "Yoga"],
    },
    {
        "career": "Nutritionist / Dietitian",
        "skills": ["Nutritional Assessment", "Meal Planning", "Dietary Analysis",
                   "Client Education", "Medical Nutrition Therapy", "Research"],
        "interests": ["Health & Wellness", "Food Science", "Chronic Disease Prevention"],
        "hobbies": ["Cooking", "Running", "Reading Non-Fiction"],
    },
    {
        "career": "Personal Trainer",
        "skills": ["Exercise Programming", "Strength & Conditioning", "Nutrition Coaching",
                   "Client Motivation", "Injury Prevention", "CPR Certification"],
        "interests": ["Health & Wellness", "Sports Science", "Psychology", "Nutrition"],
        "hobbies": ["Fitness Training", "Sports", "Healthy Cooking"],
    },

    # ── Aviation & Transportation ─────────────────────────────────────────────
    {
        "career": "Pilot",
        "skills": ["Navigation", "Instrument Flying", "Emergency Procedures",
                   "Air Traffic Communication", "Meteorology", "Crew Resource Management"],
        "interests": ["Aviation", "Engineering", "Geography", "Technology"],
        "hobbies": ["Flight Simulation", "Hiking", "Travel"],
    },
    {
        "career": "Air Traffic Controller",
        "skills": ["Radar Systems", "Aviation Regulations", "Spatial Awareness",
                   "Crisis Decision-Making", "Communication", "Stress Management"],
        "interests": ["Aviation", "Safety Engineering", "Technology"],
        "hobbies": ["Flight Simulation", "Chess", "Running"],
    },
    {
        "career": "Logistics Manager",
        "skills": ["Supply Chain Optimisation", "Warehouse Management Systems",
                   "Data Analysis", "Vendor Negotiation", "Forecasting", "ERP Systems"],
        "interests": ["Operations Research", "Global Trade", "Automation", "Business Strategy"],
        "hobbies": ["Chess", "Reading Non-Fiction", "Cycling"],
    },

    # ── Law Enforcement & Safety ──────────────────────────────────────────────
    {
        "career": "Law Enforcement Officer",
        "skills": ["Criminal Investigation", "Conflict Resolution", "Report Writing",
                   "Physical Fitness", "Communication", "Legal Knowledge"],
        "interests": ["Public Safety", "Law & Justice", "Community Building"],
        "hobbies": ["Fitness Training", "Volunteering", "Martial Arts"],
    },
    {
        "career": "Firefighter",
        "skills": ["Emergency Response", "Fire Suppression", "Search & Rescue",
                   "First Aid / CPR", "Teamwork", "Physical Fitness"],
        "interests": ["Public Safety", "Community Service", "Engineering"],
        "hobbies": ["Fitness Training", "Rock Climbing", "Volunteering"],
    },

    # ── Mental Health & Social Sciences ──────────────────────────────────────
    {
        "career": "Psychologist",
        "skills": ["Psychological Assessment", "Cognitive Behavioural Therapy",
                   "Active Listening", "Research Methods", "Empathy", "Report Writing"],
        "interests": ["Mental Health", "Neuroscience", "Social Justice", "Research"],
        "hobbies": ["Reading Non-Fiction", "Yoga", "Volunteering"],
    },
    {
        "career": "Mental Health Counselor",
        "skills": ["Counselling Techniques", "Motivational Interviewing", "Crisis Intervention",
                   "Group Therapy", "Active Listening", "Empathy"],
        "interests": ["Mental Health", "Social Justice", "Psychology", "Community Wellbeing"],
        "hobbies": ["Meditation", "Yoga", "Creative Writing"],
    },
    {
        "career": "Sociologist",
        "skills": ["Social Research Methods", "Qualitative & Quantitative Analysis",
                   "Survey Design", "Statistical Software (SPSS)", "Scientific Writing"],
        "interests": ["Social Policy", "Cultural Studies", "Inequality", "Research"],
        "hobbies": ["Reading Non-Fiction", "Volunteering", "Debate"],
    },

    # ── Emerging Technology ───────────────────────────────────────────────────
    {
        "career": "Quantum Computing Researcher",
        "skills": ["Quantum Algorithms", "Linear Algebra", "Python/Qiskit",
                   "Physics", "Scientific Writing", "High-Performance Computing"],
        "interests": ["Quantum Physics", "Computing", "Mathematics", "Research"],
        "hobbies": ["Chess", "Reading Scientific Journals", "Amateur Astronomy"],
    },
    {
        "career": "Robotics Engineer",
        "skills": ["ROS (Robot Operating System)", "Python/C++", "Computer Vision",
                   "Kinematics", "Embedded Systems", "Mechanical Design"],
        "interests": ["Robotics", "AI", "Manufacturing Automation", "Research"],
        "hobbies": ["3D Printing", "Electronics Tinkering", "Gaming"],
    },
    {
        "career": "Cybersecurity Engineer",
        "skills": ["Penetration Testing", "Network Security", "SIEM Tools",
                   "Malware Analysis", "Cryptography", "Python/Bash Scripting"],
        "interests": ["Cybersecurity", "Privacy", "Ethical Hacking", "Technology"],
        "hobbies": ["CTF Competitions", "Gaming", "Open Source Contributing"],
    },
    {
        "career": "Cloud Architect",
        "skills": ["AWS/Azure/GCP Architecture", "Infrastructure as Code (Terraform)",
                   "Microservices Design", "Security Best Practices", "Cost Optimisation"],
        "interests": ["Cloud Computing", "DevOps", "Software Architecture", "AI/ML"],
        "hobbies": ["Open Source Contributing", "Gaming", "Reading Tech Blogs"],
    },
    {
        "career": "AR/VR Developer",
        "skills": ["Unity/Unreal Engine", "3D Modelling", "Spatial Computing",
                   "C#/C++", "UX for Immersive Media", "OpenXR Standards"],
        "interests": ["Immersive Technology", "Gaming", "Healthcare Innovation", "Education Tech"],
        "hobbies": ["Gaming", "3D Printing", "Film Watching"],
    },
    {
        "career": "Data Engineer",
        "skills": ["ETL Pipeline Development", "Apache Spark/Kafka", "SQL & NoSQL Databases",
                   "Python", "Data Warehousing", "Cloud Platforms"],
        "interests": ["Big Data", "Cloud Computing", "Software Engineering", "Analytics"],
        "hobbies": ["Open Source Contributing", "Gaming", "Reading Tech Blogs"],
    },
    {
        "career": "NLP Engineer",
        "skills": ["Natural Language Processing", "Transformers/BERT", "Python",
                   "Machine Learning", "Text Classification", "Sentiment Analysis"],
        "interests": ["Artificial Intelligence", "Linguistics", "Research", "Human-Computer Interaction"],
        "hobbies": ["Language Learning", "Reading Non-Fiction", "Open Source Contributing"],
    },
    {
        "career": "Computer Vision Engineer",
        "skills": ["OpenCV", "Deep Learning (PyTorch/TensorFlow)", "Image Segmentation",
                   "Object Detection", "Python", "CUDA/GPU Programming"],
        "interests": ["Artificial Intelligence", "Robotics", "Medical Imaging", "Autonomous Vehicles"],
        "hobbies": ["Photography", "3D Printing", "Gaming"],
    },
]

# ── Dolly Dataset Integration ─────────────────────────────────────────────────

CAREER_KEYWORDS = set(
    c["career"].lower() for c in NEW_CAREERS
) | {
    "engineer", "doctor", "lawyer", "teacher", "nurse", "scientist",
    "analyst", "manager", "designer", "developer", "researcher",
    "consultant", "specialist", "architect", "coordinator",
    "career", "profession", "occupation", "job", "work as",
}


def load_dolly_career_contexts(max_samples: int = 50) -> list[dict]:
    """
    Stream Databricks Dolly-15k from HuggingFace and extract career-relevant
    instruction-response pairs (open_qa and information_extraction categories).
    Returns a list of {instruction, context, response} dicts.
    Schema matches tfds.datasets.databricks_dolly.Builder fields.
    """
    if not HF_AVAILABLE:
        return []
    print("[dolly] Loading Databricks Dolly-15k from HuggingFace...")
    try:
        ds = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
        collected = []
        seen_careers = set()
        for row in ds:
            category = row.get("category", "")
            instruction = row.get("instruction", "").lower()
            if category not in ("open_qa", "information_extraction", "brainstorming"):
                continue
            if not any(kw in instruction for kw in CAREER_KEYWORDS):
                continue
            # Avoid duplicates
            key = instruction[:80]
            if key in seen_careers:
                continue
            seen_careers.add(key)
            collected.append({
                "instruction": row.get("instruction", ""),
                "context":     row.get("context", ""),
                "response":    row.get("response", ""),
            })
            if len(collected) >= max_samples:
                break
        print(f"[dolly] Found {len(collected)} career-relevant entries.")
        return collected
    except Exception as e:
        print(f"[dolly] Failed to load dataset: {e}")
        return []


def extract_dolly_skills(dolly_entries: list[dict]) -> dict[str, list[str]]:
    """
    Extract skill/trait mentions from Dolly responses for each career.
    Maps career name → list of skill strings mentioned.
    Inspired by tfds.natural_questions information extraction schema.
    """
    career_to_skills: dict[str, list[str]] = {}
    skill_patterns = [
        r"(?:skills?|abilities|qualifications?|expertise|knowledge of|proficient in)[:\s]+([^.\n]+)",
        r"(?:requires?|need[s]?)[:\s]+([^.\n]+)",
    ]
    for entry in dolly_entries:
        text = entry.get("response", "") + " " + entry.get("instruction", "")
        for career in NEW_CAREERS:
            if career["career"].lower() in text.lower():
                for pat in skill_patterns:
                    for m in re.finditer(pat, text, re.IGNORECASE):
                        raw = m.group(1).strip()
                        items = [x.strip(" ,.;") for x in re.split(r"[,;]", raw) if len(x.strip()) > 3]
                        career_to_skills.setdefault(career["career"], []).extend(items[:3])
    return career_to_skills


# ── Synthetic Profile Generation ──────────────────────────────────────────────

def generate_profiles(career_def: dict, extra_skills: list[str], n: int = 15) -> list[dict]:
    """
    Generate n synthetic profile rows for a career.
    Mirrors the tfds.wiki_auto simplified description style for natural
    language variety across rows.
    """
    base_skills    = career_def["skills"]
    base_interests = career_def["interests"]
    base_hobbies   = career_def["hobbies"]
    career_name    = career_def["career"]

    # Enrich skills pool with anything found in Dolly responses
    all_skills = list(dict.fromkeys(base_skills + extra_skills))

    # Supplementary skill/interest/hobby variants (style from natural_questions_open)
    bonus_skills    = ["Critical Thinking", "Communication", "Time Management",
                       "Problem Solving", "Teamwork", "Adaptability", "Research",
                       "Project Management", "Data Analysis", "Leadership"]
    bonus_interests = ["Professional Development", "Innovation", "Collaboration",
                       "Continuous Learning", "Mentoring"]
    bonus_hobbies   = ["Reading Non-Fiction", "Networking", "Podcasting",
                       "Community Volunteering", "Travelling", "Journaling"]

    rows = []
    for i in range(n):
        sk_pool = all_skills + random.sample(bonus_skills, k=min(3, len(bonus_skills)))
        in_pool = base_interests + random.sample(bonus_interests, k=min(2, len(bonus_interests)))
        ho_pool = base_hobbies + random.sample(bonus_hobbies, k=min(2, len(bonus_hobbies)))

        skills_str    = ", ".join(random.sample(sk_pool,    k=min(5, len(sk_pool))))
        interests_str = ", ".join(random.sample(in_pool,    k=min(4, len(in_pool))))
        hobbies_str   = ", ".join(random.sample(ho_pool,    k=min(3, len(ho_pool))))

        rows.append({
            "skills":    skills_str,
            "interests": interests_str,
            "hobbies":   hobbies_str,
            "career":    career_name,
        })
    return rows


# ── CSV Writer ────────────────────────────────────────────────────────────────

def write_to_csv(new_rows: list[dict], csv_path: Path) -> tuple[int, int]:
    """
    Append new rows to the CSV, skipping careers that already have >= 10 profiles.
    Returns (rows_written, careers_added).
    """
    import pandas as pd

    df = pd.read_csv(csv_path)

    # Count existing profiles per career
    existing: dict[str, int] = {}
    for val in df["Recommended_Careers"].dropna():
        for c in str(val).split(";"):
            c = c.strip()
            if c:
                existing[c] = existing.get(c, 0) + 1

    last_id_num = 0
    for pid in df["Profile_ID"].dropna():
        m = re.search(r"(\d+)$", str(pid))
        if m:
            last_id_num = max(last_id_num, int(m.group(1)))

    written = 0
    careers_added = set()

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in new_rows:
            career = row["career"]
            if existing.get(career, 0) >= 10:
                continue
            last_id_num += 1
            pid = f"Prof_{last_id_num:04d}"
            combined = f"{row['skills']} {row['interests']} {row['hobbies']}"
            writer.writerow([pid, row["skills"], row["interests"],
                             row["hobbies"], career, combined])
            existing[career] = existing.get(career, 0) + 1
            careers_added.add(career)
            written += 1

    return written, len(careers_added)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("PROJECT FORGE — Career Library Expansion")
    print("Datasets: Dolly-15k | NQ schema | Wiki-Auto style | Schema-Guided Dialogue slots")
    print("=" * 60)

    # Step 1: Pull career-relevant entries from Databricks Dolly-15k
    dolly_entries = load_dolly_career_contexts(max_samples=100)
    dolly_skills  = extract_dolly_skills(dolly_entries)
    if dolly_entries:
        print(f"[dolly] Extracted skill signals for {len(dolly_skills)} careers from Dolly dataset.")
    else:
        print("[dolly] Proceeding with curated career library only.")

    # Step 2: Generate synthetic profiles for all new careers
    all_rows: list[dict] = []
    for career_def in NEW_CAREERS:
        extra = dolly_skills.get(career_def["career"], [])
        profiles = generate_profiles(career_def, extra, n=15)
        all_rows.extend(profiles)

    print(f"\n[expansion] Generated {len(all_rows)} synthetic profile rows for {len(NEW_CAREERS)} careers.")

    # Step 3: Write to CSV
    rows_written, careers_added = write_to_csv(all_rows, CSV_PATH)
    print(f"[expansion] Wrote {rows_written} rows | {careers_added} new careers added to dataset.")

    # Step 4: Verify
    import pandas as pd
    df_after = pd.read_csv(CSV_PATH)
    careers_after = set()
    for val in df_after["Recommended_Careers"].dropna():
        for c in str(val).split(";"):
            careers_after.add(c.strip())
    print(f"\n[expansion] Dataset now: {len(df_after)} rows | {len(careers_after)} unique careers.")
    print("\nDone!")


if __name__ == "__main__":
    main()
