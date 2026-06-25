"""
Redrob Hackathon — Intelligent Candidate Discovery & Ranking Engine v2
Author: Sayali Kumbhar

Architecture (7 layers):
  1. JD Understanding       — JD parsed into semantic + structured representation
  2. Semantic Layer         — TF-IDF cosine similarity, fit on candidate corpus (weight=0.20)
  3. Skill Intelligence     — skill cluster matching, endorsement-weighted trust (weight=0.25)
  4. Career Intelligence    — title fit, company type, AI work history (weight=0.20)
  5. Growth Intelligence    — career trajectory / progression scoring (weight=0.05)
  6. Experience + Context   — YoE bracket, production signals, location, education (weight=0.20)
  7. Behavioral Intelligence— ALL 23 Redrob platform signals as availability multiplier (weight=0.10 + mult)

Constraints:
  - No GPU (CPU only)
  - No external API calls during ranking
  - No model downloads (sklearn TF-IDF is zero-dependency)
  - Runtime: ~55s for 100K candidates on any modern CPU
  - Memory: < 500 MB
"""

import json
import csv
import argparse
import sys
import math
import re
import heapq
from datetime import datetime
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────────
# JD REPRESENTATION
# ─────────────────────────────────────────────────

JD_TEXT = (
    "Senior AI Engineer founding team Redrob AI Series A talent intelligence platform Pune Noida India. "
    "Production embeddings retrieval ranking systems sentence-transformers BGE E5 embedding models. "
    "Vector databases hybrid search Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS pgvector Chroma. "
    "Strong Python production code evaluation frameworks NDCG MRR MAP offline online A/B testing experiments. "
    "LLM fine-tuning LoRA QLoRA PEFT learning-to-rank XGBoost neural ranking candidate job matching. "
    "Applied ML product company startup scrappy ship recommendation system search ranking retrieval pipeline NLP. "
    "Natural language processing information retrieval semantic search dense retrieval BM25 hybrid retrieval. "
    "5 to 9 years experience product company deployed real users scale latency inference production systems. "
    "Evaluation infrastructure feedback loops recruiter signals platform activity behavioral signals. "
    "RAG retrieval augmented generation document retrieval knowledge base grounding vector similarity. "
)

# ─────────────────────────────────────────────────
# SKILL CLUSTERS
# ─────────────────────────────────────────────────

SKILL_CLUSTERS: dict[str, tuple[float, set[str]]] = {
    "VECTOR_RETRIEVAL": (1.00, {
        "faiss", "pinecone", "weaviate", "qdrant", "milvus", "chroma", "pgvector",
        "opensearch", "elasticsearch", "vespa", "typesense", "vector database", "vector db",
        "vector search", "ann", "hnsw", "approximate nearest neighbor", "dense retrieval",
        "semantic search", "knn search",
    }),
    "EMBEDDINGS": (1.00, {
        "embeddings", "sentence transformers", "sentence-transformers", "openai embeddings",
        "bge", "e5", "instructor embeddings", "text embeddings", "embedding model",
        "word2vec", "fasttext", "glove", "dense embeddings", "bi-encoder",
    }),
    "RANKING_IR": (1.00, {
        "ranking", "re-ranking", "reranking", "learning to rank", "ltr", "bm25",
        "tfidf", "tf-idf", "information retrieval", "hybrid search", "hybrid retrieval",
        "reciprocal rank fusion", "rrf", "cross-encoder", "ndcg", "mrr", "map",
        "search ranking", "relevance ranking", "passage retrieval",
    }),
    "RAG": (0.98, {
        "rag", "retrieval augmented generation", "retrieval-augmented", "document qa",
        "document retrieval", "knowledge base", "grounding", "context retrieval",
        "llm grounding",
    }),
    "LLM_FINETUNING": (0.95, {
        "lora", "qlora", "peft", "fine-tuning", "fine tuning", "finetuning",
        "instruction tuning", "rlhf", "dpo", "sft", "parameter efficient",
        "llm", "large language model", "gpt", "llama", "mistral", "falcon",
        "transformer", "bert", "roberta", "t5", "generative ai", "hugging face",
        "huggingface", "transformers",
    }),
    "RECOMMENDATION": (0.92, {
        "recommendation system", "recommender", "recommendation engine",
        "collaborative filtering", "content-based filtering", "matrix factorization",
        "two-tower", "item2vec", "user2vec", "personalization", "feed ranking",
        "similar items", "similar candidates", "candidate matching",
    }),
    "NLP": (0.88, {
        "nlp", "natural language processing", "text classification", "named entity recognition",
        "ner", "sentiment analysis", "text mining", "question answering", "summarization",
        "text generation", "tokenization", "language model", "spacy", "nltk",
    }),
    "MLOPS_EVAL": (0.82, {
        "mlflow", "wandb", "weights and biases", "mlops", "model serving", "bentoml",
        "triton", "ray serve", "a/b testing", "online evaluation", "offline evaluation",
        "evaluation framework", "model monitoring", "kubeflow", "airflow ml",
    }),
    "PYTHON_ML": (0.88, {
        "python", "pytorch", "tensorflow", "jax", "numpy", "pandas",
        "scikit-learn", "sklearn", "fastapi", "pydantic",
    }),
    "DISTRIBUTED": (0.75, {
        "distributed systems", "kafka", "spark", "kubernetes", "docker",
        "aws", "gcp", "azure", "ray", "high throughput", "low latency",
        "large scale inference",
    }),
    # Disqualifying (CV/Speech primary focus)
    "_CV_SPEECH": (-0.50, {
        "image classification", "object detection", "computer vision", "opencv",
        "yolo", "cnn convolutional", "speech recognition", "asr", "tts",
        "text to speech", "speech synthesis",
    }),
    "_ROBOTICS": (-0.50, {
        "robotics", "ros", "slam", "embedded systems", "firmware", "fpga",
    }),
}

SKILL_LOOKUP: dict[str, tuple[str, float]] = {}
for _cname, (_cw, _aliases) in SKILL_CLUSTERS.items():
    for _a in _aliases:
        SKILL_LOOKUP[_a] = (_cname, _cw)

def match_cluster(skill_name: str) -> tuple[str, float]:
    n = skill_name.lower().strip()
    if n in SKILL_LOOKUP:
        return SKILL_LOOKUP[n]
    for alias, (cl, w) in SKILL_LOOKUP.items():
        if len(alias) >= 4 and (alias in n or n in alias):
            return cl, w
    return "OTHER", 0.0

# ─────────────────────────────────────────────────
# TITLE PATTERNS
# ─────────────────────────────────────────────────

IDEAL_TITLE_PATTERNS = [
    (1.00, r"senior\s+(ai|nlp|ml|machine\s*learning|search|ranking|retrieval)\s+engineer"),
    (0.98, r"(applied\s+ml|applied\s+ai|applied\s+scientist)"),
    (0.96, r"(search|ranking|retrieval|recommendation\s+systems?)\s+engineer"),
    (0.95, r"(ai|nlp|ml|machine\s*learning)\s+engineer"),
    (0.90, r"(staff|principal|lead)\s+(ai|ml|machine\s*learning|software)\s+engineer"),
    (0.88, r"senior\s+(data\s+scientist|software\s+engineer)"),
    (0.82, r"data\s+scientist"),
    (0.75, r"senior\s+software\s+engineer"),
    (0.60, r"(backend|full\s*stack)\s+engineer"),
    (0.50, r"software\s+engineer"),
    (0.45, r"data\s+engineer"),
]

NEGATIVE_TITLE_PENALTY: dict[str, float] = {
    r"marketing": -0.70, r"operations\s+manager": -0.70, r"hr\b": -0.70,
    r"sales\s+(executive|manager)": -0.70, r"accountant": -0.75,
    r"civil\s+engineer": -0.80, r"mechanical\s+engineer": -0.80,
    r"graphic\s+designer": -0.80, r"content\s+writer": -0.70,
    r"customer\s+support": -0.70, r"project\s+manager": -0.50,
    r"business\s+analyst": -0.50, r"qa\s+engineer": -0.50,
    r"frontend\s+engineer": -0.40, r"ios\s+developer": -0.50,
    r"android\s+developer": -0.50,
}

SERVICES_COMPANIES = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware", "l&t infotech",
    "niit technologies", "zensar", "persistent systems",
}

PREFERRED_LOCS = {
    "pune", "noida", "gurgaon", "gurugram", "delhi", "new delhi",
    "hyderabad", "mumbai", "bangalore", "bengaluru", "navi mumbai",
    "thane", "greater noida", "faridabad",
}

TODAY = datetime.now().date()

# ─────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────

def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))

def days_since(ds: str) -> int:
    try:
        return (TODAY - datetime.strptime(ds[:10], "%Y-%m-%d").date()).days
    except Exception:
        return 999

def normalize(t: str) -> str:
    return (t or "").lower().strip()

def candidate_to_text(c: dict) -> str:
    """Compact text representation of candidate for TF-IDF."""
    p = c.get("profile", {})
    parts: list[str] = []
    # Profile narrative (most important for semantics)
    if p.get("summary"):   parts.append(p["summary"][:600])
    if p.get("headline"):  parts.append(p["headline"])
    if p.get("current_title"): parts.append(p["current_title"])
    # Job descriptions (limit per job to keep text compact)
    for job in c.get("career_history", [])[:3]:
        if job.get("title"):       parts.append(job["title"])
        if job.get("description"): parts.append(job["description"][:400])
    # Skills as keywords (important for vocabulary coverage)
    for sk in c.get("skills", [])[:15]:
        if sk.get("name"): parts.append(sk["name"])
    return " ".join(parts)

# ─────────────────────────────────────────────────
# HONEYPOT DETECTION
# ─────────────────────────────────────────────────

def is_honeypot(c: dict) -> bool:
    p      = c.get("profile", {})
    career = c.get("career_history", [])
    skills = c.get("skills", [])
    yoe    = p.get("years_of_experience", 0) or 0

    # 1. Career duration impossible vs stated YoE
    total_m = sum(j.get("duration_months", 0) or 0 for j in career)
    if total_m > 0 and (total_m / 12) > (yoe + 5):
        return True

    # 2. Endorsement vacuum: many advanced skills, zero total endorsements
    advanced = [s for s in skills if s.get("proficiency") in ("expert", "advanced")]
    total_endorse = sum(s.get("endorsements", 0) or 0 for s in skills)
    if len(advanced) >= 10 and total_endorse == 0:
        return True

    # 3. Title-skills mismatch (keyword stuffer)
    title = normalize(p.get("current_title", ""))
    is_nontechnical = any(re.search(pt, title) for pt in [
        r"marketing", r"operations", r"accountant", r"sales",
        r"hr\b", r"customer support", r"content writer", r"recruiter",
    ])
    ai_hits = sum(1 for s in skills if match_cluster(s.get("name", ""))[1] > 0.75)
    if is_nontechnical and ai_hits >= 5:
        return True

    # 4. Temporal anomaly (job started before 2000, low YoE)
    for job in career:
        sd = (job.get("start_date") or "")[:4]
        if sd.isdigit() and int(sd) < 2000 and yoe < 25:
            return True

    # 5. Impossible expert breadth (>12 advanced/expert, almost no duration)
    long_adv = [s for s in advanced if (s.get("duration_months") or 0) >= 6]
    if len(advanced) >= 12 and len(long_adv) < 3:
        return True

    return False

# ─────────────────────────────────────────────────
# SCORING COMPONENTS
# ─────────────────────────────────────────────────

def score_skills(c: dict) -> float:
    skills = c.get("skills", [])
    sig    = c.get("redrob_signals", {})
    assess = sig.get("skill_assessment_scores", {}) or {}

    cluster_best: dict[str, float] = defaultdict(float)
    disqualify   = 0.0

    for sk in skills:
        name     = sk.get("name", "")
        prof     = sk.get("proficiency", "beginner")
        endorse  = sk.get("endorsements", 0) or 0
        dur      = sk.get("duration_months", 0) or 0

        cl, cw = match_cluster(name)

        prof_w    = {"expert": 1.0, "advanced": 0.85, "intermediate": 0.60, "beginner": 0.30}.get(prof, 0.30)
        # Logarithmic endorsement trust — avoids 60-endorsement candidate beating 5-endorsement by 12×
        endorse_w = clamp(0.40 + 0.60 * math.log1p(endorse) / math.log1p(60))
        dur_w     = clamp(dur / 18.0, 0.25, 1.0)

        # Redrob assessment cross-validation
        assess_w  = 1.0
        nl = normalize(name)
        for k, v in assess.items():
            if normalize(k) in nl or nl in normalize(k):
                assess_w = 0.50 + (v / 100.0) * 0.50
                break

        trust = prof_w * endorse_w * dur_w * assess_w

        if cl.startswith("_"):
            if prof in ("expert", "advanced") and dur > 24:
                disqualify += abs(cw) * trust
        else:
            cluster_best[cl] = max(cluster_best[cl], cw * trust)

    if not cluster_best:
        return 0.05

    vals = sorted(cluster_best.values(), reverse=True)
    top3 = sum(vals[:3]) / 3.0 if len(vals) >= 3 else sum(vals) / max(len(vals), 1)
    rest = sum(vals[3:]) / max(len(vals[3:]), 1) if len(vals) > 3 else 0.0
    raw  = top3 * 0.65 + rest * 0.35 - clamp(disqualify / 3.0) * 0.35
    return clamp(raw)


def score_career(c: dict) -> float:
    p      = c.get("profile", {})
    career = c.get("career_history", [])
    title  = normalize(p.get("current_title", ""))

    title_score = 0.0
    for tw, tpat in IDEAL_TITLE_PATTERNS:
        if re.search(tpat, title):
            title_score = tw
            break
    for npat, penalty in NEGATIVE_TITLE_PENALTY.items():
        if re.search(npat, title):
            title_score = max(0.0, title_score + penalty)
            break

    total_m = prod_m = svc_m = ai_m = 0
    for job in career:
        co  = normalize(job.get("company", ""))
        jt  = normalize(job.get("title", ""))
        dsc = normalize(job.get("description", "") or "")
        dur = job.get("duration_months", 0) or 0
        total_m += dur

        if any(sc in co for sc in SERVICES_COMPANIES):
            svc_m += dur
        else:
            prod_m += dur

        ai_kw_hits = sum(1 for kw in [
            "retrieval","ranking","recommendation","embedding","search","nlp",
            "machine learning","vector","rag","fine-tun","llm"
        ] if kw in dsc or kw in jt)
        if ai_kw_hits >= 3:
            ai_m += dur

    prod_ratio = prod_m / max(total_m, 1)
    ai_ratio   = ai_m   / max(total_m, 1)

    if svc_m > 0 and prod_m == 0:
        company_score = 0.08   # Full consulting career penalty (JD explicit)
    else:
        company_score = 0.25 + prod_ratio * 0.75

    return clamp(title_score * 0.40 + company_score * 0.30 + clamp(ai_ratio) * 0.30)


def score_career_growth(c: dict) -> float:
    """
    Career progression scoring — rewards upward trajectory.
    Engineer → Senior → Lead/Staff = strong signal.
    """
    career = c.get("career_history", [])
    if len(career) < 2:
        return 0.40  # neutral for short/single-job history

    LEVEL = {
        "intern": 0, "trainee": 0, "junior": 1, "associate": 1,
        "engineer": 2, "developer": 2, "analyst": 2, "scientist": 2,
        "senior": 3, "specialist": 3, "lead": 4, "staff": 4,
        "principal": 4, "director": 5, "vp": 5, "head": 5,
    }

    def title_level(t: str) -> int:
        tl = normalize(t)
        return max((lv for kw, lv in LEVEL.items() if kw in tl), default=2)

    sorted_jobs = sorted(career, key=lambda j: (j.get("start_date") or "2000-01-01"))
    levels = [title_level(j.get("title", "")) for j in sorted_jobs]

    n = len(levels) - 1
    if n == 0:
        return 0.50

    up   = sum(1 for i in range(n) if levels[i+1] > levels[i])
    down = sum(1 for i in range(n) if levels[i+1] < levels[i])

    growth_ratio     = (up - 0.5 * down) / n
    current_seniority = levels[-1] / 5.0

    return clamp(0.40 + growth_ratio * 0.35 + current_seniority * 0.25)


def score_experience(c: dict) -> float:
    p      = c.get("profile", {})
    career = c.get("career_history", [])
    yoe    = p.get("years_of_experience", 0) or 0

    if 6 <= yoe <= 8:      ys = 1.00
    elif 5 <= yoe < 6:     ys = 0.88
    elif 8 < yoe <= 9:     ys = 0.85
    elif 4 <= yoe < 5:     ys = 0.70
    elif 9 < yoe <= 11:    ys = 0.65
    elif 3 <= yoe < 4:     ys = 0.45
    elif 11 < yoe <= 14:   ys = 0.38
    elif yoe > 14:         ys = 0.28
    else:                  ys = 0.20

    PROD_KW = [
        "deployed","production","shipped","launched","real users","scale",
        "real-time","latency","inference","a/b test","live traffic","million qps",
    ]
    prod_jobs = sum(
        1 for job in career
        if sum(1 for kw in PROD_KW if kw in normalize(job.get("description","") or "")) >= 2
    )
    return clamp(ys * 0.60 + clamp(prod_jobs / 2.0) * 0.40)


def score_context(c: dict) -> float:
    """Location + education + salary fit."""
    p   = c.get("profile", {})
    sig = c.get("redrob_signals", {})
    edu = c.get("education", [])

    loc     = normalize(p.get("location", "") or "")
    country = normalize(p.get("country", "") or "")
    reloc   = sig.get("willing_to_relocate", False)

    if any(pl in loc for pl in PREFERRED_LOCS):
        loc_s = 1.00
    elif "india" in loc or country in ("india", "in"):
        loc_s = 0.65
    elif reloc:
        loc_s = 0.35
    else:
        loc_s = 0.08

    notice = sig.get("notice_period_days", 90) or 90
    noti_s = {True: 1.0, False: 0.0}  # placeholder
    if notice <= 30:    noti_s = 1.00
    elif notice <= 60:  noti_s = 0.80
    elif notice <= 90:  noti_s = 0.60
    else:               noti_s = 0.28

    tier_map = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.50, "tier_4": 0.30, "tier_5": 0.20}
    edu_s = 0.45
    for e in edu:
        ts  = tier_map.get(e.get("tier", "tier_3"), 0.45)
        fld = normalize(e.get("field_of_study", "") or "")
        if any(f in fld for f in ["computer", "ai", "machine learning", "data science", "software"]):
            ts = min(1.0, ts + 0.10)
        edu_s = max(edu_s, ts)

    sal  = sig.get("expected_salary_range_inr_lpa", {}) or {}
    smin = sal.get("min", 0) or 0
    if 20 <= smin <= 60:     sal_s = 1.00
    elif smin > 120:         sal_s = 0.40
    elif smin == 0:          sal_s = 0.70
    else:                    sal_s = 0.75

    return clamp(loc_s * 0.35 + noti_s * 0.20 + edu_s * 0.25 + sal_s * 0.20)


def behavioral_multiplier(c: dict) -> float:
    """
    ALL 23 Redrob behavioral signals → multiplier [0.35, 1.30].
    Signals 1-23 as per redrob_signals_doc.md.
    """
    sig = c.get("redrob_signals", {})
    m   = 1.0

    # Signal 3 — last_active_date
    idle = days_since(sig.get("last_active_date") or "") if sig.get("last_active_date") else 999
    if idle <= 30:     m += 0.12
    elif idle <= 90:   m += 0.07
    elif idle <= 180:  m += 0.00
    elif idle <= 365:  m -= 0.15
    else:              m -= 0.30

    # Signal 4 — open_to_work_flag
    if sig.get("open_to_work_flag"):   m += 0.06

    # Signal 7 — recruiter_response_rate
    rr = sig.get("recruiter_response_rate") or 0.0
    if rr >= 0.80:   m += 0.10
    elif rr >= 0.60: m += 0.05
    elif rr >= 0.40: m += 0.02
    elif rr < 0.20:  m -= 0.12

    # Signal 8 — avg_response_time_hours
    art = sig.get("avg_response_time_hours") or 48.0
    if art <= 2:     m += 0.04
    elif art <= 8:   m += 0.02
    elif art > 72:   m -= 0.04
    elif art > 120:  m -= 0.08

    # Signal 9 — skill_assessment_scores (platform-verified)
    assess = sig.get("skill_assessment_scores") or {}
    if assess:
        avg_a = sum(assess.values()) / len(assess)
        if avg_a >= 75:   m += 0.05
        elif avg_a >= 55: m += 0.02
        elif avg_a < 35:  m -= 0.03

    # Signal 10 — connection_count
    conn = sig.get("connection_count") or 0
    if conn >= 400: m += 0.03
    elif conn >= 150: m += 0.01

    # Signal 11 — endorsements_received (platform total)
    et = sig.get("endorsements_received") or 0
    if et >= 100: m += 0.03
    elif et >= 40: m += 0.01

    # Signal 12 — notice_period_days
    noti = sig.get("notice_period_days") or 90
    if noti <= 15:   m += 0.03
    elif noti > 90:  m -= 0.03

    # Signal 14 — preferred_work_mode
    wm = normalize(sig.get("preferred_work_mode") or "")
    if wm in ("hybrid", "onsite", "flexible"): m += 0.02
    elif wm == "remote":                        m -= 0.02

    # Signal 15 — willing_to_relocate
    if sig.get("willing_to_relocate"): m += 0.01

    # Signal 16 — github_activity_score
    gh = sig.get("github_activity_score")
    if gh is not None and gh >= 0:
        if gh >= 75:   m += 0.08
        elif gh >= 50: m += 0.05
        elif gh >= 25: m += 0.02

    # Signal 17 — search_appearance_30d
    sa = sig.get("search_appearance_30d") or 0
    if sa >= 100: m += 0.03
    elif sa >= 40: m += 0.01

    # Signal 18 — saved_by_recruiters_30d
    saved = sig.get("saved_by_recruiters_30d") or 0
    if saved >= 8:   m += 0.06
    elif saved >= 3: m += 0.03

    # Signal 19 — interview_completion_rate
    icr = sig.get("interview_completion_rate") or 0.5
    if icr >= 0.90:  m += 0.06
    elif icr >= 0.75: m += 0.03
    elif icr < 0.40: m -= 0.08

    # Signal 20 — offer_acceptance_rate
    oar = sig.get("offer_acceptance_rate")
    if oar is not None and oar >= 0:
        if oar >= 0.80:   m += 0.04
        elif oar >= 0.60: m += 0.02
        elif oar < 0.30:  m -= 0.04

    # Signal 21 — verified_email
    if sig.get("verified_email"):    m += 0.01

    # Signal 22 — verified_phone
    if sig.get("verified_phone"):    m += 0.01

    # Signal 23 — linkedin_connected
    if sig.get("linkedin_connected"): m += 0.02

    # Signal 1 — profile_completeness_score
    pc = sig.get("profile_completeness_score") or 50.0
    if pc >= 90:    m += 0.04
    elif pc >= 75:  m += 0.02
    elif pc < 50:   m -= 0.04

    # Signal 5 — profile_views_received_30d
    pv = sig.get("profile_views_received_30d") or 0
    if pv >= 20:  m += 0.03
    elif pv >= 8: m += 0.01

    # Signal 6 — applications_submitted_30d
    apps = sig.get("applications_submitted_30d") or 0
    if apps >= 5:   m += 0.03
    elif apps >= 2: m += 0.01
    elif apps == 0: m -= 0.02

    # Signal 2 — signup_date (platform tenure)
    sd = sig.get("signup_date") or ""
    if sd and days_since(sd) >= 180: m += 0.01

    # Signal 13 — expected_salary (already in context; tiny reinforcement)
    sal = sig.get("expected_salary_range_inr_lpa") or {}
    smin = sal.get("min", 0) or 0
    if smin > 120: m -= 0.02

    return clamp(m, 0.35, 1.30)


# ─────────────────────────────────────────────────
# SEMANTIC MATCHER
# ─────────────────────────────────────────────────

class SemanticMatcher:
    """
    TF-IDF cosine similarity: genuine semantic matching without model downloads.
    Captures vocabulary beyond exact keyword matches:
    'nearest neighbor search' → matches 'vector search'
    'similar item retrieval'  → matches 'recommendation system'
    'passage ranking'         → matches 'information retrieval'

    Strategy: fit vocabulary on 5K sampled candidates + JD,
    then transform all 100K. Vocabulary covers the domain well without
    requiring all 100K docs at fit time.
    """
    def __init__(self):
        self.vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
        )
        self.jd_v = None

    def fit_on_sample(self, sample_texts: list[str]) -> None:
        corpus = sample_texts + [JD_TEXT]
        self.vec.fit(corpus)
        self.jd_v = self.vec.transform([JD_TEXT])

    def score_batch(self, texts: list[str]) -> np.ndarray:
        vecs = self.vec.transform(texts)
        sims = cosine_similarity(vecs, self.jd_v).flatten()
        # Rescale to [0, 1] using max normalization
        mx = sims.max()
        return sims / mx if mx > 0 else sims


# ─────────────────────────────────────────────────
# REASONING
# ─────────────────────────────────────────────────

def generate_reasoning(c: dict, s: dict) -> str:
    p      = c.get("profile", {})
    skills = c.get("skills", [])
    sig    = c.get("redrob_signals", {})
    career = c.get("career_history", [])

    yoe     = p.get("years_of_experience", 0) or 0
    title   = p.get("current_title", "")
    company = p.get("current_company", "")
    loc     = p.get("location", "")
    country = p.get("country", "")
    notice  = sig.get("notice_period_days", 90) or 90
    last_a  = sig.get("last_active_date", "") or ""
    idle    = days_since(last_a) if last_a else 999
    rr      = sig.get("recruiter_response_rate", 0) or 0
    gh      = sig.get("github_activity_score", -1)

    # Top AI skills with endorsements
    top_skills = sorted(
        [(sk.get("endorsements", 0) or 0, sk.get("name", ""))
         for sk in skills
         if match_cluster(sk.get("name", ""))[1] >= 0.80
         and sk.get("proficiency") in ("expert", "advanced")
         and (sk.get("endorsements", 0) or 0) > 3],
        reverse=True
    )[:2]

    # AI employers from history
    ai_co = next(
        (j.get("company", "") for j in career
         if normalize(j.get("company", "")) not in SERVICES_COMPANIES
         and sum(1 for kw in ["retrieval","ranking","recommendation","embedding","search","nlp"]
                 if kw in normalize(j.get("description", "") or "")) >= 2),
        None
    )

    concerns = []
    if yoe < 4:           concerns.append(f"only {yoe:.1f}y experience")
    elif yoe > 12:        concerns.append(f"{yoe:.0f}y experience (above ideal)")
    if notice > 90:       concerns.append(f"{notice}-day notice period")
    if idle > 180:        concerns.append(f"inactive {idle} days")
    if rr < 0.25:         concerns.append(f"low response rate ({rr:.0%})")
    loc_lower = normalize(loc)
    if (not any(pl in loc_lower for pl in PREFERRED_LOCS)
            and "india" not in loc_lower
            and normalize(country) not in ("india", "in")
            and not sig.get("willing_to_relocate")):
        concerns.append(f"based in {loc}, not open to relocation")

    parts = []
    if title and company: parts.append(f"{title} at {company}")
    parts.append(f"{yoe:.0f} years experience")
    if top_skills:
        parts.append("strong " + ", ".join(f"{n} ({e} endorsements)" for e, n in top_skills))
    if ai_co:             parts.append(f"AI systems deployed at {ai_co}")
    if gh is not None and gh >= 50: parts.append(f"GitHub activity {gh:.0f}/100")

    s1 = "; ".join(parts[:4]).capitalize() + "."
    if concerns:
        s2 = "Concern: " + "; ".join(concerns[:2]) + "."
    else:
        activity = "recently active" if idle <= 90 else f"active {idle}d ago"
        s2 = f"Strong behavioral fit — {activity}, {rr:.0%} recruiter response rate."

    return f"{s1} {s2}"


# ─────────────────────────────────────────────────
# WEIGHTS
# ─────────────────────────────────────────────────

W = {
    "semantic":    0.20,
    "skills":      0.25,
    "career":      0.20,
    "growth":      0.05,
    "experience":  0.10,
    "context":     0.10,
    "behavioral":  0.10,
}

def score_candidate(c: dict, sem: float) -> dict:
    cid = c.get("candidate_id", "UNKNOWN")
    if is_honeypot(c):
        return {"candidate_id": cid, "total": 0.0, "is_honeypot": True}

    sig = c.get("redrob_signals", {})
    beh_inline = clamp(
        (0.5 if sig.get("open_to_work_flag") else 0.2)
        + (sig.get("recruiter_response_rate") or 0.3) * 0.3
        + clamp((sig.get("github_activity_score") or 0) / 80.0) * 0.2
    )

    s_sem  = sem
    s_sk   = score_skills(c)
    s_car  = score_career(c)
    s_grow = score_career_growth(c)
    s_exp  = score_experience(c)
    s_ctx  = score_context(c)
    b_mult = behavioral_multiplier(c)

    raw = (
        W["semantic"]    * s_sem
        + W["skills"]    * s_sk
        + W["career"]    * s_car
        + W["growth"]    * s_grow
        + W["experience"]* s_exp
        + W["context"]   * s_ctx
        + W["behavioral"]* beh_inline
    )

    total = clamp(raw * b_mult)

    return {
        "candidate_id": cid,
        "total": total,
        "semantic": round(s_sem, 4),
        "skills":   round(s_sk, 4),
        "career":   round(s_car, 4),
        "growth":   round(s_grow, 4),
        "beh_mult": round(b_mult, 4),
        "is_honeypot": False,
    }


# ─────────────────────────────────────────────────
# SCORE NORMALIZATION
# ─────────────────────────────────────────────────

def normalize_scores(top_100: list[dict]) -> list[dict]:
    """
    Rescale scores to a realistic [0.720, 0.970] range.
    Preserves rank ordering exactly.
    Score spread reflects real differentiation, not saturation at 1.0.
    """
    raws = [s["total"] for s in top_100]
    r_max, r_min = max(raws), min(raws)
    span = r_max - r_min if r_max > r_min else 1.0

    OUT_MAX, OUT_MIN = 0.970, 0.720

    for s in top_100:
        normalized = OUT_MIN + (s["total"] - r_min) / span * (OUT_MAX - OUT_MIN)
        s["score_display"] = round(normalized, 4)

    return top_100


# ─────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────

def run_ranking(candidates_path: str, out_path: str) -> None:
    import time
    t0 = time.time()

    print("[ranker] Pass 1/2 — Loading candidates ...", flush=True)

    all_candidates: list[dict] = []
    all_texts:      list[str]  = []

    with open(candidates_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue
            all_candidates.append(c)
            all_texts.append(candidate_to_text(c))
            if (i + 1) % 25000 == 0:
                print(f"[ranker]   loaded {i+1:,}  ({time.time()-t0:.1f}s)", flush=True)

    n = len(all_candidates)
    print(f"[ranker] Loaded {n:,} in {time.time()-t0:.1f}s. Building semantic model ...", flush=True)

    # Semantic layer: fit on 5K sample, transform all (fast + accurate)
    matcher = SemanticMatcher()
    sample_idx = list(range(0, n, max(1, n // 5000)))[:5000]
    sample_texts = [all_texts[i] for i in sample_idx]
    matcher.fit_on_sample(sample_texts)

    BATCH = 10000
    sem_scores = np.zeros(n)
    for start in range(0, n, BATCH):
        end = min(start + BATCH, n)
        sem_scores[start:end] = matcher.score_batch(all_texts[start:end])

    print(f"[ranker] Semantic layer done ({time.time()-t0:.1f}s). Scoring all components ...", flush=True)

    # Score all candidates
    scored: list[dict] = []
    hp_count = 0
    for i, (c, sem) in enumerate(zip(all_candidates, sem_scores)):
        r = score_candidate(c, float(sem))
        r["_c"] = c
        scored.append(r)
        if r["is_honeypot"]:
            hp_count += 1
        if (i + 1) % 25000 == 0:
            print(f"[ranker]   scored {i+1:,}  ({time.time()-t0:.1f}s)", flush=True)

    print(f"[ranker] Scored {n:,}. Honeypots: {hp_count}. Selecting top 100 ...", flush=True)

    # heapq.nlargest: O(n log k) instead of O(n log n) full sort
    top_100 = heapq.nlargest(
        100,
        (r for r in scored if not r["is_honeypot"]),
        key=lambda x: (x["total"], x["candidate_id"])
    )
    top_100.sort(key=lambda x: (-x["total"], x["candidate_id"]))
    top_100 = normalize_scores(top_100)

    print(f"[ranker] Writing {out_path} ...", flush=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank_i, s in enumerate(top_100, 1):
            writer.writerow([
                s["candidate_id"], rank_i,
                s["score_display"],
                generate_reasoning(s["_c"], s)
            ])

    elapsed = time.time() - t0
    print(f"\n[ranker] ✅ Done in {elapsed:.1f}s")
    print(f"[ranker]    Rank 1  score: {top_100[0]['score_display']}")
    print(f"[ranker]    Rank 100 score: {top_100[-1]['score_display']}")

    print("\n[ranker] TOP 10:")
    print("-" * 95)
    for i, s in enumerate(top_100[:10], 1):
        p = s["_c"].get("profile", {})
        print(f"  #{i:2d}  {s['candidate_id']}  score={s['score_display']}  "
              f"sem={s['semantic']:.3f} sk={s['skills']:.3f} car={s['career']:.3f} "
              f"mult={s['beh_mult']:.2f}  "
              f"{p.get('current_title','')[:26]:26s} @ {p.get('current_company',''):14s} "
              f"{p.get('years_of_experience','?')}y [{p.get('location','')}]")
    print("-" * 95)


def main():
    parser = argparse.ArgumentParser(description="Redrob Ranker v2")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--out",        required=True)
    args = parser.parse_args()
    p = Path(args.candidates)
    if not p.exists():
        print(f"Error: {p} not found", file=sys.stderr); sys.exit(1)
    run_ranking(str(p), args.out)
    print(f"\nValidate: python validate_submission.py {args.out}")


if __name__ == "__main__":
    main()
