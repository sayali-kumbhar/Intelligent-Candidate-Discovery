# Intelligent Candidate Discovery & Ranking Engine

**Redrob Hackathon Submission**
Author: Sayali Kumbhar

---

# Problem Statement

Traditional Applicant Tracking Systems (ATS) primarily rely on keyword matching, which often results in highly qualified candidates being overlooked when their experience is described differently from the job description.

The objective of this project is to build an AI-powered Candidate Discovery & Ranking Engine that identifies the most relevant candidates by understanding their overall profile, technical expertise, career progression, behavioral signals, and hiring readiness.

---

# Solution Overview

This solution implements a hybrid ranking architecture that combines:

* Semantic Matching
* Skill Intelligence
* Career Intelligence
* Growth Intelligence
* Experience & Context Analysis
* Behavioral Intelligence
* Honeypot Detection
* Explainable Ranking

The system evaluates candidates similarly to how experienced recruiters assess talent rather than relying solely on keyword overlap.

---

# System Architecture

```text
Job Description
       │
       ▼
JD Understanding Layer
       │
       ▼
Semantic Matching Layer
       │
       ▼
Skill Intelligence Layer
       │
       ▼
Career Intelligence Layer
       │
       ▼
Growth Intelligence Layer
       │
       ▼
Experience & Context Layer
       │
       ▼
Behavioral Intelligence Layer
       │
       ▼
Honeypot Detection Layer
       │
       ▼
Explainability Generator
       │
       ▼
Top 100 Ranked Candidates
```

---

# Ranking Methodology

The final ranking score is generated using a weighted hybrid scoring framework.

| Component               | Weight |
| ----------------------- | ------ |
| Semantic Matching       | 20%    |
| Skill Intelligence      | 25%    |
| Career Intelligence     | 20%    |
| Growth Intelligence     | 5%     |
| Experience              | 10%    |
| Context                 | 10%    |
| Behavioral Intelligence | 10%    |

All component scores are combined into a final ranking score and adjusted using behavioral engagement multipliers.

---

# Core Components

## 1. Semantic Matching Layer

Uses TF-IDF Vectorization and Cosine Similarity to measure relevance between candidate profiles and the target job description.

Purpose:

* Move beyond simple keyword matching
* Identify candidates with related expertise expressed using different terminology
* Capture domain relevance across candidate profiles

---

## 2. Skill Intelligence Layer

Evaluates technical expertise using domain-specific skill clusters.

Example clusters:

* Vector Retrieval
* Embeddings
* Ranking & Information Retrieval
* Retrieval-Augmented Generation (RAG)
* LLM Fine-Tuning
* Recommendation Systems
* NLP
* MLOps & Evaluation
* Python & Machine Learning
* Distributed Systems

The score considers:

* Skill proficiency
* Endorsements
* Duration of experience
* Assessment scores

---

## 3. Career Intelligence Layer

Evaluates:

* Current title relevance
* Company background
* AI-related work experience
* Product engineering experience
* Search / Ranking / Retrieval exposure

The objective is to identify candidates with strong production-level AI experience.

---

## 4. Growth Intelligence Layer

Measures career progression.

Examples:

```text
Engineer → Senior Engineer → Lead Engineer
```

Candidates demonstrating consistent growth receive higher scores.

---

## 5. Experience & Context Layer

Evaluates:

* Years of experience
* Production deployment experience
* Education quality
* Location preference
* Notice period
* Salary expectations

The challenge JD strongly favors candidates with approximately 5–9 years of experience.

---

## 6. Behavioral Intelligence Layer

The system utilizes all 23 behavioral signals provided in the Redrob dataset.

Examples:

* Recruiter Response Rate
* GitHub Activity Score
* Interview Completion Rate
* Offer Acceptance Rate
* Profile Completeness
* Search Appearance Count
* Saved by Recruiters
* Open to Work Status
* Notice Period

These signals help estimate candidate engagement, responsiveness, and hiring readiness.

---

## 7. Honeypot Detection Layer

The challenge dataset contains synthetic and suspicious profiles.

The system detects:

* Title-skill inconsistencies
* Unrealistic experience claims
* Endorsement anomalies
* Temporal inconsistencies
* Skill credibility issues

Suspicious candidates are filtered before final ranking.

---

# Explainability

Every ranked candidate includes a human-readable explanation generated directly from profile evidence.

Example:

```text
Senior AI Engineer with 7 years experience.
Strong expertise in retrieval systems, embeddings,
and ranking infrastructure. Recently active with
82% recruiter response rate and 30-day notice period.
```

This enables recruiters to understand exactly why a candidate was recommended.

---

# Compute Constraints

Designed to satisfy challenge constraints:

* CPU Only
* No GPU Required
* No External API Calls
* No Network Dependency During Ranking
* No Model Downloads
* Runtime ≈ 55 seconds for 100K candidates
* Memory Usage < 500 MB

---

# Technology Stack

* Python
* NumPy
* Scikit-Learn
* TF-IDF Vectorization
* Cosine Similarity
* HeapQ
* JSON / CSV Processing
* Regular Expressions

---

# Running the Project

Install dependencies:

```bash
pip install numpy scikit-learn
```

Run the ranker:

```bash
python rank_new.py \
  --candidates candidates.jsonl \
  --out submission.csv
```

Validate output:

```bash
python validate_submission.py submission.csv
```

---

# Output Format

The system generates:

```csv
candidate_id,rank,score,reasoning
```

Output includes:

* Top 100 ranked candidates
* Final ranking score
* Explainable reasoning

---

# Key Differentiators

✓ Hybrid AI Ranking System

✓ Semantic Candidate Matching

✓ Skill Cluster Intelligence

✓ Career Progression Analysis

✓ 23 Behavioral Signals

✓ Honeypot Detection

✓ Explainable Recommendations

✓ Fully Offline CPU Execution

---

# Future Improvements

* Sentence Transformer Embeddings
* Learning-to-Rank Models
* Cross Encoder Re-ranking
* Recruiter Feedback Loop
* Adaptive Weight Optimization

---

# Hackathon Submission Assets

* Source Code Repository
* Architecture Presentation (PDF)
* Ranked Candidate Output (CSV)
* Demo Video link : https://drive.google.com/file/d/1YCeeIJv_Pf9TkrZ8JY0Ku8rjJx1MRDkV/view?usp=sharing

This project demonstrates how semantic relevance, recruiter intelligence, behavioral analytics, and profile validation can be combined to create a practical next-generation hiring system.
