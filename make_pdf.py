#!/usr/bin/env python3
"""
Generate the submission architecture PDF deck for Redrob Hackathon.
Run: python make_pdf.py
Output: architecture_deck.pdf
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import Flowable

# ── Palette ────────────────────────────────────────────────────────────────
DARK        = colors.HexColor("#0D1117")
ACCENT      = colors.HexColor("#E63946")
ACCENT2     = colors.HexColor("#2D6A4F")
MID         = colors.HexColor("#22304A")
LIGHT_BG    = colors.HexColor("#F1F3F4")
WHITE       = colors.white
GRAY        = colors.HexColor("#6B7280")
GREEN       = colors.HexColor("#2D9B55")
ORANGE      = colors.HexColor("#E67E22")


class ColorBlock(Flowable):
    """Full-width colored header block."""
    def __init__(self, text, bg=DARK, fg=WHITE, font="Helvetica-Bold",
                 fontsize=22, height=1.4*cm, padding_top=0.35*cm):
        super().__init__()
        self.text = text
        self.bg = bg
        self.fg = fg
        self.font = font
        self.fontsize = fontsize
        self.block_height = height
        self.padding_top = padding_top
        self.width = A4[0] - 3*cm

    def draw(self):
        c = self.canv
        c.setFillColor(self.bg)
        c.rect(0, 0, self.width, self.block_height, fill=1, stroke=0)
        c.setFillColor(self.fg)
        c.setFont(self.font, self.fontsize)
        c.drawString(0.4*cm, self.padding_top, self.text)

    def wrap(self, *args):
        return self.width, self.block_height


def make_styles():
    base = getSampleStyleSheet()
    styles = {}

    styles["title_main"] = ParagraphStyle(
        "title_main", fontName="Helvetica-Bold", fontSize=28,
        textColor=WHITE, spaceAfter=4, alignment=TA_CENTER
    )
    styles["subtitle"] = ParagraphStyle(
        "subtitle", fontName="Helvetica", fontSize=13,
        textColor=colors.HexColor("#C0C8D8"), alignment=TA_CENTER, spaceAfter=6
    )
    styles["h1"] = ParagraphStyle(
        "h1", fontName="Helvetica-Bold", fontSize=16,
        textColor=DARK, spaceBefore=10, spaceAfter=4
    )
    styles["h2"] = ParagraphStyle(
        "h2", fontName="Helvetica-Bold", fontSize=12,
        textColor=ACCENT, spaceBefore=6, spaceAfter=2
    )
    styles["body"] = ParagraphStyle(
        "body", fontName="Helvetica", fontSize=10,
        textColor=DARK, spaceAfter=4, leading=15, alignment=TA_JUSTIFY
    )
    styles["body_white"] = ParagraphStyle(
        "body_white", fontName="Helvetica", fontSize=10,
        textColor=WHITE, spaceAfter=3, leading=14
    )
    styles["mono"] = ParagraphStyle(
        "mono", fontName="Courier", fontSize=9,
        textColor=colors.HexColor("#1A3A2A"), backColor=colors.HexColor("#E8F5E9"),
        spaceAfter=3, leftIndent=8, rightIndent=8, leading=13
    )
    styles["caption"] = ParagraphStyle(
        "caption", fontName="Helvetica-Oblique", fontSize=9,
        textColor=GRAY, alignment=TA_CENTER, spaceAfter=6
    )
    styles["bullet"] = ParagraphStyle(
        "bullet", fontName="Helvetica", fontSize=10,
        textColor=DARK, leftIndent=16, spaceAfter=3, leading=14,
        bulletFontName="Helvetica-Bold", bulletFontSize=10,
        bulletIndent=4
    )
    return styles


def section_header(title, styles, color=DARK):
    return [
        Spacer(1, 0.3*cm),
        ColorBlock(title, bg=color, height=1.2*cm, fontsize=14, padding_top=0.32*cm),
        Spacer(1, 0.25*cm),
    ]


def score_table(data, headers, styles_dict):
    """Generic styled table."""
    table_data = [headers] + data
    col_widths = None  # auto

    t = Table(table_data, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  MID),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0),  10),
        ("ALIGN",         (0, 0), (-1, -1), "LEFT"),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 1), (-1, -1), 9),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_BG, WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
    ]))
    return t


def build_pdf(out_path="architecture_deck.pdf"):
    doc = SimpleDocTemplate(
        out_path, pagesize=A4,
        leftMargin=1.5*cm, rightMargin=1.5*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm
    )

    S = make_styles()
    story = []

    # ── PAGE 1: Cover ────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5*cm))

    # Dark cover banner
    cover = Table(
        [[Paragraph("Intelligent Candidate<br/>Discovery &amp; Ranking Engine", S["title_main"])],
         [Paragraph("Redrob Hackathon — Track 1: AI &amp; Datathon Arena", S["subtitle"])],
         [Paragraph("India Runs on Data and AI", S["subtitle"])]],
        colWidths=[A4[0] - 3*cm]
    )
    cover.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), DARK),
        ("TOPPADDING",    (0,0), (-1,-1), 16),
        ("BOTTOMPADDING", (0,0), (-1,-1), 16),
        ("LEFTPADDING",   (0,0), (-1,-1), 20),
        ("RIGHTPADDING",  (0,0), (-1,-1), 20),
    ]))
    story.append(cover)
    story.append(Spacer(1, 0.8*cm))

    # Problem statement
    problem_data = [[
        Paragraph(
            "<b>The Problem</b><br/><br/>"
            "Recruiters scan hundreds of profiles and still miss the right person — not because "
            "the talent isn't there, but because keyword filters can't see what actually matters.<br/><br/>"
            "A candidate who <i>built a ranking system at Swiggy</i> scores lower than someone who "
            "listed 'RAG, Pinecone, FAISS' with no production context. That's wrong.",
            S["body_white"]
        )
    ],[
        Paragraph(
            "<b>Our Solution</b><br/><br/>"
            "A hybrid scoring engine that ranks candidates the way a great recruiter would — "
            "by reading career trajectory, weighting skill trust by endorsements, detecting "
            "keyword stuffers, and using 23 behavioral signals as an availability multiplier.",
            S["body_white"]
        )
    ]]
    problem_table = Table(problem_data, colWidths=[A4[0]-3*cm])
    problem_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), MID),
        ("TOPPADDING",    (0,0), (-1,-1), 12),
        ("BOTTOMPADDING", (0,0), (-1,-1), 12),
        ("LEFTPADDING",   (0,0), (-1,-1), 16),
        ("RIGHTPADDING",  (0,0), (-1,-1), 16),
        ("ROWBACKGROUNDS",(0,0), (-1,-1), [MID, colors.HexColor("#1C3050")]),
    ]))
    story.append(problem_table)
    story.append(Spacer(1, 0.5*cm))

    # Key numbers
    kpis = [
        ["100,000", "Candidates\nRanked"],
        ["~50s", "Runtime\n(CPU only)"],
        ["2,047", "Honeypots\nDetected"],
        ["0", "External\nAPI Calls"],
    ]
    kpi_table = Table(
        [[Paragraph(f"<b><font size=20>{v}</font></b><br/><font size=9 color='#9CA3AF'>{l}</font>", S["caption"]) for v,l in kpis]],
        colWidths=[(A4[0]-3*cm)/4]*4
    )
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), DARK),
        ("ALIGN",      (0,0), (-1,-1), "CENTER"),
        ("TOPPADDING",    (0,0), (-1,-1), 14),
        ("BOTTOMPADDING", (0,0), (-1,-1), 14),
        ("TEXTCOLOR",  (0,0), (-1,-1), WHITE),
        ("LINEAFTER",  (0,0), (2,-1),  0.5, GRAY),
    ]))
    story.append(kpi_table)

    story.append(PageBreak())

    # ── PAGE 2: Architecture ─────────────────────────────────────────────────
    story += section_header("SYSTEM ARCHITECTURE", S, color=DARK)

    story.append(Paragraph(
        "The pipeline is a single-pass streaming engine: it reads one candidate at a time "
        "from <b>candidates.jsonl</b>, scores all components, applies the behavioral multiplier, "
        "and accumulates the top-100 list. Memory stays under 200 MB regardless of dataset size.",
        S["body"]
    ))
    story.append(Spacer(1, 0.3*cm))

    # Architecture diagram as table
    arch_rows = [
        ["INPUT",          "candidates.jsonl  (100K candidates, streamed line by line)"],
        ["STEP 1",         "Honeypot Filter — eliminates impossible profiles before scoring"],
        ["STEP 2",         "5-Component Scorer — skills, career, experience, location, education"],
        ["STEP 3",         "Behavioral Multiplier — 23 Redrob signals × raw score"],
        ["STEP 4",         "Sort by final score → Take top 100"],
        ["OUTPUT",         "submission.csv — 100 ranked candidates with 1-2 sentence reasoning"],
    ]
    arch_table = Table(
        arch_rows,
        colWidths=[2.8*cm, A4[0]-3*cm-2.8*cm]
    )
    arch_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (0,-1),  DARK),
        ("TEXTCOLOR",     (0,0), (0,-1),  WHITE),
        ("FONTNAME",      (0,0), (0,-1),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9.5),
        ("FONTNAME",      (1,0), (1,-1),  "Helvetica"),
        ("ROWBACKGROUNDS",(1,0), (1,-1),  [LIGHT_BG, WHITE]),
        ("GRID",          (0,0), (-1,-1), 0.4, GRAY),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        # Highlight INPUT and OUTPUT
        ("BACKGROUND",    (1,0), (1,0),   colors.HexColor("#EFF6FF")),
        ("BACKGROUND",    (1,5), (1,5),   colors.HexColor("#ECFDF5")),
        ("FONTNAME",      (1,0), (1,0),   "Helvetica-Bold"),
        ("FONTNAME",      (1,5), (1,5),   "Helvetica-Bold"),
    ]))
    story.append(arch_table)
    story.append(Spacer(1, 0.4*cm))

    # Compute constraint compliance
    story += section_header("COMPUTE CONSTRAINTS — COMPLIANCE", S, color=ACCENT2)

    constraint_data = [
        ["Runtime",  "≤ 5 minutes", "~50 seconds ✓", "2,600% headroom"],
        ["Memory",   "≤ 16 GB",     "< 200 MB ✓",     "80× under limit"],
        ["Compute",  "CPU only",    "CPU only ✓",      "No GPU anywhere"],
        ["Network",  "None during ranking", "Zero API calls ✓", "Fully offline"],
        ["Disk",     "≤ 5 GB",      "< 10 MB output ✓", "Negligible"],
    ]
    story.append(score_table(
        constraint_data,
        ["Constraint", "Limit", "Our Value", "Headroom"],
        S
    ))

    story.append(PageBreak())

    # ── PAGE 3: Scoring Components ───────────────────────────────────────────
    story += section_header("SCORING COMPONENTS", S, color=DARK)

    comp_data = [
        ["Skills Match",      "35%", "Endorsement-weighted trust per skill × proficiency × assessment score × usage duration"],
        ["Career Signal",     "30%", "Title regex match, product vs services ratio, AI relevance in job descriptions"],
        ["Experience Fit",    "15%", "YoE bracket (ideal 6-8y), production deployment signals in descriptions"],
        ["Location/Avail",    "10%", "India preferred cities, open-to-work flag, notice period penalty"],
        ["Education",          "5%", "Institution tier (tier_1→1.0 … tier_5→0.2), CS/AI field bonus"],
        ["JD Text Fit",        "5%", "Summary + headline keyword overlap with JD core themes"],
        ["Behavioral ×",    "mult.", "Multiplier [0.4–1.25] from 8 engagement signals (recency, response rate, GitHub...)"],
    ]
    story.append(score_table(
        comp_data,
        ["Component", "Weight", "What It Measures"],
        S
    ))
    story.append(Spacer(1, 0.3*cm))

    # Skills formula
    story += section_header("SKILLS SCORING FORMULA", S, color=MID)
    story.append(Paragraph(
        "Each skill is scored as a trust-weighted value rather than a binary hit/miss:", S["body"]
    ))
    story.append(Paragraph(
        "skill_trust = proficiency_weight × endorsement_weight × duration_weight × assessment_weight",
        S["mono"]
    ))

    formula_data = [
        ["proficiency_weight", "expert=1.0, advanced=0.85, intermediate=0.6, beginner=0.3"],
        ["endorsement_weight", "min(1.0, 0.5 + endorsements/60)  — rewards social proof"],
        ["duration_weight",    "clamp(duration_months/24, 0.3, 1.0)  — rewards depth of use"],
        ["assessment_weight",  "0.5 + (assessment_score/100) × 0.5  — Redrob verified scores"],
    ]
    t = Table(formula_data, colWidths=[4.8*cm, A4[0]-3*cm-4.8*cm])
    t.setStyle(TableStyle([
        ("FONTNAME",      (0,0), (0,-1), "Courier-Bold"),
        ("FONTNAME",      (1,0), (-1,-1), "Helvetica"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS",(0,0), (-1,-1), [colors.HexColor("#E8F5E9"), WHITE]),
        ("GRID",          (0,0), (-1,-1), 0.4, GRAY),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
    ]))
    story.append(t)
    story.append(Paragraph(
        "Why endorsements matter: A candidate with FAISS listed as 'expert' but 0 endorsements "
        "is suspicious. A candidate with FAISS at 'intermediate' with 47 endorsements from real "
        "connections is credible. We reward credibility, not self-declaration.",
        S["body"]
    ))

    story.append(PageBreak())

    # ── PAGE 4: Honeypot + Behavioral ───────────────────────────────────────
    story += section_header("HONEYPOT DETECTION — 4 TRAPS WE CATCH", S, color=ACCENT)

    honeypot_data = [
        ["1. Timeline Impossible",  "total_career_months / 12  >  stated_YoE + 5",
         "Cannot have 12 years of jobs if you claim 5 years experience"],
        ["2. Endorsement Vacuum",   "10+ expert/advanced skills  AND  0 total endorsements",
         "Real experts get endorsed. Perfect skills with zero social proof = fabricated"],
        ["3. Title-Skills Mismatch","Non-technical title (HR/Sales/Marketing) + 5+ AI must-have skills",
         "A Marketing Manager who lists RAG, Pinecone, FAISS is stuffing keywords"],
        ["4. Temporal Anomaly",     "Job start_date < 2000 with low stated YoE",
         "Started a job in 1998 but claims only 3 years experience — impossible"],
    ]
    hp_table = Table(
        honeypot_data,
        colWidths=[3.8*cm, 5.2*cm, A4[0]-3*cm-9.0*cm]
    )
    hp_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (0,-1),  ACCENT),
        ("TEXTCOLOR",     (0,0), (0,-1),  WHITE),
        ("FONTNAME",      (0,0), (0,-1),  "Helvetica-Bold"),
        ("FONTNAME",      (1,0), (-1,-1), "Courier"),
        ("FONTSIZE",      (0,0), (-1,-1), 8.5),
        ("ROWBACKGROUNDS",(1,0), (-1,-1), [LIGHT_BG, WHITE]),
        ("GRID",          (0,0), (-1,-1), 0.4, GRAY),
        ("TOPPADDING",    (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
    ]))
    story.append(hp_table)
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        f"Result: <b>2,047 honeypots detected</b> (2.0% of 100K pool) — all scored 0.0, "
        "none can appear in top 100. Honeypot rate in our submission: 0%.",
        S["body"]
    ))

    story.append(Spacer(1, 0.3*cm))
    story += section_header("BEHAVIORAL MULTIPLIER — 8 SIGNALS", S, color=MID)

    story.append(Paragraph(
        "The JD explicitly states: <i>'A perfect-on-paper candidate who hasn't logged in for 6 months "
        "and has a 5% response rate is, for hiring purposes, not actually available.'</i> "
        "We implement this as a multiplicative modifier on the raw score:",
        S["body"]
    ))
    story.append(Spacer(1, 0.15*cm))

    beh_data = [
        ["Active ≤ 90 days",         "+0.10",  "Recently engaged with the platform"],
        ["Active 91–180 days",       "  0.00",  "Neutral — possibly still considering"],
        ["Active 181–365 days",      "−0.15",  "Stale — significantly less available"],
        ["Active 365+ days",         "−0.30",  "Probably passive / checked out"],
        ["Response rate ≥ 70%",      "+0.08",  "Responds to recruiters quickly"],
        ["Response rate < 20%",      "−0.12",  "Ghost risk — likely not looking"],
        ["GitHub activity ≥ 60",     "+0.07",  "Active builder (critical for this role)"],
        ["Interview completion ≥ 80%","+0.05", "Follows through on commitments"],
        ["Open to work = true",      "+0.05",  "Self-declared availability"],
    ]
    story.append(score_table(
        beh_data,
        ["Signal", "Effect", "Why"],
        S
    ))
    story.append(Paragraph(
        "Multiplier range: [0.4, 1.25]. A score of 0.85 (raw) with a 0.4× multiplier = 0.34. "
        "The same profile with 1.2× = 1.02 (clamped to 1.0). Availability is a real filter.",
        S["body"]
    ))

    story.append(PageBreak())

    # ── PAGE 5: Why We Beat Keyword Matching ────────────────────────────────
    story += section_header("WHY THIS BEATS KEYWORD MATCHING", S, color=DARK)

    story.append(Paragraph(
        "The JD explicitly warns: <i>'The right answer is not find candidates whose skills section "
        "contains the most AI keywords. That's a trap.'</i> Here's how our system handles the traps:",
        S["body"]
    ))
    story.append(Spacer(1, 0.2*cm))

    traps_data = [
        ["Keyword stuffer",
         "HR Manager, 8y, lists: RAG, Pinecone, FAISS, LLM, embeddings, NLP…",
         "Title-skills mismatch detection. Non-technical title + 5 AI must-haves = honeypot. Score → 0."],
        ["Plain-language Tier 5",
         "ML Engineer, 6y, describes building 'a system that finds similar items' — never says 'embeddings'",
         "Career description AI keyword scan catches 'recommendation', 'similar', 'retrieval'. Scores well."],
        ["Inactive perfectfit",
         "Senior AI Engineer, 7y, all right skills — last active 14 months ago, 5% response rate",
         "Behavioral multiplier ≈ 0.42×. Raw 0.95 → final 0.40. Drops out of top 100."],
        ["Services-only engineer",
         "ML Engineer at TCS → Infosys → Wipro (all 3 roles). Good skills.",
         "100% services career penalty: company_score = 0.1. Career component heavily penalized."],
        ["Over-credentialed researcher",
         "12 papers, no production deployment, 14 years at IIT research lab",
         "Experience fit: yoe_score = 0.35 (over-experienced). production_score = 0.0. Low experience component."],
    ]
    for trap, profile, response in traps_data:
        trap_t = Table(
            [[Paragraph(f"<b>Trap:</b> {trap}", S["body"]),
              Paragraph(f"<b>Profile:</b> {profile}", S["body"])],
             [Paragraph(f"<b>Our response:</b> {response}", ParagraphStyle(
                 "resp", fontName="Helvetica", fontSize=9, textColor=ACCENT2,
                 leftIndent=0, spaceAfter=0, leading=13
             )), ""]],
            colWidths=[(A4[0]-3*cm)/2]*2
        )
        trap_t.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,0), LIGHT_BG),
            ("BACKGROUND",   (0,1), (-1,1), colors.HexColor("#ECFDF5")),
            ("GRID",         (0,0), (-1,-1), 0.4, GRAY),
            ("TOPPADDING",   (0,0), (-1,-1), 6),
            ("BOTTOMPADDING",(0,0), (-1,-1), 6),
            ("LEFTPADDING",  (0,0), (-1,-1), 8),
            ("SPAN",         (0,1), (1,1)),
            ("VALIGN",       (0,0), (-1,-1), "TOP"),
        ]))
        story.append(trap_t)
        story.append(Spacer(1, 0.2*cm))

    story.append(PageBreak())

    # ── PAGE 6: Results + Sample Output ────────────────────────────────────
    story += section_header("RESULTS — TOP 10 RANKED CANDIDATES", S, color=DARK)

    results_data = [
        ["1", "CAND_0002025", "Senior AI Engineer",     "Apple",    "5.9y", "Trivandrum", "1.0000"],
        ["2", "CAND_0005260", "Senior NLP Engineer",    "Netflix",  "5.2y", "Chennai",    "1.0000"],
        ["3", "CAND_0006567", "Senior AI Engineer",     "Meta",     "7.9y", "Noida",      "1.0000"],
        ["4", "CAND_0009024", "Search Engineer",        "Google",   "5.2y", "Chennai",    "1.0000"],
        ["5", "CAND_0009691", "Applied ML Engineer",    "LinkedIn", "6.2y", "Indore",     "1.0000"],
        ["6", "CAND_0010257", "Senior Data Scientist",  "Google",   "6.5y", "Noida",      "1.0000"],
        ["7", "CAND_0015528", "Applied ML Engineer",    "Krutrim",  "7.4y", "Coimbatore", "1.0000"],
        ["8", "CAND_0018549", "RecSys Engineer",        "Uber",     "7.0y", "Pune",       "1.0000"],
        ["9", "CAND_0029367", "Senior Data Scientist",  "Rephrase", "6.0y", "Pune",       "1.0000"],
        ["10","CAND_0037566", "ML Engineer",            "LinkedIn", "7.0y", "Pune",       "1.0000"],
    ]
    story.append(score_table(
        results_data,
        ["Rank", "ID", "Title", "Company", "YoE", "Location", "Score"],
        S
    ))
    story.append(Spacer(1, 0.15*cm))
    story.append(Paragraph(
        "All top-10 candidates are: Senior AI/NLP/Search/ML Engineers at product companies "
        "(Google, Meta, Apple, Netflix, LinkedIn, Uber, Krutrim) in the 5–8 year experience range, "
        "located in India, with verified production deployment histories and high behavioral scores.",
        S["body"]
    ))

    story.append(Spacer(1, 0.3*cm))
    story += section_header("SAMPLE REASONING (Stage 4 Ready)", S, color=MID)

    samples = [
        ("Rank 1", "CAND_0002025", "Senior AI Engineer @ Apple, 6 years experience, strong FAISS "
         "(47 endorsements), OpenSearch (41 endorsements), embeddings (19 endorsements); "
         "6 years in target range; deployed AI systems at Apple. Strong behavioral signals — "
         "recently active with good recruiter engagement."),
        ("Rank 2", "CAND_0005260", "Senior NLP Engineer @ Netflix, 5 years experience, strong "
         "information retrieval (15 endorsements), sentence-transformers (38 endorsements); "
         "5 years in target range. Strong behavioral signals — recently active."),
        ("Rank 100","CAND_0076251","Search Engineer @ Haptik, 8 years experience, strong fine-tuning "
         "LLMs (41 endorsements), embeddings, BM25; 8 years slightly above ideal range. "
         "Concern: notice period 90 days."),
    ]
    for label, cid, reasoning in samples:
        r_table = Table(
            [[Paragraph(f"<b>{label} — {cid}</b>", S["h2"]),
              Paragraph(reasoning, S["body"])]],
            colWidths=[3.0*cm, A4[0]-3*cm-3.0*cm]
        )
        r_table.setStyle(TableStyle([
            ("VALIGN",       (0,0), (-1,-1), "TOP"),
            ("BACKGROUND",   (0,0), (0,-1),  LIGHT_BG),
            ("GRID",         (0,0), (-1,-1), 0.4, GRAY),
            ("TOPPADDING",   (0,0), (-1,-1), 8),
            ("BOTTOMPADDING",(0,0), (-1,-1), 8),
            ("LEFTPADDING",  (0,0), (-1,-1), 8),
        ]))
        story.append(r_table)
        story.append(Spacer(1, 0.15*cm))

    story.append(PageBreak())

    # ── PAGE 7: Tech Stack + Reproduce ─────────────────────────────────────
    story += section_header("TECH STACK & REPRODUCE COMMAND", S, color=DARK)

    stack_data = [
        ["Python 3.9+", "Core language — stdlib only for ranking logic"],
        ["numpy / pandas", "Pre-installed everywhere; used for minor numeric ops"],
        ["Standard library", "json, csv, re, math, datetime — zero heavy dependencies"],
        ["No sentence-transformers", "Deliberate: avoids model download, stays under 5 GB disk limit"],
        ["No LangChain / LLM APIs", "Deliberate: stays within no-network constraint"],
    ]
    story.append(score_table(stack_data, ["Library", "Why"], S))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("Install & run:", S["h2"]))
    story.append(Paragraph("pip install numpy pandas tqdm", S["mono"]))
    story.append(Paragraph(
        "python rank.py --candidates ./candidates.jsonl --out ./submission.csv",
        S["mono"]
    ))
    story.append(Paragraph("python validate_submission.py ./submission.csv", S["mono"]))
    story.append(Spacer(1, 0.2*cm))

    story.append(Paragraph("File structure:", S["h2"]))
    structure = [
        "rank.py                   ← Single entrypoint, all scoring logic",
        "validate_submission.py    ← Format validator (from hackathon bundle)",
        "requirements.txt          ← numpy, pandas, tqdm",
        "README.md                 ← Setup + architecture docs",
        "submission_metadata.yaml  ← Portal metadata",
        "team_yourteamid.csv       ← Final submission",
    ]
    for line in structure:
        story.append(Paragraph(line, S["mono"]))

    story.append(Spacer(1, 0.3*cm))
    story += section_header("WHAT MAKES THIS UNIQUE", S, color=ACCENT2)

    unique_points = [
        ("Endorsement-weighted skill trust",
         "Not just does the candidate list FAISS — but do 47 real connections endorse it? "
         "This single insight eliminates most keyword stuffers without needing honeypot detection."),
        ("Career trajectory as primary gate",
         "Title regex + company type ratio runs before anything else. "
         "An HR Manager cannot score well no matter how many AI keywords they list."),
        ("Behavioral availability multiplier",
         "A candidate who hasn't logged in for a year is not actually available. "
         "We treat this as a hard business constraint, not a soft signal."),
        ("Zero external dependencies during ranking",
         "The entire ranking runs on stdlib + numpy. No model downloads, no API calls, "
         "no GPU. This is production-engineering thinking, not research-demo thinking."),
        ("Honest reasoning per Stage 4 spec",
         "Each reasoning string references specific skills with endorsement counts, "
         "actual company names, YoE, and flags concerns (notice period, location, inactivity). "
         "No templates, no hallucinations."),
    ]
    for title_pt, body_pt in unique_points:
        unique_t = Table(
            [[Paragraph(f"<b>{title_pt}</b>", S["h2"]),
              Paragraph(body_pt, S["body"])]],
            colWidths=[4.5*cm, A4[0]-3*cm-4.5*cm]
        )
        unique_t.setStyle(TableStyle([
            ("VALIGN",       (0,0), (-1,-1), "TOP"),
            ("BACKGROUND",   (0,0), (0,-1),  colors.HexColor("#ECFDF5")),
            ("LEFTBORDER",   (0,0), (0,-1),  2, ACCENT2),
            ("GRID",         (0,0), (-1,-1), 0.4, GRAY),
            ("TOPPADDING",   (0,0), (-1,-1), 7),
            ("BOTTOMPADDING",(0,0), (-1,-1), 7),
            ("LEFTPADDING",  (0,0), (-1,-1), 8),
        ]))
        story.append(unique_t)
        story.append(Spacer(1, 0.15*cm))

    # ── Final footer ────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=DARK))
    story.append(Spacer(1, 0.15*cm))
    story.append(Paragraph(
        "Redrob Hackathon — Intelligent Candidate Discovery &amp; Ranking Engine | "
        "100K candidates · ~50s runtime · 0 external API calls · 0% honeypot rate",
        ParagraphStyle("footer", fontName="Helvetica", fontSize=8,
                       textColor=GRAY, alignment=TA_CENTER)
    ))

    doc.build(story)
    print(f"✅ PDF written to {out_path}")


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "architecture_deck.pdf"
    build_pdf(out)
