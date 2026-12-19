<div align="center">

# Agentic RAG for Higher Education Admission Guidance

### Evidence-aware, multi-agent graduate admissions assistance

**CSE506 / AIML507 · Group 06 · University of Toronto case study**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/) [![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-243B53)](https://github.com/langchain-ai/langgraph) [![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-17A398)](https://www.trychroma.com/)

**Official project title:** `Agentic_RAG_for_Higher_Education_Admission_Guidance`

*Four cooperating AI agents, one central orchestrator, diversity-aware retrieval, claim-level evidence verification, and student-profile-aware guidance.*

</div>

---

## Overview

International applicants researching graduate education often encounter fragmented requirements, repeated search results, program-specific conditions presented without context, and advice that does not reflect their academic profile. This project investigates an **agentic Retrieval-Augmented Generation (RAG)** approach to University of Toronto graduate admission guidance.

The system takes an admission question and an **optional student profile**, retrieves relevant passages from a fixed university-oriented knowledge base, checks the support for candidate claims, and produces a **personalized requirement checklist with provenance references and explicit uncertainties**. It is an **academic research prototype**, not an official University of Toronto admissions service.

### What the application demonstrates

- **Four LLM-powered agents** with separate planning, research, verification, and guidance responsibilities.
- **LangGraph central orchestrator** controlling state, agent sequencing, sufficiency checks, and bounded re-retrieval (up to two retries).
- **ChromaDB semantic search** over 3,735 indexed admission-information chunks.
- **Diversity-aware evidence selection** to reduce repeated answer-level material in retrieved context.
- **Student-aware checklists**, supporting passage excerpts, source URLs, unknowns, and recommended next steps.
- **Traditional RAG baseline** and a UI comparison mode for research-oriented demonstrations.

## Application screenshots

The screenshots below show a **sample comparison-mode session** using a BSc in Computer Science and Engineering profile, a 3.5/4.0 CGPA, and IELTS 6.5. These are examples of the system interface and outputs—not official admissions eligibility decisions.

### 1. Question entry, student profile, and comparison mode

![Main Streamlit interface showing profile inputs, admission question, and comparison mode](assets/screenshots/ss1.webp)

### 2. Personalized eligibility checklist

![Personalized checklist comparing student profile details with retrieved admission criteria](assets/screenshots/ss2.webp)

### 3. Claim verification and supporting source passages

![Claim-level verification with support status, evidence excerpts, and source references](assets/screenshots/ss3.webp)

### 4. Additional verified claims and provenance

![Evidence panel showing further claims with relevance and support scores](assets/screenshots/ss4.webp)

### 5. Missing information, source limitations, and next steps

![Guidance output listing information gaps, provenance limitations, and recommended next steps](assets/screenshots/ss5.webp)

> **Screenshot location:** The five image files must be committed under `assets/screenshots/` using the exact names `ss1.webp` through `ss5.webp`. The image links above are relative so they render directly on GitHub.

## System architecture

```mermaid
flowchart TD
    A[Student question + optional academic profile] --> O[LangGraph central orchestrator]
    O --> P[Agent 1: Query Planner]
    P --> R[Agent 2: University Research]
    R <--> DB[(ChromaDB: 3,735 chunks)]
    R --> V[Agent 3: Evidence Verification & Filtering]
    V --> S{Evidence sufficient?}
    S -->|Yes| G[Agent 4: Personalized Academic Guidance]
    S -->|No, retry budget remains| R
    S -->|No, retry budget exhausted| G
    G --> F[Guidance + checklist + citations + limitations]
```

The **central orchestrator is not a fifth AI agent**: it manages the workflow and agent state. If verification finds that important evidence is missing, it can ask the research agent to search again, subject to a bounded retry budget. When evidence remains insufficient, the output should communicate that limitation rather than invent facts.

| Component | Responsibility | Typical output |
|---|---|---|
| **Agent 1 — Query Planner** | Interpret the question, degree level, program, user profile, constraints, and search needs. | Structured query plan and retrieval queries |
| **Agent 2 — University Research** | Search the vector store, select diverse passages, and extract candidate claims. | Retrieved passages and candidate facts |
| **Agent 3 — Evidence Verification & Filtering** | Check relevance, source support, and program alignment; flag unsupported or uncertain claims. | Supported/uncertain/rejected claims and evidence sufficiency |
| **Agent 4 — Personalized Academic Guidance** | Map supported requirements to the student's known qualifications without guessing equivalencies. | Actionable checklist, cited guidance, missing information |
| **LangGraph orchestrator** | Route stages, retain state, manage retries, and collect execution trace information. | Coordinated execution and telemetry |

The verification approach is **inspired by evidence filtering ideas in multi-agent RAG research, including MAIN-RAG**; it is not presented as an exact reproduction of any published algorithm.

## Data preparation and embeddings

The knowledge base was prepared from a **CPath-derived snapshot** containing Canadian university information. It was narrowed to a University of Toronto-focused collection through dataset inspection, university filtering, duplicate reduction, text normalization, and chunk construction.

| Preparation detail | Recorded value |
|---|---:|
| Records in original Canadian-university dataset | 23,971 |
| University of Toronto records identified before cleaning | 20,695 |
| Candidate Toronto records after cleaning/filtering | 7,489 |
| Distinct answer texts after deduplication | 1,167 |
| Source-answer URL entries | 1,396 |
| Indexed overlapping chunks | **3,735** |
| Chunk length / overlap | **180 words / 30 words** |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding size | **384 dimensions** |
| Vector store collection | `toronto_admission_rag` |

**Processing pipeline**

```text
Raw CPath-derived JSON
   -> inspect source fields and data quality
   -> restrict to University of Toronto scope
   -> normalize/clean responses and reduce duplicates
   -> preserve source URL and answer identifiers
   -> chunk cleaned text (180 words, 30-word overlap)
   -> generate 384-dimensional MiniLM embeddings
   -> persist embeddings, text, and metadata in ChromaDB
   -> perform similarity search + diversity-aware selection
```

The main saved artifacts include `data/toronto_rag_chunks.jsonl` and `data/toronto_source_corpus.jsonl`. Notebook files, where included, document preprocessing and indexing experiments. **Original source URLs represent dataset provenance; their current contents were not all independently checked live.** Some source metadata may be inconsistent or outdated.

## Retrieval and evidence control

The system compares **raw Top-K retrieval** with a **diversity-aware selection strategy**. The latter limits repeated items sharing an answer identifier or source URL to reduce repeated context. Retrieved passages retain their chunk IDs, source URLs, similarity information, and associated metadata.

The verification agent then classifies candidate claims as supported, uncertain, or rejected based on the available passages. This **internal support classification is not equivalent to independent factual accuracy or answer faithfulness**. Answers can still be incomplete or misstate whether a requirement applies generally or to a particular department.

## Evaluation

### A. Offline retrieval benchmark — 12 questions

The reproducible retrieval-only comparison used `evaluation/test_questions.csv` and `evaluation/run_evaluation.py`. This comparison does **not** require Gemini calls.

| Metric | Raw Top-10 retrieval | Diversity-aware retrieval |
|---|---:|---:|
| Mean answer-level redundancy | **20.83%** | **12.78%** |
| Mean unique source URLs | **7.25** | **7.83** |

The observed reduction in mean answer-level redundancy is **8.05 percentage points**, or approximately **38.6% relative to the raw-retrieval value**. These results show retrieval diversity, **not** a measured improvement in final-answer correctness.

### B. Preliminary end-to-end comparison — 2 successful paired questions

The evaluation pipeline also supports a Gemini-backed comparison between the traditional baseline and the four-agent approach. Based on two fully completed paired cases (Q01–Q02) from the inspected saved evaluation artifacts:

| Metric | Traditional RAG | Four-agent RAG |
|---|---:|---:|
| Mean response latency | **2.62 s** | **9.12 s** |
| Mean LLM calls | **1.00** | **4.00** |
| Independent answer correctness | Not evaluated | Not evaluated |
| Independent final-answer faithfulness | Not evaluated | Not evaluated |

**Important evaluation limitation:** Later attempts in the 12-question end-to-end run encountered Gemini rate-limit errors (`429 RESOURCE_EXHAUSTED`). Rows recording partial or failed execution must **not** be treated as successful comparable answers. The two-case measurements are preliminary; they are not sufficient to claim superior overall answer quality. Latency and call counts depend on API conditions and whether re-retrieval is triggered.

The project records additional telemetry such as token usage, claim counts, retries, and source references. These should be interpreted with the execution status of each test case.

## Repository structure

```text
.
├── README.md
├── app.py                          # Streamlit front end
├── requirements.txt               # Python dependencies
├── .env.example                   # Template only; no secrets
├── assets/
│   └── screenshots/
│       ├── ss1.webp
│       ├── ss2.webp
│       ├── ss3.webp
│       ├── ss4.webp
│       └── ss5.webp
├── src/
│   ├── agents/                    # Four agent implementations
│   ├── retrieval/                 # Vector store and retrieval logic
│   ├── pipeline/                  # Traditional and agentic pipelines
│   ├── models/                    # Structured schemas
│   ├── utils/                     # LLM client and utilities
│   ├── config.py
│   └── orchestrator.py            # LangGraph state and routing
├── data/                          # Processed sample/corpus data
├── chroma_db/                     # Persistent vector database, if distributed
├── evaluation/
│   ├── test_questions.csv
│   └── run_evaluation.py
├── results/                       # Actual measured outputs
├── demo/                          # Example inputs and outputs
├── tests/
├── report/                        # Group06_Report.pdf + editable source
└── slides/                        # Group06_Slides.pdf + .pptx
```

> This tree describes the **intended complete submission layout**. Before final submission, verify that `report/`, `slides/`, `.env.example`, and all mandatory files are actually committed; a folder shown here does not mean it is already present in the remote repository.

## Run locally

**Requirements:** Python 3.11, a valid Gemini API key, the packages in `requirements.txt`, and the matching ChromaDB index. Run commands from the repository root.

```bash
python -m venv .venv
```

On Windows CMD:

```bat
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Create a local `.env` from `.env.example` and configure the values required by `src/config.py`:

```dotenv
GEMINI_API_KEY=YOUR_PRIVATE_KEY
GEMINI_MODEL=YOUR_VERIFIED_AVAILABLE_MODEL_ID
CHROMA_DB_DIR=chroma_db
CHROMA_COLLECTION_NAME=toronto_admission_rag
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
MAX_RETRIEVAL_RETRIES=2
```

Use a **real API model ID available to your Gemini project**; the name above is a placeholder. **Never commit `.env` or an API key.** The ChromaDB folder should contain the matching `chroma.sqlite3` and its UUID-named vector index directory. Merely copying an empty database folder will not restore the 3,735 indexed chunks.

Start the application:

```bash
streamlit run app.py
```

Then visit `http://localhost:8501` in your browser.

## Run evaluations

**Offline retrieval only (no Gemini key required):**

```bash
python evaluation/run_evaluation.py --retrieval-only
```

**Short end-to-end test (makes Gemini API calls):**

```bash
python evaluation/run_evaluation.py --limit 2
```

**Full test set (makes multiple Gemini API calls):**

```bash
python evaluation/run_evaluation.py
```

Evaluation outputs are written to `results/`, including `retrieval_comparison.csv`, `retrieval_redundancy_chart.png`, `end_to_end_comparison.csv`, and `end_to_end_detailed.json`. Existing output files may be overwritten by a new completed run. **Back up important results before rerunning.** Cloud/API rate limits may interrupt longer runs.

## Live demonstration

This application uses a Streamlit interface. It has been demonstrated locally and through Streamlit Community Cloud. A deployed instance requires the same indexed knowledge base and Gemini API configuration as the local version.

**To add your live app link**, replace this line with the actual deployed URL after verifying it works:

Live demo URL: https://aiml507group06agenticragforhighereducationadmissionguidance-x8.streamlit.app/

Suggested demo flow: enter an admission question → optionally provide BSc, discipline, GPA, university, and language scores → run the four-agent workflow → inspect checklist and source evidence → switch to the Traditional RAG baseline for comparison → review the agent workflow trace.

## Limitations and responsible use

- **Research prototype:** Not affiliated with, operated by, or endorsed by the University of Toronto.
- **Static corpus:** Source URLs are historical/provenance references and are **not guaranteed to reflect current university requirements**.
- **Program specificity:** Documents, English scores, grade thresholds, application dates, and funding vary by program, intake, and applicant status.
- **No automatic credential equivalence:** A CGPA from another education system must not be declared equivalent to a Canadian grade without appropriate confirmation.
- **Verification is corpus-bound:** A claim judged supported by a retrieved passage is not automatically externally fact-checked.
- **Evaluation scope:** Retrieval diversity was measured on 12 questions; the inspected, fully successful end-to-end paired sample was only 2 questions. Do not report unsupported accuracy or faithfulness percentages.
- **External dependency:** Gemini availability, quotas, structured generation, and memory limits can affect performance.

Applicants should independently confirm any decision-critical requirement using the **current official departmental and School of Graduate Studies pages**.

## Academic submission notes

**Group:** 06  
**Course:** CSE506 / AIML507  
**Project:** `Agentic_RAG_for_Higher_Education_Admission_Guidance`

The academic package should include an **IEEE-format 4–6-page report (excluding references)**, its editable LaTeX/Word source, presentation in PDF and PPTX, runnable source code, sample data or clear access instructions, an evaluation script, and saved measured results. Include the group members' actual contributions and verified citations in the final report.

---

<div align="center">

**Evidence before assertions · Personalized guidance with uncertainty · Reproducible evaluation**

</div>
