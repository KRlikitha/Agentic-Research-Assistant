# Agentic Research Assistant: Intelligent Multi-Source Knowledge Synthesis Platform

An end-to-end AI-powered research automation platform built with **React.js**, **FastAPI**, **LangGraph**, **Qwen3.8-27B (Groq API)**, **SearXNG**, and **Docker**.

The platform takes a natural-language research topic or question, plans structured subtasks, dispatches four specialized research agents concurrently via LangGraph, retrieves verifiable web sources through SearXNG, performs iterative reflection and gap analysis, synthesizes a formal academic report, and formats a **two-column IEEE academic paper** with editable content and browser-native PDF export.

---

## Architecture & Workflow

```text
User Query
  → Research Planning (Module 3)
  → Task Assignment
  → Four Parallel Research Agents (Module 4):
      1. Background Research Agent
      2. Literature Research Agent
      3. Technical Research Agent
      4. Analysis Agent
  → SearXNG Information Retrieval & Page Extraction (Module 5)
  → Reflection & Source Consolidation (Module 6)
  → Gap Analysis & Iteration Decision (Module 7)
      ↳ Conditional Loop back to Task Assignment (up to MAX_RESEARCH_ITERATIONS)
  → Report Synthesis (Module 8)
  → IEEE Academic Paper Formatting & Citation Verification
  → Two-Column IEEE Preview, Live Editing & PDF Export
```

### Technology Stack

- **Frontend:** React.js, HTML5, CSS3, JavaScript (Vite)
- **Backend:** Python 3.10+ & FastAPI
- **Agent Orchestration:** LangGraph (`StateGraph` with parallel fan-out/fan-in and conditional loops)
- **Language Model:** Qwen3.8-27B (`qwen/qwen3.8-27b`) via the Groq API
- **Web Search:** SearXNG (JSON API + BeautifulSoup HTML text extraction)
- **API Communication:** REST API
- **Containerization:** Docker & Docker Compose

---

## Project Structure

```text
major_p/
├── .env.example                 # Environment variable template
├── docker-compose.yml           # SearXNG + Backend + Frontend services
├── searxng/
│   └── settings.yml             # SearXNG config with JSON output enabled
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── pytest.ini
│   ├── app/
│   │   ├── main.py              # FastAPI app & CORS setup
│   │   ├── config.py            # Environment settings
│   │   ├── errors.py            # Structured domain & integration exceptions
│   │   ├── api/routes.py        # REST API endpoints
│   │   ├── models/schemas.py    # Pydantic schemas
│   │   ├── services/
│   │   │   ├── groq_client.py   # Groq API client for Qwen3.8-27B
│   │   │   ├── searxng_client.py# SearXNG search, deduplication & HTML extraction
│   │   │   └── run_manager.py   # Async research execution & state manager
│   │   ├── agents/
│   │   │   ├── planner.py       # Research planning & task decomposition
│   │   │   ├── research_agents.py # 4 specialized agents
│   │   │   ├── reflection.py    # Reflection & global source consolidation
│   │   │   ├── gap_analysis.py  # Gap detection & iteration guard
│   │   │   ├── synthesizer.py   # Formal academic synthesis & citation guard
│   │   │   └── ieee_formatter.py# 13-part IEEE paper generator & reference formatter
│   │   └── graph/
│   │       ├── state.py         # Shared LangGraph ResearchState
│   │       └── workflow.py      # LangGraph nodes & conditional edges
│   └── tests/                   # Pytest unit & end-to-end workflow tests
└── frontend/
    ├── Dockerfile
    ├── nginx.conf
    ├── package.json
    └── src/
        ├── App.jsx
        ├── api/client.js
        ├── components/
        │   ├── Header.jsx
        │   ├── Dashboard.jsx
        │   ├── ResearchWorkspace.jsx
        │   ├── ResearchResults.jsx
        │   └── IeeePaperView.jsx
        └── styles/
            ├── global.css
            └── ieee-print.css   # IEEE two-column layout & @media print rules
```

---

## Configuration

1. Copy `.env.example` to `.env` in the repository root:
   ```bash
   cp .env.example .env
   ```
2. Set your Groq API key in `.env`:
   ```env
   GROQ_API_KEY=gsk_your_actual_groq_api_key
   GROQ_MODEL=qwen/qwen3.8-27b
   SEARXNG_URL=http://localhost:8080
   ```
   > **Note:** Obtain a Groq API key from [console.groq.com](https://console.groq.com/). Never commit `.env` or expose API keys in frontend code.

---

## Running with Docker Compose (Recommended)

Docker Compose starts **SearXNG** (with JSON search enabled via `searxng/settings.yml`), the **FastAPI backend**, and the **React frontend**:

```bash
docker compose up --build
```

- Frontend UI: `http://localhost:3000`
- Backend API & Docs: `http://localhost:8000/docs`
- SearXNG UI: `http://localhost:8080`

---

## Running Locally (Development Mode)

### 1. Start SearXNG
Run a local SearXNG container with JSON API enabled:
```bash
docker run -d --name searxng -p 8080:8080 -v ./searxng:/etc/searxng searxng/searxng:latest
```
*(Or point `SEARXNG_URL` in `.env` to an existing SearXNG instance with `formats: [html, json]` enabled.)*

### 2. Start the Backend (FastAPI)
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Start the Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## Running Tests

Run the backend unit and LangGraph end-to-end test suite:

```bash
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

Build the production frontend bundle:

```bash
cd frontend
npm run build
```

---

## REST API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Checks backend status, Groq API key configuration, and SearXNG reachability |
| `POST` | `/api/research` | Validates query and starts an async LangGraph research run |
| `GET` | `/api/research` | Lists recent research runs |
| `GET` | `/api/research/{run_id}` | Returns live stage progress, agent outputs, sources, report, and IEEE paper |
| `PUT` | `/api/research/{run_id}/ieee` | Saves user edits to IEEE title, author block, abstract, keywords, and sections |
| `POST` | `/api/research/{run_id}/ieee/regenerate` | Regenerates IEEE paper formatting with updated author details |

---

## Exporting the IEEE Paper as PDF

1. Open the **IEEE Paper & PDF** tab after a research run completes.
2. Optionally click **Edit Content & Author** to customize the author details, paper title, abstract, keywords, or sections I–VIII, and click **Save Changes**.
3. Click **Download as PDF**.
4. In the browser print dialog, select **Save as PDF** (recommended margins: *Default*, paper size: *Letter* or *A4*, *Background graphics* enabled if desired). The `@media print` stylesheet formats the output into a clean two-column IEEE manuscript.
