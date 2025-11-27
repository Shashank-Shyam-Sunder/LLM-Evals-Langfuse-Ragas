# LLM Evals - Smartphone Assistant Chatbot

## Overview

This project is a stage-wise, production-minded build of a smartphone assistant chatbot. It helps customers choose the best smartphone from a catalog by combining Large Language Models (LLMs), a vector database (Qdrant), and observability (Langfuse). The code you will run lives under `Stage_wise_codes`, organized as five progressive stages: Setup, Monitoring, User Feedback, Annotation, and Model-based Evaluation.

## Key Features & Capabilities

- AI-powered smartphone recommendations using OpenAI models
- Vector-based semantic search over device specs via Qdrant
- Conversational interface with context maintenance
- Observability and analytics via Langfuse
- Tool-oriented design with LangChain
- Robust error handling and clean shutdowns

## System Architecture (High-Level)

```
User → Stage code (LangChain Tools) → OpenAI LLM → Qdrant Vector Search → Response
            ↓
        Langfuse Observability ← Smartphone Dataset (smartphones.json)
```

## Stage-wise Codes (What to run and when)

The `Stage_wise_codes` folder contains runnable scripts you can execute independently or in sequence:

1) Stage 1 — Setup (`Stage1_Setup.py`)
   - Initializes environment and embeddings
   - Creates/updates the Qdrant collection from `smartphones.json`

2) Stage 2 — Monitoring (`Stage2_Monitoring.py`)
   - Wires Langfuse callbacks into your LLM toolchain
   - Confirms traces/observability are flowing

3) Stage 3 — User Feedback (`Stage3_User_feedback.py`)
   - Captures, logs, or forwards user feedback for later analysis

4) Stage 4 — Annotation (`Stage4_Annotation.py`)
   - Provides a path to annotate conversations, questions, or outputs for quality control

5) Stage 5 — Model-based Evaluation (`Stage5_Model_based_evaluation.py`)
   - Runs automated scoring/evaluation loops to assess response quality

Tip: You can run each stage on its own as long as the prerequisites are satisfied (e.g., Qdrant running and `.env` configured). Start with Stage 1 to ensure the vector store exists.

## How to Clone and Run

1) Clone the repository
```
git clone https://github.com/<your-org-or-user>/<your-repo>.git
cd LLM_Evals
```

2) Create a virtual environment and install dependencies
```
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements_project.txt
```

3) Create your environment file
- Use the example provided at `Stage_wise_codes/.env.example`
- Copy it to `Stage_wise_codes/.env` and fill in required keys
- Important: You must rename/copy `.env.example` to `.env` before running the stages. The code only loads variables from `Stage_wise_codes/.env`.

4) Start Qdrant (required)
- Windows PowerShell command (with persistent storage):
```
docker run -p 6333:6333 -p 6334:6334 `
  -v "${PWD}\data\qdrant_storage:/qdrant/storage" `
  qdrant/qdrant
```

- Adapting the command to your `.env` values:
  - The stage code reads `QDRANT_HOST`, `QDRANT_PORT`, and `QDRANT_API_KEY` from `Stage_wise_codes/.env`.
  - For a custom HTTP port (e.g., `QDRANT_PORT=7000`), map your host port to the container’s default 6333:
    - `docker run -p 7000:6333 -p 7001:6334 ...`
    - And set in `Stage_wise_codes/.env`:
      - `QDRANT_HOST=localhost`
      - `QDRANT_PORT=7000`
  - If Qdrant runs on a different machine, set `QDRANT_HOST` to that machine’s IP/DNS and open the mapped ports on that machine’s firewall. Example on the remote host:
    - `docker run -p 6333:6333 -p 6334:6334 ...`
    - On your local `.env`: `QDRANT_HOST=<remote-ip-or-dns>`, `QDRANT_PORT=6333`.
  - API key: local Docker defaults are unsecured; if you secure your Qdrant instance and have an API key, set `QDRANT_API_KEY` in `.env`. The stage scripts will pass it to the client.

5) (Optional) Start Langfuse via Docker Compose
- This repo includes an example compose file at `langfuse/docker-compose.yml`
- Steps:
  - Ensure Docker Desktop is running
  - Open a terminal at the project root
  - Run:
```
cd langfuse
docker compose up -d
```
- Once up, access the web UI at http://localhost:3000 and complete the initial setup.
- Copy the Langfuse public/secret keys and URL into your `.env` (see variables below).

6) Run the stages
```
cd Stage_wise_codes
python Stage1_Setup.py
python Stage2_Monitoring.py
python Stage3_User_feedback.py
python Stage4_Annotation.py
python Stage5_Model_based_evaluation.py
```

If you prefer to only run specific parts, you can execute the corresponding stage file directly.

## Environment Variables

Create `Stage_wise_codes/.env` (use `.env.example` as a template):

- OPENAI_API_KEY: Your OpenAI key
- QDRANT_HOST: e.g., localhost
- QDRANT_PORT: e.g., 6333
- QDRANT_API_KEY: Only if you use a secured Qdrant instance (optional for local Docker default)
- LANGFUSE_PUBLIC_KEY: Public key from Langfuse project (optional if not using Langfuse)
- LANGFUSE_SECRET_KEY: Secret key from Langfuse project (optional)
- LANGFUSE_HOST: e.g., http://localhost:3000
- LANGCHAIN_TRACING_V2: set to true to enable LangChain v2 tracing with Langfuse

How these are used in code:
- All stage scripts (Stage 1–5) automatically load `Stage_wise_codes/.env` at runtime and connect to Qdrant using `QDRANT_HOST`, `QDRANT_PORT`, and `QDRANT_API_KEY`. No code edits are required.

## Dataset

- `Stage_wise_codes/smartphones.json` contains the product catalog used to create embeddings and drive search.

## Troubleshooting & Common Pitfalls

- Qdrant not reachable
  - Symptom: connection errors on http://localhost:6333
  - Fix: Ensure Docker is running and the Qdrant container is up. Re-run the docker command above. Check port conflicts (6333/6334).

- Missing environment variables
  - Symptom: KeyErrors or auth failures
  - Fix: Copy `Stage_wise_codes/.env.example` to `.env` and fill values. Restart your shell to reload env if using a global loader.

- Empty or missing vector collection
  - Symptom: No search results or 0 vectors
  - Fix: Run `Stage1_Setup.py` after Qdrant is running to (re)create the collection from `smartphones.json`.

- Langfuse not showing traces
  - Symptom: No data in the Langfuse UI
  - Fix: Confirm Langfuse is running (`docker compose ps` in `langfuse/`), and that your `.env` has the correct public/secret keys and `LANGFUSE_HOST`. Make sure the monitoring stage or your app code initializes the Langfuse handler.

- Package install issues on Windows
  - Symptom: build errors during `pip install`
  - Fix: Upgrade pip (`python -m pip install --upgrade pip`) and retry. Ensure you’re using a supported Python version (3.8+).

## Notes on Features and Design

- The assistant focuses on realistic user advice (benefits over raw specs) while keeping answers concise when appropriate.
- Robust error handling includes retries and graceful exits (Ctrl+C) where relevant.
- Observability is first-class: integrate Langfuse via env vars to trace requests, latencies, and outcomes.

## License

This project is released under the MIT License. See the full text in [LICENSE](LICENSE).

## Questions or Issues

Running into problems locally? Please open a GitHub issue describing:
- What you tried to run (stage/script and command)
- Your OS, Python version, and any logs or error messages

We monitor issues and will help you get unstuck.

---

This repository is curated so remote users primarily run code under `Stage_wise_codes` with minimal setup friction. See the sections above to get started quickly.