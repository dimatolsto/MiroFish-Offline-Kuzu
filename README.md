<div align="center">

<img src="./static/image/mirofish-offline-banner.png" alt="MiroFish Offline" width="100%"/>

# MiroFish-Offline

**Fully local fork of [MiroFish](https://github.com/666ghj/MiroFish) — no cloud APIs required. English UI.**

*A multi-agent swarm intelligence engine that simulates public opinion, market sentiment, and social dynamics. Entirely on your hardware.*

[![GitHub Stars](https://img.shields.io/github/stars/nikmcfly/MiroFish-Offline?style=flat-square&color=DAA520)](https://github.com/nikmcfly/MiroFish-Offline/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/nikmcfly/MiroFish-Offline?style=flat-square)](https://github.com/nikmcfly/MiroFish-Offline/network)
[![Docker](https://img.shields.io/badge/Docker-Build-2496ED?style=flat-square&logo=docker&logoColor=white)](https://hub.docker.com/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue?style=flat-square)](./LICENSE)

</div>

## What is this?

MiroFish is a multi-agent simulation engine: upload any document (press release, policy draft, financial report) or a pre-built graph JSON (including NetworkX node-link JSON), and it generates hundreds of AI agents with unique personalities that simulate the public reaction on social media. Posts, arguments, opinion shifts — hour by hour.

The [original MiroFish](https://github.com/666ghj/MiroFish) was built for the Chinese market (Chinese UI, Zep Cloud for knowledge graphs, DashScope API). This fork makes it **fully local and fully English**:

| Original MiroFish | MiroFish-Offline |
|---|---|
| Chinese UI | **English UI** (1,000+ strings translated) |
| Zep Cloud (graph memory) | **Kuzu (embedded graph DB)** |
| DashScope / OpenAI API (LLM) | **Ollama** (gemma3, llama3, etc.) |
| Zep Cloud embeddings | **Local embedding model** via Ollama (for example `embeddinggemma:300m`) |
| Cloud API keys required | **Zero cloud dependencies** |

## Workflow

1. **Graph Build** — Extracts entities and relationships from documents, or imports a pre-built graph JSON directly, including NetworkX node-link exports. Builds a knowledge graph with individual and group memory via Kuzu.
2. **Env Setup** — Generates hundreds of agent personas, each with unique personality, opinion bias, reaction speed, influence level, and memory of past events.
3. **Simulation** — Agents interact on simulated social platforms: posting, replying, arguing, shifting opinions. The system tracks sentiment evolution, topic propagation, and influence dynamics in real time.
4. **Report** — A ReportAgent analyzes the post-simulation environment, interviews a focus group of agents, searches the knowledge graph for evidence, and generates a structured analysis.
5. **Interaction** — Chat with any agent from the simulated world. Ask them why they posted what they posted. Full memory and personality persists.

## Screenshot

<div align="center">
<img src="./static/image/mirofish-offline-screenshot.jpg" alt="MiroFish Offline — English UI" width="100%"/>
</div>

## Quick Start

### Prerequisites

- Docker & Docker Compose (recommended), **or**
- Python 3.11+, Node.js 18+, Ollama

### Option A: Docker (easiest)

```bash
git clone https://github.com/nikmcfly/MiroFish-Offline.git
cd MiroFish-Offline
cp .env.example .env

# Start all services (Ollama, MiroFish)
docker compose up -d

# Pull the required models into Ollama (example defaults)
docker exec mirofish-ollama ollama pull gemma3:4b
docker exec mirofish-ollama ollama pull embeddinggemma:300m
```

Open `http://localhost:3000` — that's it.

### Option B: Manual

**1. Start Ollama & pull models**

```bash
ollama serve &
ollama pull gemma3:4b              # LLM example
ollama pull embeddinggemma:300m    # Embedding model example
```

**2. Configure & run backend**

```bash
cp .env.example .env
# Edit .env if your Ollama path or Kuzu DB path is non-default

cd backend
pip install -r requirements.txt
python run.py
```

`.venv/` is intentionally gitignored and should remain local. The embedded Kuzu database at `backend/uploads/kuzu/` is also gitignored, so local graph data is not pushed to the repo.

**3. Run frontend**

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`.

## Configuration

All settings are in `.env` (copy from `.env.example`):

```bash
# LLM — points to local Ollama (OpenAI-compatible API)
LLM_API_KEY=ollama
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL_NAME=gemma3:4b

# Embedded graph DB (no server)
KUZU_DB_PATH=./backend/uploads/kuzu/mirofish.kuzu

# Embeddings
EMBEDDING_MODEL=embeddinggemma:300m
EMBEDDING_BASE_URL=http://127.0.0.1:11434

# Hybrid search weights (vector + BM25s)
SEARCH_VECTOR_WEIGHT=0.5
SEARCH_KEYWORD_WEIGHT=0.5
SEARCH_RRF_K=60
SEARCH_BM25_TOP_K=100

# OASIS / CAMEL runtime
OPENAI_API_KEY=ollama
OPENAI_API_BASE_URL=http://127.0.0.1:11434/v1
OASIS_DISABLE_NEO4J_VISUALIZATION=true
```

Works with any OpenAI-compatible API — swap providers by changing `LLM_BASE_URL`/`LLM_API_KEY` and `OPENAI_API_BASE_URL`/`OPENAI_API_KEY`.

## Architecture

This fork introduces a clean abstraction layer between the application and the graph database:

```
┌─────────────────────────────────────────┐
│              Flask API                   │
│  graph.py  simulation.py  report.py     │
└──────────────┬──────────────────────────┘
               │ app.extensions['graph_storage']
┌──────────────▼──────────────────────────┐
│           Service Layer                  │
│  EntityReader  GraphToolsService         │
│  GraphMemoryUpdater  ReportAgent         │
└──────────────┬──────────────────────────┘
               │ storage: GraphStorage
┌──────────────▼──────────────────────────┐
│         GraphStorage (abstract)          │
│              │                            │
│    ┌─────────▼─────────┐                │
│    │   KuzuStorage      │                │
│    │  ┌───────────────┐ │                │
│    │  │ EmbeddingService│ ← Ollama       │
│    │  │ NERExtractor   │ ← Ollama LLM   │
│    │  │ SearchService  │ ← Hybrid search │
│    │  └───────────────┘ │                │
│    └───────────────────┘                │
└─────────────────────────────────────────┘
               │
        ┌──────▼──────┐
        │   Kuzu DB   │
        │  embedded   │
        └─────────────┘
```

**Key design decisions:**

- `GraphStorage` is an abstract interface — swap Kuzu for any other graph DB by implementing one class
- Dependency injection via Flask `app.extensions` — no global singletons
- Hybrid search: weighted Reciprocal Rank Fusion (RRF) over vector and BM25s rankings
- Synchronous NER/RE extraction via local LLM (replaces Zep's async episodes)
- All original dataclasses and LLM tools (InsightForge, Panorama, Agent Interviews) preserved

## Hardware Requirements

| Component | Minimum | Recommended |
|---|---|---|
| RAM | 16 GB | 32 GB |
| VRAM (GPU) | 10 GB (14b model) | 24 GB (32b model) |
| Disk | 20 GB | 50 GB |
| CPU | 4 cores | 8+ cores |

CPU-only mode works but is significantly slower for LLM inference. For lighter setups, use smaller models such as `gemma3:4b`.

## Use Cases

- **PR crisis testing** — simulate the public reaction to a press release before publishing
- **Trading signal generation** — feed financial news and observe simulated market sentiment
- **Policy impact analysis** — test draft regulations against simulated public response
- **Creative experiments** — someone fed it a classical Chinese novel with a lost ending; the agents wrote a narratively consistent conclusion

## License

AGPL-3.0 — same as the original MiroFish project. See [LICENSE](./LICENSE).

## Credits & Attribution

This is a modified fork of [MiroFish](https://github.com/666ghj/MiroFish) by [666ghj](https://github.com/666ghj), originally supported by [Shanda Group](https://www.shanda.com/). The simulation engine is powered by [OASIS](https://github.com/camel-ai/oasis) from the CAMEL-AI team.

**Modifications in this fork:**
- Backend migrated from Zep Cloud to local Kuzu + Ollama
- Entire frontend translated from Chinese to English (20 files, 1,000+ strings)
- All Zep references replaced with Kuzu-backed graph storage across the UI
- Rebranded to MiroFish Offline
