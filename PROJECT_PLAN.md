# InsightOps — Enterprise Internal Knowledge Ops & Incident Intelligence

> **Project 1 of 8 — Agentic RAG Learning Journey**
> Author: Swarup Saha · Role: Technical Lead & GenAI Engineer
> Stack: LangChain · LangGraph · LangSmith · Ragas · Voyage AI · Redis · MongoDB Atlas · MCP · Azure OpenAI · Next.js
> Difficulty: Intermediate · Duration: 4 weeks

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Core Capabilities](#3-core-capabilities)
4. [Tech Stack](#4-tech-stack)
5. [Datasets](#5-datasets)
6. [System Architecture](#6-system-architecture)
7. [Ingestion Pipeline](#7-ingestion-pipeline)
8. [Query Pipeline (LangGraph)](#8-query-pipeline-langgraph)
9. [Semantic Cache Design](#9-semantic-cache-design)
10. [MCP Tool Layer](#10-mcp-tool-layer)
11. [Proactive Incident Agent](#11-proactive-incident-agent)
12. [Observability & Evaluation](#12-observability--evaluation)
13. [Folder Structure](#13-folder-structure)
14. [API Contracts](#14-api-contracts)
15. [Environment Variables](#15-environment-variables)
16. [Development Plan (4 Weeks)](#16-development-plan-4-weeks)
17. [What You Learn](#17-what-you-learn)

---

## 1. Project Overview

**InsightOps** is a production-grade, AI-powered internal knowledge assistant for engineering teams. It ingests documents from multiple internal sources — GitHub READMEs, Confluence pages, Notion exports, Jira tickets, and incident postmortems — and makes them searchable through a natural-language chat interface with grounded, cited answers in under 2 seconds.

Engineers ask questions like:

- *"How do we rotate AWS keys in the auth service?"*
- *"What caused the November 2024 Redis cascade failure?"*
- *"Who owns the payments microservice and what's the runbook?"*
- *"Summarise all P1 incidents in Q1 2025 involving the database tier."*

A **Slack bot** surfaces answers directly in channels. A **proactive LangGraph agent** monitors new incidents and automatically alerts teams when a new ticket matches a historical postmortem — before the on-call engineer even begins investigating.

This is the **foundation project** of an 8-project journey. It introduces LangChain, LangGraph, LangSmith, Redis L1+L2 semantic cache, and MCP tool building in one cohesive system.

---

## 2. Problem Statement

Every engineering organisation suffers from **knowledge fragmentation**. Runbooks live in Confluence. Post-mortems live in Notion. Code docs live in GitHub. Tickets and incident history live in Jira. Architecture decisions live in someone's two-year-old Slack message.

The cost is real:

- A new engineer spends 2–3 weeks just learning *where* information lives, not the systems themselves.
- When a production incident fires at 2am, the on-call engineer spends ~45 minutes hunting across five tools for the runbook, the previous similar incident, and the service owner — 45 minutes of downtime that could have been 5.
- Existing search (Confluence search, GitHub code search, Jira filters) is keyword-based and siloed. It can't understand intent, can't synthesise across sources, and can't recognise that *"how do we rotate credentials"* and *"what is the process for key rotation"* are the same question.

There is also a second, less visible problem: **incident pattern blindness**. When a new incident is raised, the investigating engineer has no easy way to check whether something similar happened before, what caused it, and how it was resolved. That institutional memory is lost to team turnover and buried in closed tickets.

**InsightOps solves both.** A single natural-language interface over all internal knowledge, with:

- Sub-2-second answers with source citations
- No LLM call for repeated or semantically similar questions (Redis L1 + L2 semantic cache)
- Proactive alerting when new incidents match historical patterns
- Full observability — every query traced, every answer scored in CI

---

## 3. Core Capabilities

### Conversational Knowledge Retrieval
Engineers type natural-language questions and receive streamed, source-cited answers. The system searches all indexed sources simultaneously and synthesises one coherent answer. Every answer cites the exact document, section, and URL it came from.

### Multi-Source Document Ingestion
Documents are pulled through dedicated connectors — GitHub (API), Confluence (REST), Notion (API), Jira (REST), and manual uploads (PDF/Word/Markdown). Ingestion runs asynchronously in the background and never blocks live queries. Documents are chunked, embedded with Voyage AI, and stored in MongoDB Atlas with full source/type/author/version metadata.

### Two-Layer Semantic Cache
The architectural heart of InsightOps. Every query passes through two cache layers before the LLM is ever called:

- **L1 — Exact match (Redis):** a hash of the normalised query. Identical questions (even from a different user) return in **< 10 ms**. No embedding, no retrieval, no LLM call.
- **L2 — Semantic similarity (Redis vector):** the query is embedded and compared against cached query embeddings. At cosine similarity **≥ 0.95**, the cached answer returns in **< 50 ms**. *"How do we deploy to production?"* and *"What is our deployment process?"* resolve to the same answer.

Only when both layers miss does full retrieval + generation run.

### Proactive Incident Agent
A separate LangGraph agent subscribes to Jira webhooks. On a new incident, it embeds the description, finds the 3 most similar past incidents, and posts a structured Slack message (summary, resolution, time-to-resolve, resolver) **within 30 seconds** of ticket creation.

### Slack Bot Interface
Engineers mention `@InsightOps <question>` in any channel. The bot calls the query pipeline and replies in-thread using Block Kit — answer in a section block, citations as context blocks with links, and a badge showing L1 / L2 / live-retrieval source and latency.

### Full Observability
Every query is traced in LangSmith (node sequence, per-node latency, tokens, retrieval scores, cache hit/miss). Ragas runs in CI on every PR scoring faithfulness and answer relevancy; the build fails if faithfulness drops below **0.85**.

---

## 4. Tech Stack

### Core AI / RAG

| Layer | Technology | Purpose |
|---|---|---|
| Orchestration | **LangGraph** | Stateful query pipeline graph + proactive agent |
| RAG framework | **LangChain** | Document loaders, text splitters, chains |
| LLM | **Azure OpenAI GPT-4o** | Answer generation, streaming |
| Embeddings | **Voyage AI `voyage-context-3`** | Context-aware chunk embeddings (1024-dim) |
| Reranker | **Voyage AI `rerank-2.5`** | Rerank top-N retrieved chunks before generation |
| Vector DB | **MongoDB Atlas Vector Search** | Hybrid vector + BM25 search |
| Cache L1 | **Redis** (exact hash) | Near-zero latency for identical queries |
| Cache L2 | **Redis** (vector similarity) | Semantic cache — no LLM for similar questions |
| Observability | **LangSmith** | Trace every node, latency, token cost |
| Evaluation | **Ragas** | Faithfulness, answer relevancy, context recall in CI |
| MCP tools | **MCP SDK (Python)** | Custom tools: GitHub search, Jira lookup, Confluence fetch |

### Backend

| Layer | Technology |
|---|---|
| API server | **FastAPI** (Python 3.11+) |
| Task queue | **Celery + Redis** (async ingestion jobs) |
| Streaming | **FastAPI SSE** (Server-Sent Events) |
| Auth | **JWT** (python-jose) |
| DB driver | **Motor** (async MongoDB) |
| Config | **Pydantic Settings** + `.env` |

### Frontend

| Layer | Technology |
|---|---|
| UI framework | **Next.js 14** (App Router) |
| Streaming chat | **Vercel AI SDK** (`useChat`) |
| Components | **Shadcn UI** + **Tailwind CSS** |
| Slack bot | **Slack Bolt for Python** |

### Infrastructure

| Layer | Technology |
|---|---|
| Containerisation | **Docker** + **Docker Compose** |
| Deployment | **Azure Container Apps** |
| Storage | **Azure Blob Storage** (raw documents) |
| Queue | **Azure Service Bus** (ingestion events) |
| Secrets | **Azure Key Vault** |
| CI/CD | **GitHub Actions** |

---

## 5. Datasets

### Primary datasets (public — development & evaluation)

#### 1. NVIDIA TechQA-RAG-Eval
- **Source:** Hugging Face — `nvidia/TechQA-RAG-Eval`
- **URL:** https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval
- **Contents:** ~1,800 technical Q&A pairs from real IBM developer forums, each paired with reference documentation. Built for benchmarking RAG retrieval.
- **Use:** Seed the vector DB as the initial knowledge base; use the Q&A pairs as a Ragas evaluation benchmark.
- **License:** Commercial and non-commercial use permitted

#### 2. RAGBench — TechQA Subset
- **Source:** Hugging Face — `rungalileo/ragbench` (subset: `techqa`)
- **URL:** https://huggingface.co/datasets/rungalileo/ragbench
- **Contents:** 1,810 IBM technical-support RAG rows with question, context, reference answer, and pre-computed faithfulness labels.
- **Use:** Primary CI evaluation dataset. Run Ragas on every PR; gate at faithfulness ≥ 0.85.
- **License:** Apache 2.0

#### 3. Console-AI IT Helpdesk Synthetic Tickets
- **Source:** Hugging Face — `Console-AI/IT-helpdesk-synthetic-tickets`
- **URL:** https://huggingface.co/datasets/Console-AI/IT-helpdesk-synthetic-tickets
- **Contents:** Synthetic IT support tickets — software issues, infra incidents, access requests, escalations.
- **Use:** Incident-history corpus. The proactive agent matches new Jira incidents against these for the 3 most similar past tickets and resolutions.
- **License:** Open

#### 4. Multilingual Customer Support Tickets
- **Source:** Kaggle — `tobiasbueck/multilingual-customer-support-tickets`
- **URL:** https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets
- **Contents:** Real-world-styled support tickets with issue type, resolution steps, category tags, and business-context metadata.
- **Use:** Supplement the incident corpus with richer resolution-pattern diversity for the proactive agent.
- **License:** Open

### Supplement — simulate a real internal knowledge base

To make the corpus feel production-scale, ingest public technical docs via connectors:

| Source | How | Notes |
|---|---|---|
| **GitHub READMEs** *(required core)* | LangChain `GithubFileLoader` | Repos: `langchain-ai/langchain`, `tiangolo/fastapi`, `facebook/react`, `microsoft/autogen` — ~50,000+ markdown files |
| **HuggingFace docs** *(optional scale-up)* | Web scraper | https://huggingface.co/docs |
| **LangChain docs** *(optional scale-up)* | Sitemap loader | https://python.langchain.com/docs |

The GitHub READMEs alone give a realistic ~50K-file demo corpus. Adding the optional sources scales it to **~100,000+ documents** for a genuinely production-scale demo. Licenses: open source (MIT / Apache 2.0 per repo).

---

## 6. System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          InsightOps Architecture                         │
└─────────────────────────────────────────────────────────────────────────┘

  CLIENTS
  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
  │  Next.js     │   │  Slack Bot   │   │  REST API    │
  │  Chat UI     │   │  (Bolt SDK)  │   │  (external)  │
  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘
         │                  │                  │
         └──────────────────┼──────────────────┘
                            │ HTTPS / SSE
                    ┌───────▼────────┐
                    │   FastAPI      │
                    │   API Server   │
                    │  (stateless)   │
                    └───────┬────────┘
                            │
              ┌─────────────▼──────────────┐
              │     LangGraph Query Graph   │
              │  ┌─────────────────────┐   │
              │  │ Node 1: Normalize   │   │
              │  │ Node 2: L1 Cache    │   │
              │  │ Node 3: L2 Cache    │   │
              │  │ Node 4: Retrieve    │   │
              │  │ Node 5: Rerank      │   │
              │  │ Node 6: Generate    │   │
              │  │ Node 7: Cache Write │   │
              │  └─────────────────────┘   │
              └──────┬──────────┬──────────┘
                     │          │
         ┌───────────▼─┐   ┌───▼────────────────┐
         │  Redis       │   │  MongoDB Atlas      │
         │  L1 (hash)   │   │  Vector Search      │
         │  L2 (vector) │   │  (voyage-context-3) │
         └─────────────┘   └────────────────────┘
                                      ▲
                            ┌─────────┴──────────┐
                            │  Ingestion Pipeline  │
                            │  (async / Celery)    │
                            └─────────┬────────────┘
                                      │
         ┌────────────────────────────┼────────────────────────────┐
   ┌─────▼──────┐            ┌───────▼──────┐            ┌───────▼──────┐
   │  GitHub    │            │  Confluence  │            │  Jira /      │
   │  READMEs   │            │  Notion      │            │  Incident DB │
   │  (MCP)     │            │  (MCP)       │            │  (MCP)       │
   └────────────┘            └──────────────┘            └──────────────┘

  OBSERVABILITY
  ┌───────────────┐   ┌───────────────┐   ┌────────────────────┐
  │  LangSmith    │   │  Ragas CI     │   │  Azure Monitor     │
  │  (all traces) │   │  (eval suite) │   │  (infra metrics)   │
  └───────────────┘   └───────────────┘   └────────────────────┘

  PROACTIVE AGENT (separate LangGraph graph)
  ┌─────────────────────────────────────────────────────────────┐
  │  Trigger: new Jira incident created (webhook)               │
  │  Agent: retrieve similar past incidents → compare patterns  │
  │  Action: post Slack alert with matched postmortem links     │
  └─────────────────────────────────────────────────────────────┘
```

---

## 7. Ingestion Pipeline

The pipeline is **async and batch-driven**. It runs independently of the query path and never blocks user requests. Documents are added via manual upload (API), scheduled jobs (nightly GitHub/Confluence sync), or webhook triggers (Jira ticket created/updated).

```
Raw Source
    │
    ▼
[1] SOURCE CONNECTORS (MCP tools + LangChain loaders)
    │  GitHub: GithubFileLoader → markdown / READMEs
    │  Confluence: ConfluenceLoader → pages → strip to text
    │  Notion: NotionDBLoader → page content + metadata
    │  Jira: custom MCP tool → ticket title + description + comments
    │  File upload: PyMuPDF (PDF) + python-docx (Word) + plain text
    ▼
[2] PRE-PROCESSING
    │  Normalize whitespace, strip HTML
    │  Extract metadata: source_type, source_url, doc_id, version,
    │                    author, created_at, updated_at, team_tag
    │  Deduplicate: hash(content) → skip if already indexed
    ▼
[3] CHUNKING (LangChain RecursiveCharacterTextSplitter)
    │  chunk_size: 512 tokens  ·  chunk_overlap: 64 tokens
    │  Special rule: code blocks (```...```) are NEVER split mid-block
    │  Each chunk inherits parent doc metadata
    ▼
[4] EMBEDDING (Voyage AI voyage-context-3)
    │  Input: chunk text + document title (contextualised embedding)
    │  Batch size: 128 chunks / call  ·  Output: 1024-dim vectors
    ▼
[5] UPSERT (MongoDB Atlas — insightops.documents)
    │  Upsert on _id = hash(doc_id + chunk_index) → idempotent re-indexing
    ▼
[6] CACHE INVALIDATION (event-driven)
    │  On upsert: publish { doc_id, version } to Redis pub/sub
    │  Listener evicts all L2 entries tagged with that doc_id
    ▼
[7] INDEX CONFIRMATION
       Log to LangSmith: chunks_added / updated / skipped
       Update last_sync_at per source in MongoDB
```

### Stored document shape

```python
{
  "_id": "chunk_id",                       # hash(doc_id + chunk_index)
  "doc_id": "github-langchain-readme-v3",
  "source_type": "github",                 # github | confluence | notion | jira | upload
  "source_url": "https://...",
  "team_tag": "platform",                  # platform | payments | auth | ...
  "content": "chunk text...",
  "embedding": [0.021, -0.034, ...],       # 1024-dim
  "metadata": { "author": ..., "created_at": ..., "updated_at": ..., "version": ... },
  "indexed_at": "ISODate(...)"
}
```

### Worker pattern

```python
# ingestion/worker.py
from langchain.text_splitter import RecursiveCharacterTextSplitter
from voyageai import Client as VoyageClient
from motor.motor_asyncio import AsyncIOMotorClient
import hashlib

voyage = VoyageClient()
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=64,
    separators=["\n\n", "\n", "```", " ", ""],
)

async def ingest_document(doc: dict, mongo: AsyncIOMotorClient) -> None:
    chunks = splitter.split_text(doc["content"])
    embeddings = voyage.embed(
        [f"{doc['title']}\n{chunk}" for chunk in chunks],
        model="voyage-context-3",
    ).embeddings

    collection = mongo["insightops"]["documents"]
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        chunk_id = hashlib.sha256(f"{doc['doc_id']}_{i}".encode()).hexdigest()
        await collection.update_one(
            {"_id": chunk_id},
            {"$set": {
                "doc_id": doc["doc_id"],
                "source_type": doc["source_type"],
                "source_url": doc["source_url"],
                "team_tag": doc.get("team_tag", "general"),
                "content": chunk,
                "embedding": embedding,
                "metadata": doc["metadata"],
            }},
            upsert=True,
        )

    await publish_invalidation_event(doc["doc_id"])
```

---

## 8. Query Pipeline (LangGraph)

A LangGraph `StateGraph` with 7 nodes. Each node is a pure function that receives and returns the graph state.

### State

```python
# query/state.py
from typing import TypedDict

class QueryState(TypedDict):
    query_raw: str
    query_normalized: str
    query_embedding: list[float]
    conversation_history: list[dict]
    cache_hit: bool
    cache_source: str          # "L1" | "L2" | "none"
    retrieved_chunks: list[dict]
    reranked_chunks: list[dict]
    answer: str
    citations: list[dict]
    langsmith_run_id: str
```

### Nodes

| # | Node | Action | Latency |
|---|---|---|---|
| 1 | **Normalize** | Resolve pronouns/context from history; lowercase, strip punctuation, dedup whitespace. *"What caused it?"* → *"What caused the Nov 2024 Redis failure?"* | — |
| 2 | **L1 Cache Check** | MD5 hash of normalized query → Redis `l1:{hash}`. Hit ⇒ `cache_source="L1"`, return. | ~5 ms |
| 3 | **L2 Cache Check** | Embed query → KNN on Redis vector index. Cosine ≥ 0.95 ⇒ hit. Verify cached citations still match indexed doc versions. | ~40 ms |
| 4 | **Hybrid Retrieve** | Atlas `$vectorSearch` + `$search` (BM25), top-20 each → merge & dedup. Filter by `team_tag` if implied. | — |
| 5 | **Rerank** | Voyage `rerank-2.5` on the 20 candidates → keep top 5. | — |
| 6 | **Generate** | Build prompt (top-5 chunks + history); stream from Azure OpenAI GPT-4o; extract citations; enforce grounding (no hallucination). | — |
| 7 | **Cache Write** | Write L1 (`SET l1:{hash}` EX 86400) + L2 (embedding + answer + citations + doc_tags). Tag with doc_ids for future invalidation. | — |

### Graph wiring

```python
# query/graph.py
from langgraph.graph import StateGraph, END

def build_query_graph():
    graph = StateGraph(QueryState)

    graph.add_node("normalize",   normalize_node)
    graph.add_node("l1_cache",    l1_cache_node)
    graph.add_node("l2_cache",    l2_cache_node)
    graph.add_node("retrieve",    retrieve_node)
    graph.add_node("rerank",      rerank_node)
    graph.add_node("generate",    generate_node)
    graph.add_node("cache_write", cache_write_node)

    graph.set_entry_point("normalize")
    graph.add_edge("normalize", "l1_cache")

    graph.add_conditional_edges("l1_cache", route_after_l1, {"hit": END, "miss": "l2_cache"})
    graph.add_conditional_edges("l2_cache", route_after_l2, {"hit": END, "miss": "retrieve"})

    graph.add_edge("retrieve",    "rerank")
    graph.add_edge("rerank",      "generate")
    graph.add_edge("generate",    "cache_write")
    graph.add_edge("cache_write", END)

    return graph.compile()
```

---

## 9. Semantic Cache Design

### L1 — Exact cache

```python
# cache/l1.py
import hashlib
import redis.asyncio as redis

async def l1_get(query_normalized: str, r: redis.Redis) -> str | None:
    key = f"l1:{hashlib.md5(query_normalized.encode()).hexdigest()}"
    return await r.get(key)

async def l1_set(query_normalized: str, answer: str, r: redis.Redis) -> None:
    key = f"l1:{hashlib.md5(query_normalized.encode()).hexdigest()}"
    await r.setex(key, 86400, answer)  # 24h TTL
```

### L2 — Semantic vector cache

```python
# cache/l2.py
import json
from uuid import uuid4
import numpy as np
from redis.commands.search.query import Query

SIMILARITY_THRESHOLD = 0.95  # tune via LangSmith near-miss logs

async def l2_get(query_embedding: list, r) -> dict | None:
    results = await r.ft("l2_cache_idx").search(
        Query("*=>[KNN 1 @embedding $vec AS score]")
            .sort_by("score")
            .return_fields("answer", "citations", "doc_tags", "score")
            .dialect(2),
        query_params={"vec": np.array(query_embedding, dtype=np.float32).tobytes()},
    )
    if results.total > 0 and float(results.docs[0].score) >= SIMILARITY_THRESHOLD:
        top = results.docs[0]
        return {"answer": top.answer, "citations": json.loads(top.citations)}
    return None

async def l2_set(embedding: list, answer: str, citations: list, doc_tags: list, r) -> None:
    key = f"l2:{uuid4()}"
    await r.hset(key, mapping={
        "embedding":  np.array(embedding, dtype=np.float32).tobytes(),
        "answer":     answer,
        "citations":  json.dumps(citations),
        "doc_tags":   json.dumps(doc_tags),
    })
    await r.expire(key, 86400)
```

### Invalidation on document update

```python
# cache/invalidation.py
import json

async def invalidate_by_doc_id(doc_id: str, r) -> None:
    """Called by the ingestion worker when a document is updated.
    L1 ages out via 24h TTL — acceptable for internal docs."""
    async for key in r.scan_iter(match="l2:*"):
        doc_tags = json.loads(await r.hget(key, "doc_tags") or "[]")
        if doc_id in doc_tags:
            await r.delete(key)
```

> Note: `scan_iter` is used instead of `KEYS *` to avoid blocking Redis on large keyspaces.

---

## 10. MCP Tool Layer

Three MCP servers — one per source type — available to both the query graph and the proactive agent.

| Server | Tools |
|---|---|
| **GitHub** | `search_github_docs(query, repo?)` — search org repos for READMEs/runbooks/docs |
| **Jira** | `get_incident_by_id(ticket_id)` · `search_incidents(query, service?, from_date?)` |
| **Confluence** | `fetch_confluence_page(page_title, space_key?)` — return page text |

```python
# mcp_servers/github_tool.py
from mcp.server import Server
from mcp.types import Tool, TextContent
import httpx

server = Server("github-search")

@server.list_tools()
async def list_tools():
    return [Tool(
        name="search_github_docs",
        description="Search internal GitHub repositories for READMEs, runbooks, and code documentation",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "repo":  {"type": "string", "description": "Optional: filter by repo name"},
            },
            "required": ["query"],
        },
    )]

@server.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "search_github_docs":
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                "https://api.github.com/search/code",
                params={"q": f"{arguments['query']} in:file language:markdown"},
                headers={"Authorization": f"token {GITHUB_TOKEN}"},
            )
        items = resp.json()["items"][:5]
        return [TextContent(type="text", text=str(items))]
```

Register all three with the LangGraph agent and test each in isolation (call directly via the MCP client) before wiring them into the graph.

---

## 11. Proactive Incident Agent

A second, separate LangGraph graph for proactive monitoring.

- **Trigger:** Jira webhook POSTs to an API endpoint on new incident creation.
- **Flow:** receive title + description → embed → search the incident corpus in Atlas for the 3 most similar past incidents by cosine similarity → post a structured Slack message.
- **Message contents:** summary of each matched incident, how it was resolved, resolution time, and links to the original ticket and any postmortem.
- **SLA:** fires within **30 seconds** of ticket creation.

---

## 12. Observability & Evaluation

### LangSmith tracing

LangSmith instruments LangGraph natively — no extra code. Set:

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=<key>
LANGCHAIN_PROJECT=insightops
```

Each trace captures the full node sequence, per-node latency, token usage/cost, cache hit/miss label, and retrieval scores before and after rerank.

### Ragas evaluation in CI

```python
# eval/ragas_eval.py
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from datasets import Dataset, load_dataset

def run_ragas_eval():
    dataset = load_dataset("rungalileo/ragbench", "techqa")
    results = []
    for row in dataset["test"]:
        answer, contexts = run_query_pipeline(row["question"])
        results.append({
            "question":     row["question"],
            "answer":       answer,
            "contexts":     contexts,
            "ground_truth": row["answer"],
        })

    scores = evaluate(
        Dataset.from_list(results),
        metrics=[faithfulness, answer_relevancy, context_recall],
    )
    assert scores["faithfulness"] >= 0.85, f"Faithfulness too low: {scores['faithfulness']}"
    return scores
```

Wire this into GitHub Actions on every PR. **CI gate: fail if faithfulness < 0.85.**

### Metrics dashboard (LangSmith + Azure Monitor)

| Metric | Target | Alert threshold |
|---|---|---|
| L1 cache hit rate | > 20% | < 10% |
| L2 cache hit rate | > 30% | < 15% |
| End-to-end p95 latency | < 2s | > 3s |
| Ragas faithfulness | > 0.85 | < 0.80 |
| Ragas answer relevancy | > 0.80 | < 0.75 |
| Azure OpenAI token spend/day | Monitor | > 20% spike |

---

## 13. Folder Structure

```
insightops/
├── README.md
├── PROJECT_PLAN.md               # this document
├── .env.example
├── docker-compose.yml
├── pyproject.toml
│
├── api/                          # FastAPI application
│   ├── main.py
│   ├── routers/{chat,ingest,health}.py
│   ├── middleware/{auth,rate_limit}.py
│   └── schemas.py
│
├── query/                        # LangGraph query pipeline
│   ├── graph.py
│   ├── state.py
│   ├── prompts.py
│   └── nodes/{normalize,l1_cache,l2_cache,retrieve,rerank,generate,cache_write}.py
│
├── ingestion/                    # Async ingestion pipeline
│   ├── worker.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── upsert.py
│   └── loaders/{github,confluence,notion,jira,file}_loader.py
│
├── cache/                        # Redis cache layer
│   ├── l1.py
│   ├── l2.py
│   ├── invalidation.py
│   └── redis_client.py
│
├── mcp_servers/                  # MCP tool servers
│   ├── github_tool.py
│   ├── jira_tool.py
│   ├── confluence_tool.py
│   └── run_servers.py
│
├── agent/                        # Proactive monitoring agent
│   ├── proactive_graph.py
│   ├── pattern_matcher.py
│   └── slack_alerter.py
│
├── slack/                        # Slack bot
│   ├── bot.py
│   └── handlers.py
│
├── eval/                         # Ragas evaluation suite
│   ├── ragas_eval.py
│   ├── dataset_loader.py
│   └── conftest.py
│
├── frontend/                     # Next.js streaming chat UI
│   ├── app/{layout,page}.tsx
│   ├── app/api/chat/route.ts
│   └── components/{ChatWindow,MessageBubble,CitationCard,CacheIndicator}.tsx
│
├── infra/
│   ├── docker/{Dockerfile.api,Dockerfile.worker,Dockerfile.frontend}
│   ├── docker-compose.yml
│   └── azure/container-apps.yml
│
└── tests/
    ├── unit/{test_cache,test_chunker,test_normalize}.py
    ├── integration/{test_query_pipeline,test_ingestion}.py
    └── e2e/test_chat_flow.py
```

---

## 14. API Contracts

### POST /chat

```jsonc
// Request
{
  "query": "How do we rotate AWS keys in the auth service?",
  "conversation_id": "conv_abc123",
  "history": [
    { "role": "user",      "content": "Tell me about the auth service" },
    { "role": "assistant", "content": "The auth service handles..." }
  ],
  "filters": { "team_tag": "auth" }
}

// Response
{
  "answer": "AWS key rotation in the auth service follows this process...",
  "citations": [
    {
      "source_url":  "https://github.com/org/auth-service/blob/main/RUNBOOK.md",
      "doc_id":      "github-auth-runbook-v2",
      "excerpt":     "To rotate AWS keys: 1. Go to IAM console...",
      "source_type": "github"
    }
  ],
  "cache_source": "L2",
  "latency_ms":   43,
  "conversation_id": "conv_abc123"
}
```

### GET /chat/stream

```
SSE stream — content-type: text/event-stream

data: {"type": "token",    "content": "AWS key"}
data: {"type": "token",    "content": " rotation"}
data: {"type": "citation", "source_url": "https://..."}
data: {"type": "done",     "cache_source": "none", "latency_ms": 1840}
```

---

## 15. Environment Variables

```bash
# .env.example

# Azure OpenAI
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-02-15-preview

# Voyage AI
VOYAGE_API_KEY=

# MongoDB Atlas
MONGODB_URI=mongodb+srv://user:pass@cluster.mongodb.net/
MONGODB_DB_NAME=insightops

# Redis
REDIS_URL=redis://localhost:6379

# LangSmith
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=insightops

# MCP tool credentials
GITHUB_TOKEN=
JIRA_URL=https://your-org.atlassian.net
JIRA_EMAIL=
JIRA_API_TOKEN=
CONFLUENCE_URL=https://your-org.atlassian.net/wiki
CONFLUENCE_API_TOKEN=

# Slack bot
SLACK_BOT_TOKEN=
SLACK_SIGNING_SECRET=
SLACK_APP_TOKEN=

# App
SECRET_KEY=your-jwt-secret
ENVIRONMENT=development
LOG_LEVEL=INFO

# Cache config
L2_SIMILARITY_THRESHOLD=0.95
CACHE_TTL_SECONDS=86400
```

---

## 16. Development Plan (4 Weeks)

### Week 1 — Environment & Data Foundation

**Day 1–2 · Project setup**
- [ ] Create GitHub repo with the folder structure above
- [ ] Python 3.11 venv (`uv` or `poetry`); install LangChain, LangGraph, LangSmith, Voyage SDK, Motor, Redis, FastAPI, Celery, Slack Bolt, python-dotenv
- [ ] Configure `.env` with all keys; write `docker-compose.yml` for local Redis + MongoDB
- [ ] `docker compose up` → verify Redis and MongoDB reachable; create LangSmith project `insightops`

**Day 3–4 · Dataset ingestion**
- [ ] Download datasets 1–3 (HF) + dataset 4 (Kaggle); inspect each structure
- [ ] Write a normalisation script → common format (`doc_id`, `source_type`, `content`, `source_url`, `author`, `created_at`, `metadata`)
- [ ] Create Atlas cluster, `insightops.documents` collection, Vector Search index on `embedding` (1024-dim, cosine, HNSW) + text index on `content` (BM25)

**Day 5 · Chunking + embedding**
- [ ] Implement `chunker.py` (512/64, code-block-aware) and `embedder.py` (voyage-context-3)
- [ ] Embed 100 chunks → verify 1024-dim vectors in Atlas; implement `hash(content)` dedup
- [ ] Run one manual vector query against Atlas to confirm relevant results

### Week 2 — Query Pipeline (LangGraph)

**Day 6–7 · Graph skeleton**
- [ ] Implement `state.py` (`QueryState`) and all 7 node stubs; wire `graph.py`; verify node sequence with dummy data

**Day 8 · Cache layer**
- [ ] Implement `l1.py`, `l2.py` (+ Redis vector index via `FT.CREATE`), `invalidation.py`
- [ ] Test: same question twice → second returns from L1 in < 10 ms

**Day 9 · Retrieve + rerank**
- [ ] Implement hybrid `retrieve.py` (Atlas `$vectorSearch` + `$search`, merge/dedup, top 20)
- [ ] Implement `rerank.py` (Voyage `rerank-2.5` → top 5); verify relevance on a test query

**Day 10 · Generation + streaming**
- [ ] Implement `generate.py` (Azure OpenAI streaming); write grounded, citation-required system prompt; extract citations
- [ ] Test full pipeline end-to-end; validate cache behaviour (exact → L1, rephrase → L2, novel → full RAG); tune threshold

### Week 3 — API, Frontend & Slack

**Day 11–12 · FastAPI**
- [ ] `chat.py` (`POST /chat` + `GET /chat/stream` SSE), `ingest.py` (file upload), JWT auth, slowapi rate limiting; test with Postman

**Day 13–14 · Next.js frontend**
- [ ] Bootstrap Next.js 14 + Shadcn + Tailwind; streaming chat via Vercel AI SDK `useChat`
- [ ] Build `CitationCard` (source + excerpt on hover) and `CacheIndicator` (⚡ L1 — 8ms badge); connect to SSE endpoint

**Day 15 · Slack bot**
- [ ] `bot.py` (Slack Bolt) handling `@InsightOps <question>` → query pipeline; Block Kit reply with citations + cache/latency footer
- [ ] Handle the 3s timeout: ack immediately, post answer as follow-up; test in a private workspace

### Week 4 — MCP Tools, Proactive Agent, Observability & Deploy

**Day 16–17 · MCP servers**
- [ ] Implement GitHub, Jira, Confluence MCP servers; test each in isolation; register with the LangGraph agent

**Day 18 · Proactive agent**
- [ ] `proactive_graph.py` + Jira webhook → top-3 similar incidents from Atlas → Slack alert; verify fires in < 30s

**Day 19 · Ragas evaluation**
- [ ] `ragas_eval.py` on RAGBench TechQA; GitHub Actions on every PR; gate at faithfulness < 0.85
- [ ] Review LangSmith traces from ≥ 50 queries; document top 3 failure patterns

**Day 20 · Polish + deploy**
- [ ] `Dockerfile.api` / `Dockerfile.worker`; full `docker compose up` locally; deploy to Azure Container Apps
- [ ] Load test (50 concurrent users, 100 queries, 30% repeats) → verify p95 < 2s with cache warm; write `README.md` with demo GIF + architecture diagram

---

## 17. What You Learn

| Topic | What you learn |
|---|---|
| **LangChain** | Document loaders, text splitters, prompt templates, chains |
| **LangGraph** | StateGraph, conditional edges, node functions, checkpointing |
| **LangSmith** | Automatic tracing, trace inspection, near-miss log analysis |
| **Ragas** | Faithfulness, answer relevancy, context recall + CI gate |
| **Voyage AI** | `voyage-context-3` embeddings, `rerank-2.5` in a real pipeline |
| **Redis** | L1 exact cache, L2 vector semantic cache, TTL, pub/sub invalidation |
| **MongoDB Atlas** | Vector Search index, hybrid search (`$vectorSearch` + `$search`) |
| **MCP (build)** | Build and register 3 MCP tool servers from scratch |
| **Streaming** | FastAPI SSE + Vercel AI SDK `useChat` for token streaming |
| **Observability** | Metrics dashboards, cache hit-rate monitoring, latency tracking |
| **Async Python** | Celery workers, Motor async MongoDB driver, asyncio patterns |
| **Docker** | Multi-service compose, Dockerfile best practices |

---

*InsightOps — Project 1 of 8 · Swarup Saha · Agentic AI Learning Journey 2026*
*Next: Project 02 — MediMind (voyage-context-3 at scale, event-driven cache invalidation, daily batch ingestion)*
```
