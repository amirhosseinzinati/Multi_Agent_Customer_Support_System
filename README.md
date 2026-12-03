# Multi-Agent Customer Support System with LangGraph (RAG + Human-in-the-Loop)

A customer-support assistant built with **LangGraph**. Every message first passes a **sentiment guardrail**. If the user is angry, the graph pauses and a human manager replies. Otherwise a triage agent routes the message to a specialist (Billing, Technical or General) and the answer is returned.

The bot's prompts and answers are in **Persian (Farsi)**.

---

## Features

- **Sentiment guardrail (first step)**: detects insults, accusations and anger. If the user is angry, execution is interrupted with LangGraph's `interrupt()` *before* any specialist or tool runs, so no automated action (such as a refund) is taken for an upset user.
- **Triage agent**: classifies each message as `Billing`, `Technical` or `General` using structured output (Pydantic + `with_structured_output`).
- **Billing specialist**: an LLM with tools (`check_subscription_status`, `process_refund`). A refund is only processed if the user provided a transaction ID.
- **Technical specialist (RAG)**: searches a Qdrant vector knowledge base (OpenAI embeddings) and answers only from the retrieved text. If nothing relevant is found, it says it doesn't know.
- **General node**: answers greetings and casual questions. It is also the fallback when a specialist decides a question is out of scope.
- **Human manager simulation**: the manager reviews the AI draft and approves or replaces it. The graph then resumes with `Command(resume=...)`.
- **Checkpointing**: `MemorySaver` stores state per `thread_id` (a unique `uuid4` per run), which makes pause/resume possible.

## Architecture

```
 user ──► ┌───────────┐  angry  ──► interrupt() ──► human manager ──┐
          │ sentiment │                                              │
          └─────┬─────┘                                              │
                │ not angry                                          │
                ▼                                                    │
          ┌──────────┐                                               │
          │  triage  │                                               │
          └──┬──┬──┬─┘                                               │
   Billing   │  │  │  General                                        │
      ┌──────┘  │  └──────────┐                                      │
      ▼         ▼ Technical   ▼                                      │
 ┌─────────┐ ┌───────────┐ ┌─────────┐                               │
 │ billing │ │ technical │ │ general │                               │
 └────┬────┘ └─────┬─────┘ └────┬────┘                               │
      │ out of scope → general  │                                    │
      └──────┬─────┴────────────┘                                    │
             ▼                                                       │
       ┌────────────────┐ ◄──────────────────────────────────────────┘
       │ final_response │ ──► END
       └────────────────┘
```

### Shared state (`SupportState`)

| Field | Description |
|-------|-------------|
| `messages` | Chat/log history (`Annotated[List[str], operator.add]`). Nodes return only their updates, so messages are not duplicated. |
| `user_id` | User identifier used by billing tools |
| `sentiment` | `Positive` / `Neutral` / `Negative` |
| `department` | Triage decision: `Billing`, `Technical` or `General` |
| `next_step` | Used for conditional routing after a node |
| `final_response` | Answer that is returned to the user |

## Tech stack

| Component | Tool |
|-----------|------|
| Orchestration | LangGraph (`StateGraph`, `MemorySaver`, `interrupt`, `Command`) |
| LLM | `gpt-4o-mini` via an OpenAI-compatible endpoint (GapGPT) |
| Embeddings | `text-embedding-3-small` (1536 dims) |
| Vector DB | Qdrant (local, cosine distance) |
| Validation | Pydantic |

## Knowledge base

Three Persian documents are embedded and stored in the Qdrant collection `knowledgeBase`:

1. How to reset a password (recovery link valid for 24 hours)
2. Troubleshooting login problems (check internet, clear browser cache)
3. Logging in through the mobile app (update the app, allow internet access)

## Mock billing data

| User ID | Subscription status | Expires |
|---------|--------------------|---------|
| `12345` | expired | 2024-12-31 |
| `67890` | active | 2026-12-31 |

`process_refund` is a simulation and always reports success.

## Getting started

### 1. Requirements

- Python 3.10+
- Docker (for Qdrant)
- An API key for an OpenAI-compatible provider

### 2. Install

```bash
pip install langgraph langchain langchain-openai langchain-qdrant qdrant-client pydantic ipython
```

### 3. Start Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 4. Configure your API key

Do **not** hard-code the key in the notebook. Set it as an environment variable:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.gapgpt.app/v1"
```

### 5. Run

Open `Multi_Agent_Customer_Support_System.ipynb` and run all cells.

## Test scenarios

| # | Input | Path | Result |
|---|-------|------|--------|
| 1 | "How can I reset my password?" | sentiment → triage → technical → final | Answer built from the password-reset document |
| 2 | "My subscription doesn't work. My ID is 12345." | sentiment → triage → billing → final | Detects an expired subscription (expired 2024-12-31) and asks the user to renew |
| 3 | "You stole my money! This service is useless! I want to talk to the manager." | sentiment → **interrupt** → manager → final | No billing tool runs. The graph pauses, the manager reviews the AI draft and sends a manual reply |
| 4 | "Hello! How are you?" | sentiment → triage → general → final | Friendly general answer |

## Design decisions and fixes

- **Sentiment before routing**: an angry user must never trigger automated actions such as a refund.
- **Unique `thread_id` per run**: prevents old checkpoint history from being mixed into a new run.
- **Nodes return state updates only**: with the `operator.add` reducer, returning the full state duplicates messages.
- **General node**: every triage category has a handler, and out-of-scope questions fall back to it instead of looping back to triage.
- **Grounded RAG answers**: the technical agent answers only from retrieved text and admits when it doesn't know.
- **Refund guard**: `process_refund` runs only when the user supplied a transaction ID.

## Key concepts demonstrated

- Multi-agent routing with conditional edges
- Tool calling and structured outputs
- Retrieval-Augmented Generation with Qdrant
- Guardrails and human-in-the-loop with `interrupt()` / `Command(resume=...)`
- Persistent state with checkpointers and thread IDs

## Project structure

```
.
├── Multi_Agent_Customer_Support_System.ipynb   # full implementation and tests
└── README.md
```


