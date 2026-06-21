# Opportunity Discovery Agent

A LangGraph-powered agent that builds a Neo4j knowledge graph of the recurring
**sources** — university research groups, labs, job boards, organisations,
communities — that repeatedly publish opportunities relevant to an *interest
profile* you define.

> This is a curated public snapshot. It currently implements **source
> discovery**: each run reads the sources already in the graph, searches the web
> for more, has an LLM judge each candidate for relevance and recurrence, and
> writes new relevance-ranked `Source` nodes back. Opportunity extraction, people,
> events, and the digest are dormant stubs for later phases. Edit
> `INTEREST_PROFILE` in `config.py` to make it yours.

---

## How it works

A small LangGraph state machine: `plan -> discover_sources -> END`.

- **plan** (deterministic, no LLM): seeds a configured source list and derives one
  search query per interest area.
- **discover_sources** (the intelligent node): a native tool-calling loop where the
  model searches the web, judges each result, upserts genuine recurring sources
  with a `relevance` score + rationale, and stops on its own. Older search results
  are compacted to title/url between turns so context stays bounded; the run is
  capped on both external calls and tokens by a single per-run budget.

```
main.py                    CLI entry point
config.py                  Interest profile + seed sources + caps
graph/                     Neo4j schema, driver, and CRUD (normalize/dedup, upserts)
agent/
  runtime.py               Per-run RunBudget + RunContext (cost + context bounding)
  loop.py                  Shared tool-calling loop + compaction hook
  context.py               Bounded-injection + result-compaction helpers
  tools.py                 Tool schemas + budget-aware executor
  nodes.py                 plan + discover_sources
  graph.py                 LangGraph assembly
prompts/system.py          System prompts
digest/reporter.py         Terminal output
```

---

## Setup

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. API keys

Copy `.env.example` to `.env` and fill in your values:

| Key | Where to get it |
|---|---|
| `ANTHROPIC_API_KEY` | https://console.anthropic.com |
| `TAVILY_API_KEY` | https://tavily.com |
| `FIRECRAWL_API_KEY` | https://firecrawl.dev |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | Neo4j AuraDB (free) or local Docker |

**Neo4j:** use a free [AuraDB](https://neo4j.com/cloud/aura/) instance
(`neo4j+s://...`) or run locally with Docker
(`docker run -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/yourpassword neo4j:latest`,
then `NEO4J_URI=bolt://localhost:7687`).

### 3. Initialise the schema (once)

```bash
python main.py init-db
```

### 4. Set your interest profile

Edit `INTEREST_PROFILE` and `SEED_SOURCES` in `config.py` to match your field,
location, and the kinds of opportunities you want.

---

## Running

```bash
python main.py run --dry-run                 # full wiring, zero tokens / external calls
python main.py run --cheap                   # tightly capped real run
python main.py run --target-sources 20       # soft target the model aims for (a guide)
python main.py run --max-searches 30 --max-tokens 100000 --debug-tokens
python main.py run                            # config defaults
```

Caps resolve as **explicit flags > `--cheap` preset > config defaults**. On
Windows set `PYTHONIOENCODING=utf-8` for correct unicode output. Every run writes
`logs/run_<id>.log` (readable trace) and `logs/run_<id>.tokens.jsonl` (per-call
token trace; full payloads with `--debug-tokens`).

### Inspect the graph

```bash
python main.py status                                   # node counts + last-24h additions
python main.py sources                                  # all sources ranked by relevance
python main.py query "MATCH (n:Source) RETURN n.name, n.url, n.relevance ORDER BY n.relevance DESC LIMIT 10"
```

---

## Cost (approximate, per run)

| Component | Free tier | Typical |
|---|---|---|
| Anthropic API | — | ~$0.05–0.40 USD |
| Tavily | ~1,000 searches/month | ~10–25 searches |
| Neo4j AuraDB | 1 free instance | Free |

---

## Troubleshooting

**`Cannot connect to Neo4j`** — check the URI scheme: AuraDB uses `neo4j+s://`,
local uses `bolt://`.

**Run ends early / few sources** — raise `--max-tokens`, `--max-searches`, or
`--target-sources`; `--debug-tokens` shows where the budget went.

**Duplicate nodes** — writes use `MERGE` on a normalized-URL key, so re-runs add
no duplicates.
