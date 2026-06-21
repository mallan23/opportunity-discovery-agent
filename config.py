import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")

# --- Neo4j ---
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# --- LLM ---
MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 4096

# --- Agent Limits (prevent runaway API costs) ---
MAX_QUERIES = 8                # per-area starting queries derived from the profile per run
TARGET_SOURCES_PER_RUN = 20    # SOFT target surfaced to the model (a guide, not a quota)
MAX_SOURCES_PER_RUN = 40       # HARD ceiling on Source upserts per run (safety rail)
MAX_SEARCH_CALLS_PER_NODE = 30 # HARD ceiling on Tavily searches per run (safety rail; the
                               # model's stopping criterion should bind well before this)
MAX_RESULTS_PER_SEARCH = 5     # results requested per Tavily search (hard-capped at 8 in the wrapper)
MAX_SCRAPES_PER_RUN = 10       # max Firecrawl scrapes per run (0 when --no-scrape)
MAX_TOOL_LOOP_ITERATIONS = 30  # absolute ceiling on tool-call iterations
MAX_TOKENS_PER_RUN = 150_000   # cumulative token hard stop per run

# --- Context-growth bounds (Phase 1.5b) ---
MAX_INJECTED_SOURCE_NAMES = 50 # cap on existing-source names injected into the discover prompt
COMPACT_KEEP_RECENT_TURNS = 1  # search-result batches kept at full detail; older ones shrink to title/url

# --cheap preset: a tightly capped real run for smoke-testing cost. Explicit
# CLI flags override these; these override the defaults above.
CHEAP_PRESET = {
    "max_queries": 1,
    "max_searches": 2,
    "max_results": 3,
    "max_sources": 3,
    "target_sources": 3,
    "max_tokens": 30_000,
    "no_scrape": True,
}

# ----------------------------------------------------------------
# INTEREST PROFILE â€” edit this to match your goals
# ----------------------------------------------------------------
INTEREST_PROFILE = {
    "goal": "Find research opportunities in a chosen field",
    "areas": [
        "your research area one",
        "your research area two",
    ],
    "location": "Your City, Country",
    "level": "the experience level you are targeting",
    "constraints": [
        "industry or academic",
        "internships, research assistant, or open-source projects",
    ],
}

# ----------------------------------------------------------------
# SEED SOURCES â€” the agent will discover more, but starts here
# ----------------------------------------------------------------
SEED_SOURCES = [
    {
        "name": "80,000 Hours Job Board",
        "url": "https://jobs.80000hours.org",
        "type": "job_board",
    },
    {
        "name": "University of Melbourne School of Computing and Information Systems",
        "url": "https://cis.unimelb.edu.au",
        "type": "university",
    },
    {
        "name": "Monash University Faculty of IT",
        "url": "https://www.monash.edu/it",
        "type": "university",
    },
    {
        "name": "CSIRO Data61 Careers",
        "url": "https://www.csiro.au/en/careers/career-opportunities/Data61-careers",
        "type": "org",
    },
    {
        "name": "RMIT School of Computing Technologies",
        "url": "https://www.rmit.edu.au/about/schools-colleges/computing-technologies",
        "type": "university",
    },
    {
        "name": "ARC Centre of Excellence for Automated Decision-Making and Society",
        "url": "https://www.admscentre.org.au",
        "type": "org",
    },
    {
        "name": "Monash Data Futures Institute",
        "url": "https://www.monash.edu/data-futures-institute",
        "type": "org",
    },
    {
        "name": "Times Higher Education UniJobs Australia",
        "url": "https://www.timeshighereducation.com/unijobs/listings/australia/",
        "type": "job_board",
    },
    {
        "name": "ResearchCareer Australia",
        "url": "https://www.researchcareer.com.au",
        "type": "job_board",
    },
]
