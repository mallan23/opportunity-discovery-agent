# graph/schema.py
# Node and edge definitions, plus the Cypher to initialise constraints.

NODE_TYPES = {
    "Source": {
        "required": ["id", "name", "url", "type"],
        # type: university | company | lab | job_board | org | community
        "optional": [
            "description",
            "location",
            "discovered_at",
            "last_checked",
            "relevance",            # float 0-1: how relevant this source is to the profile
            "relevance_rationale",  # one-line justification for the score
            "recurrence",           # "asserted" in Phase 1 (model judgment, unverified)
        ],
    },
    "Opportunity": {
        "required": ["id", "title", "url", "type"],
        # type: role | project | grant | program | internship | volunteer | phd | honours | masters
        "optional": [
            "description",
            "deadline",
            "location",
            "discovered_at",
            "last_seen",
            "is_active",
            "tags",
        ],
    },
    "Person": {
        "required": ["id", "name"],
        "optional": [
            "role",
            "email",
            "profile_url",
            "affiliation",
            "discovered_at",
            "notes",
        ],
    },
    "Event": {
        "required": ["id", "name", "type"],
        # type: conference | seminar | meetup | workshop | talk | hackathon
        "optional": [
            "url",
            "date",
            "location",
            "description",
            "discovered_at",
            "is_upcoming",
        ],
    },
}

EDGE_TYPES = [
    ("Opportunity", "HOSTED_BY", "Source"),
    ("Person", "AFFILIATED_WITH", "Source"),
    ("Person", "POSTED", "Opportunity"),
    ("Person", "SUPERVISES", "Opportunity"),
    ("Event", "HOSTED_BY", "Source"),
    ("Person", "SPEAKING_AT", "Event"),
    ("Opportunity", "RELATED_TO", "Opportunity"),
    ("Person", "RELATED_TO", "Person"),
    ("Event", "RELATED_TO", "Opportunity"),
]

# Cypher statements to create uniqueness constraints.
# Run once on first setup via `python main.py init-db`
CONSTRAINT_STATEMENTS = [
    "CREATE CONSTRAINT source_id IF NOT EXISTS FOR (n:Source) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT opportunity_id IF NOT EXISTS FOR (n:Opportunity) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT person_id IF NOT EXISTS FOR (n:Person) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT event_id IF NOT EXISTS FOR (n:Event) REQUIRE n.id IS UNIQUE",
]

# Index statements for fast lookups
INDEX_STATEMENTS = [
    "CREATE INDEX source_url IF NOT EXISTS FOR (n:Source) ON (n.url)",
    "CREATE INDEX opportunity_url IF NOT EXISTS FOR (n:Opportunity) ON (n.url)",
    "CREATE INDEX person_name IF NOT EXISTS FOR (n:Person) ON (n.name)",
    "CREATE INDEX event_name IF NOT EXISTS FOR (n:Event) ON (n.name)",
    "CREATE INDEX opportunity_discovered IF NOT EXISTS FOR (n:Opportunity) ON (n.discovered_at)",
    "CREATE INDEX event_date IF NOT EXISTS FOR (n:Event) ON (n.date)",
]
