# graph/db.py
# Neo4j driver singleton and low-level session helpers.

from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable
import config
from graph.schema import CONSTRAINT_STATEMENTS, INDEX_STATEMENTS

_driver = None


def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
        )
    return _driver


def close_driver():
    global _driver
    if _driver:
        _driver.close()
        _driver = None


def verify_connection() -> bool:
    try:
        get_driver().verify_connectivity()
        return True
    except ServiceUnavailable:
        return False


def run_query(cypher: str, params: dict = None) -> list[dict]:
    """Execute a Cypher query and return results as a list of dicts."""
    params = params or {}
    with get_driver().session() as session:
        result = session.run(cypher, params)
        return [record.data() for record in result]


def run_write(cypher: str, params: dict = None) -> list[dict]:
    """Execute a write Cypher query inside an explicit write transaction."""
    params = params or {}
    with get_driver().session() as session:
        result = session.execute_write(lambda tx: list(tx.run(cypher, params)))
        return [record.data() for record in result]


def initialise_schema():
    """Create constraints and indexes. Safe to run multiple times."""
    for stmt in CONSTRAINT_STATEMENTS:
        run_write(stmt)
    for stmt in INDEX_STATEMENTS:
        run_write(stmt)
    print("✓ Schema constraints and indexes applied.")
