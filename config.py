"""Central configuration: folders, collections, and role-based access."""
from pathlib import Path

DATA_DIR = Path("data")

# folder -> collection name (must be one of: general, clinical, nursing, billing, equipment)
# NOTE: "db" is not one of the five collections in the assignment table.
# It is mapped to "clinical" as a placeholder -- change it to whatever it really belongs to.
FOLDER_TO_COLLECTION = {
    DATA_DIR / "billing": "billing",
    DATA_DIR / "clinical": "clinical",
    DATA_DIR / "equipment": "equipment",
    DATA_DIR / "general": "general",
    DATA_DIR / "nursing": "nursing",
}

ALL_ROLES = ["doctor", "nurse", "billing_executive", "technician", "admin"]
SQL = "sql"
# collection -> roles allowed to read it
COLLECTION_ACCESS = {
    "general": ["doctor", "nurse", "billing_executive", "technician", "admin"],
    "clinical": ["doctor", "admin"],
    "nursing": ["nurse", "doctor", "admin"],
    "billing": ["billing_executive", "admin"],
    "equipment": ["technician", "admin"],
    "sql": ["billing_executive", "admin"], 
}

# role -> collections it can search (derived, matches the roles table)
ROLE_COLLECTIONS = {
    role: [c for c, roles in COLLECTION_ACCESS.items() if role in roles and c != SQL]
    for role in {r for roles in COLLECTION_ACCESS.values() for r in roles}
}

SQL_ALLOWED_ROLES = COLLECTION_ACCESS[SQL]

SUPPORTED_EXTENSIONS = {".pdf", ".md"}

# Unstructured element categories
HEADING_CATEGORIES = {"Title"}
SKIP_CATEGORIES = {}

DB_PATH = Path("data/db/mediassist.db")
SQL_ALLOWED_ROLES = ["billing_executive", "admin"]
MAX_ROWS = 50

FORBIDDEN_SQL_KEYWORDS = [
    "insert", "update", "delete", "drop",
    "alter", "create", "attach", "pragma", "replace"
]

print(ROLE_COLLECTIONS)