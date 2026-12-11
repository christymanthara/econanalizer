"""Local SQLite store for saved portfolios and analysis snapshots.

The database file is `portfolio_store.db` next to the app. Python's built-in
sqlite3 is the only dependency. A new database is seeded with the built-in
presets `christy` and `finale`. Those rows can be reset from their JSON files
and cannot be deleted. An older `Starter €10M Mandate` row is renamed to
`christy` on the next writable open.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path

from portfolio_engine import BUILTIN_PRESETS, PRESET_FILES, STARTER_PATH, load_portfolio

CHRISTY_NAME = "christy"
FINALE_NAME = "finale"
LEGACY_STARTER_NAME = "Starter €10M Mandate"
# The renamed mandate. Older call sites that say "starter" mean christy.
STARTER_NAME = CHRISTY_NAME

BUILTIN_DESCRIPTIONS = {
    CHRISTY_NAME: "€10M mandate. This built-in preset can be reset but not deleted.",
    FINALE_NAME: "Team final €10M book. This built-in preset can be reset but not deleted.",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS portfolios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    capital REAL NOT NULL,
    benchmark TEXT NOT NULL,
    risk_free_rate REAL NOT NULL,
    start_date TEXT,
    end_date TEXT,
    holdings_json TEXT NOT NULL,
    bounds_json TEXT NOT NULL,
    active_algorithm TEXT,
    black_litterman_views_json TEXT,
    base_currency TEXT NOT NULL DEFAULT 'EUR',
    lookback_years INTEGER NOT NULL DEFAULT 5,
    benchmark_name TEXT,
    benchmark_fallbacks_json TEXT,
    is_starter INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS analysis_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_id INTEGER,
    created_at TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    FOREIGN KEY (portfolio_id) REFERENCES portfolios(id)
);
"""


class ProtectedPortfolio(RuntimeError):
    """Raised when a caller tries to delete a built-in preset."""


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def connect(path: str | Path) -> sqlite3.Connection:
    db = sqlite3.connect(Path(path))
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    return db


def connect_readonly(path: str | Path) -> sqlite3.Connection | None:
    """Open an existing database without creating or migrating it."""
    file = Path(path)
    if not file.is_file():
        return None
    uri = f"{file.resolve().as_uri()}?mode=ro"
    try:
        db = sqlite3.connect(uri, uri=True)
    except sqlite3.Error:
        return None
    db.row_factory = sqlite3.Row
    return db


def init_db(path: str | Path) -> None:
    with connect(path) as db:
        db.executescript(SCHEMA)


def _record_from_spec(spec, algorithm: str = "Thesis / custom", views=None, description: str = "") -> dict:
    end = spec.as_of
    start = None
    if end:
        start = (pd_timestamp(end) - pd_offset(spec.lookback_years)).strftime("%Y-%m-%d")
    holdings = []
    for holding in spec.holdings:
        holdings.append(
            {
                "ticker": holding.ticker,
                "name": holding.name,
                "weight_pct": holding.weight * 100.0,
                "asset_class": holding.asset_class,
                "country": holding.country,
                "region": holding.region,
                "currency": holding.currency,
                "min_pct": holding.min_weight * 100.0,
                "max_pct": holding.max_weight * 100.0,
                "fallbacks": ", ".join(holding.fallbacks),
            }
        )
    caps = {name: {"min": bounds[0], "max": bounds[1]} for name, bounds in spec.asset_class_caps.items()}
    return {
        "name": spec.name,
        "description": description,
        "capital": spec.capital,
        "benchmark": spec.benchmark.ticker,
        "benchmark_name": spec.benchmark.name,
        "benchmark_fallbacks": list(spec.benchmark.fallbacks),
        "risk_free_rate": spec.risk_free_rate,
        "start_date": start,
        "end_date": end,
        "lookback_years": spec.lookback_years,
        "base_currency": spec.base_currency,
        "holdings": holdings,
        "caps": caps,
        "active_algorithm": algorithm,
        "views": list(views or []),
        "is_starter": 0,
    }


def pd_timestamp(value: str):
    import pandas as pd

    return pd.Timestamp(value)


def pd_offset(years: int):
    import pandas as pd

    return pd.DateOffset(years=int(years))


def _row_to_record(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"] or "",
        "updated_at": row["updated_at"],
        "capital": row["capital"],
        "benchmark": row["benchmark"],
        "benchmark_name": row["benchmark_name"] or row["benchmark"],
        "benchmark_fallbacks": json.loads(row["benchmark_fallbacks_json"] or "[]"),
        "risk_free_rate": row["risk_free_rate"],
        "start_date": row["start_date"],
        "end_date": row["end_date"],
        "lookback_years": row["lookback_years"],
        "base_currency": row["base_currency"],
        "holdings": json.loads(row["holdings_json"]),
        "caps": json.loads(row["bounds_json"]),
        "active_algorithm": row["active_algorithm"] or "Thesis / custom",
        "views": json.loads(row["black_litterman_views_json"] or "[]"),
        "is_starter": bool(row["is_starter"]),
    }


def list_portfolios(path: str | Path) -> list[dict]:
    init_db(path)
    with connect(path) as db:
        rows = db.execute(
            "SELECT id, name, description, updated_at, active_algorithm, is_starter FROM portfolios ORDER BY is_starter DESC, name"
        ).fetchall()
    return [dict(row) for row in rows]


def list_portfolios_readonly(path: str | Path) -> list[dict]:
    """List saved books when the file can be read. Missing or unreadable files yield an empty list."""
    db = connect_readonly(path)
    if db is None:
        return []
    try:
        rows = db.execute(
            "SELECT id, name, description, updated_at, active_algorithm, is_starter FROM portfolios ORDER BY is_starter DESC, name"
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        db.close()
    return [dict(row) for row in rows]


def load_portfolio_readonly(path: str | Path, name: str) -> dict:
    """Read one book. Raises KeyError when the file or the name is unavailable."""
    db = connect_readonly(path)
    if db is None:
        raise KeyError(f"No readable portfolio database at {path}.")
    try:
        row = db.execute("SELECT * FROM portfolios WHERE name = ?", (name,)).fetchone()
    except sqlite3.Error as exc:
        raise KeyError(f"Could not read {name} from {path}.") from exc
    finally:
        db.close()
    if row is None:
        raise KeyError(f"No saved portfolio named {name}.")
    return _row_to_record(row)


def load_portfolio_record(path: str | Path, name: str) -> dict:
    init_db(path)
    with connect(path) as db:
        row = db.execute("SELECT * FROM portfolios WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise KeyError(f"No saved portfolio named {name}.")
    return _row_to_record(row)


def save_portfolio(path: str | Path, record: dict) -> dict:
    """Insert or update a portfolio by name. Returns the stored record."""
    init_db(path)
    name = str(record["name"]).strip()
    if not name:
        raise ValueError("A portfolio needs a name.")
    holdings = record.get("holdings") or []
    if not holdings:
        raise ValueError("A portfolio needs at least one holding.")
    with connect(path) as db:
        existing = db.execute("SELECT is_starter FROM portfolios WHERE name = ?", (name,)).fetchone()
        if name in BUILTIN_PRESETS:
            is_starter = 1
        elif existing is not None:
            is_starter = int(existing["is_starter"])
        else:
            is_starter = int(record.get("is_starter") or 0)
        payload = (
            record.get("description") or "",
            _now(),
            float(record["capital"]),
            record["benchmark"],
            float(record["risk_free_rate"]),
            record.get("start_date"),
            record.get("end_date"),
            json.dumps(holdings),
            json.dumps(record.get("caps") or {}),
            record.get("active_algorithm") or "Thesis / custom",
            json.dumps(record.get("views") or []),
            record.get("base_currency") or "EUR",
            int(record.get("lookback_years") or 5),
            record.get("benchmark_name") or record["benchmark"],
            json.dumps(record.get("benchmark_fallbacks") or []),
            is_starter,
            name,
        )
        if existing is None:
            db.execute(
                """
                INSERT INTO portfolios (
                    description, updated_at, capital, benchmark, risk_free_rate, start_date, end_date,
                    holdings_json, bounds_json, active_algorithm, black_litterman_views_json,
                    base_currency, lookback_years, benchmark_name, benchmark_fallbacks_json, is_starter, name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
        else:
            db.execute(
                """
                UPDATE portfolios SET
                    description = ?, updated_at = ?, capital = ?, benchmark = ?, risk_free_rate = ?,
                    start_date = ?, end_date = ?, holdings_json = ?, bounds_json = ?, active_algorithm = ?,
                    black_litterman_views_json = ?, base_currency = ?, lookback_years = ?, benchmark_name = ?,
                    benchmark_fallbacks_json = ?, is_starter = ?
                WHERE name = ?
                """,
                payload,
            )
    return load_portfolio_record(path, name)


def delete_portfolio(path: str | Path, name: str) -> None:
    init_db(path)
    with connect(path) as db:
        row = db.execute("SELECT id, is_starter FROM portfolios WHERE name = ?", (name,)).fetchone()
        if row is None:
            raise KeyError(f"No saved portfolio named {name}.")
        if row["is_starter"] or name in BUILTIN_PRESETS:
            raise ProtectedPortfolio(
                "Built-in presets can't be deleted. Reset the preset to its original book instead."
            )
        db.execute("DELETE FROM analysis_runs WHERE portfolio_id = ?", (row["id"],))
        db.execute("DELETE FROM portfolios WHERE id = ?", (row["id"],))


def save_run(path: str | Path, portfolio_name: str, summary: dict) -> int:
    init_db(path)
    with connect(path) as db:
        row = db.execute("SELECT id FROM portfolios WHERE name = ?", (portfolio_name,)).fetchone()
        if row is None:
            raise KeyError(f"No saved portfolio named {portfolio_name}.")
        cursor = db.execute(
            "INSERT INTO analysis_runs (portfolio_id, created_at, summary_json) VALUES (?, ?, ?)",
            (row["id"], _now(), json.dumps(summary)),
        )
        return int(cursor.lastrowid)


def list_runs(path: str | Path, portfolio_name: str) -> list[dict]:
    init_db(path)
    with connect(path) as db:
        rows = db.execute(
            """
            SELECT analysis_runs.id, analysis_runs.created_at
            FROM analysis_runs
            JOIN portfolios ON portfolios.id = analysis_runs.portfolio_id
            WHERE portfolios.name = ?
            ORDER BY analysis_runs.id
            """,
            (portfolio_name,),
        ).fetchall()
    return [dict(row) for row in rows]


def _preset_key(name: str) -> str:
    key = str(name).strip().lower()
    if key not in PRESET_FILES:
        choices = ", ".join(BUILTIN_PRESETS)
        raise KeyError(f"Unknown built-in preset {name!r}. Choose from {choices}.")
    return key


def builtin_record(name: str, source: str | Path | None = None) -> dict:
    """In-memory record for a built-in preset. Does not touch the database."""
    key = _preset_key(name)
    spec = load_portfolio(source or PRESET_FILES[key])
    spec.name = key
    record = _record_from_spec(
        spec,
        algorithm="Thesis / custom",
        views=[],
        description=BUILTIN_DESCRIPTIONS[key],
    )
    record["name"] = key
    record["is_starter"] = 1
    return record


def starter_record(starter_path: str | Path = STARTER_PATH) -> dict:
    """Christy, the renamed mandate. `starter_path` overrides the JSON source."""
    return builtin_record(CHRISTY_NAME, starter_path)


def _migrate_legacy(db: sqlite3.Connection) -> None:
    """Rename the old mandate row to christy, or drop it when christy is already stored."""
    legacy = db.execute("SELECT id FROM portfolios WHERE name = ?", (LEGACY_STARTER_NAME,)).fetchone()
    if legacy is None:
        return
    christy = db.execute("SELECT id FROM portfolios WHERE name = ?", (CHRISTY_NAME,)).fetchone()
    if christy is None:
        db.execute(
            "UPDATE portfolios SET name = ?, is_starter = 1 WHERE id = ?",
            (CHRISTY_NAME, legacy["id"]),
        )
        return
    db.execute(
        "UPDATE analysis_runs SET portfolio_id = ? WHERE portfolio_id = ?",
        (christy["id"], legacy["id"]),
    )
    db.execute("DELETE FROM portfolios WHERE id = ?", (legacy["id"],))


def _insert_missing_preset(path: str | Path, name: str, source: str | Path | None = None) -> None:
    with connect(path) as db:
        existing = db.execute("SELECT 1 FROM portfolios WHERE name = ?", (name,)).fetchone()
    if existing is None:
        save_portfolio(path, builtin_record(name, source))


def ensure_seeded(path: str | Path, starter_path: str | Path = STARTER_PATH) -> dict:
    """Create the database and make sure both built-in presets are present.

    An existing `Starter €10M Mandate` row is renamed to christy. Its holdings
    are left as saved. Finale is inserted from its JSON file when missing.
    Returns the christy record.
    """
    init_db(path)
    with connect(path) as db:
        _migrate_legacy(db)
    _insert_missing_preset(path, CHRISTY_NAME, starter_path)
    _insert_missing_preset(path, FINALE_NAME)
    with connect(path) as db:
        db.execute(
            "UPDATE portfolios SET is_starter = 1 WHERE name IN (?, ?)",
            BUILTIN_PRESETS,
        )
    return load_portfolio_record(path, CHRISTY_NAME)


def reset_preset(path: str | Path, name: str, source: str | Path | None = None) -> dict:
    """Overwrite one built-in preset from its JSON file. Other books stay."""
    key = _preset_key(name)
    file = source if source is not None and key == CHRISTY_NAME else None
    init_db(path)
    return save_portfolio(path, builtin_record(key, file))


def reset_starter(path: str | Path, starter_path: str | Path = STARTER_PATH) -> dict:
    """Overwrite christy from the mandate file. Finale is left in place."""
    return reset_preset(path, CHRISTY_NAME, starter_path)


def readonly_catalog(path: str | Path) -> list[dict]:
    """Christy and finale from JSON, then any other readable books. No writes."""
    rows = []
    for name in BUILTIN_PRESETS:
        record = builtin_record(name)
        rows.append(
            {
                "id": None,
                "name": record["name"],
                "description": record["description"],
                "updated_at": None,
                "active_algorithm": record["active_algorithm"],
                "is_starter": 1,
            }
        )
    for row in list_portfolios_readonly(path):
        if row["name"] in BUILTIN_PRESETS or row["name"] == LEGACY_STARTER_NAME:
            continue
        rows.append(row)
    return rows
