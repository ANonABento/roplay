"""Display blocks: small JSON pieces a page can draw without knowing where the data came from.

The console's browse pages (the skill factory, the library) show files and records whose shape changes as
stages and libraries grow. Instead of one hand-written view per file, the read models turn what is on disk
into a short list of typed blocks and the page has one renderer per block kind:

    kv      {"title", "rows": [[key, text], ...]}                    scalars
    bars    {"title", "rows": [[label, number], ...]}                a dict of numbers (counts, medians)
    table   {"title", "columns": [...], "rows": [[...]], "total"}    a list / dict of records
    text    {"title", "text"}
    json    {"title", "data"}                                        whatever fits nothing else (shown folded)
    image / video  {"title", "ref": {"type", "path"}}                a file the server hands out
    lazy    {"title", "ref": {...}}                                  a block built on request (a preview)
    shape   {"primitive", "dims", "rgb"}                             an item's outline, to scale
    plans   {"title", "plans": [...]}                                tables seen from above (factory previews)

`from_json` is the general rule: it reads any JSON value and gives the blocks that show it best. Pure: no
files, no imports from the rest of roplay.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

Block = Dict[str, Any]

TABLE_MAX_ROWS = 200        # rows sent per table (the block's "total" says how many there are)
TABLE_MAX_COLUMNS = 40
TABLE_NESTED_MAX_KEYS = 8   # a record's nested dict is spread into "a.b" columns only when it is this small
CELL_MAX_CHARS = 240        # longer text in a cell or a kv row is cut (the file itself is one click away)
FACET_MAX_DEPTH = 2         # how deep `from_json` follows nested dicts before it falls back to a json block
JSON_MAX_CHARS = 20000      # a json block larger than this is cut to its top-level keys
SCALARS = (str, int, float, bool, type(None))
TITLE_JOIN = " · "
CUT_MARK = "…"


def is_scalar(v: Any) -> bool:
    return isinstance(v, SCALARS)


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def cell(v: Any) -> Any:
    """A value as a table cell: numbers and booleans as they are, text cut, a list of scalars joined."""
    if isinstance(v, bool) or v is None or is_number(v):
        return v
    if isinstance(v, (list, tuple)) and all(is_scalar(x) for x in v):
        v = ", ".join(str(x) for x in v)
    elif not isinstance(v, str):
        v = _compact(v)
    return v if len(v) <= CELL_MAX_CHARS else v[:CELL_MAX_CHARS - 1] + CUT_MARK


def _compact(v: Any) -> str:
    import json

    return json.dumps(v, separators=(",", ":"), default=str)


def label(key: Any) -> str:
    """A key as people read it: "timing_s_median" -> "timing s median"."""
    return str(key).replace("_", " ")


EMPTY = (None, "", [], ())  # a kv row with nothing to say is left out


def kv(title: str, rows: Iterable[Sequence[Any]], keep_empty: bool = False, **extra: Any) -> Block:
    """keep_empty: a file's own keys are all shown (an empty list there is an answer: "nothing skipped")."""
    return {"kind": "kv", "title": title, "rows": [[str(k), cell(v)] for k, v in rows if keep_empty or v not in EMPTY],
            **extra}


def bars(title: str, rows: Iterable[Sequence[Any]], **extra: Any) -> Block:
    return {"kind": "bars", "title": title, "rows": [[str(k), v] for k, v in rows], **extra}


def text(title: str, body: str, **extra: Any) -> Block:
    return {"kind": "text", "title": title, "text": body, **extra}


def raw(title: str, data: Any, **extra: Any) -> Block:
    if len(_compact(data)) > JSON_MAX_CHARS:
        data = {"cut": f"larger than {JSON_MAX_CHARS} characters: open the file",
                "keys": list(data) if isinstance(data, Mapping) else f"{len(data)} entries"}
    return {"kind": "json", "title": title, "data": data, **extra}


def file_ref(kind: str, title: str, ref_type: str, path: str, **extra: Any) -> Block:
    """An image / video / lazy block: the server that hands the file out turns the ref into a URL."""
    return {"kind": kind, "title": title, "ref": {"type": ref_type, "path": path}, **extra}


def shape(primitive: Optional[str], dims: Optional[Sequence[float]], rgb: Optional[Sequence[float]] = None) -> Optional[Block]:
    """An item's outline to scale (cylinder [radius, height]; box [x, y, z]; sphere [radius]); None without a size."""
    if not primitive or not dims:
        return None
    return {"kind": "shape", "primitive": primitive, "dims": [float(x) for x in dims],
            "rgb": [float(x) for x in rgb[:3]] if rgb else None}


def _flat(record: Mapping[str, Any]) -> Dict[str, Any]:
    """A record's columns: its scalars and lists of scalars, a nested tally as one cell, and the scalars of its
    small nested dicts as "a.b" columns."""
    out: Dict[str, Any] = {}
    for k, v in record.items():
        if is_scalar(v) or (isinstance(v, (list, tuple)) and all(is_scalar(x) for x in v)):
            out[str(k)] = v
        elif isinstance(v, Mapping) and v and all(is_number(x) for x in v.values()):
            out[str(k)] = ", ".join(f"{kk} {vv:g}" for kk, vv in v.items())  # a tally: one cell ("white can 14, ...")
        elif isinstance(v, Mapping) and len(v) <= TABLE_NESTED_MAX_KEYS:
            for kk, vv in v.items():
                if is_scalar(vv):
                    out[f"{k}.{kk}"] = vv
    return out


def table(title: str, records: Sequence[Mapping[str, Any]], key_column: Optional[str] = None,
          keys: Optional[Sequence[Any]] = None, **extra: Any) -> Block:
    """Records as a table. Columns: every flat key, in the order first seen. `keys` (with `key_column`) puts
    each record's name in a first column (a dict of records)."""
    flat = [_flat(r) for r in records]
    columns: List[str] = []
    for r in flat:
        for k in r:
            if k not in columns:
                columns.append(k)
    columns = columns[:TABLE_MAX_COLUMNS]
    rows = [[cell(r.get(c)) for c in columns] for r in flat[:TABLE_MAX_ROWS]]
    if keys is not None:
        columns = [key_column or "name"] + columns
        rows = [[str(k)] + row for k, row in zip(keys, rows)]
    return {"kind": "table", "title": title, "columns": columns, "rows": rows, "total": len(flat), **extra}


def from_json(data: Any, title: str = "", depth: int = 0, **extra: Any) -> List[Block]:
    """The blocks that show a JSON value: scalars together as one kv block, a dict of numbers as bars, a list
    or dict of records as a table, a nested dict followed (to FACET_MAX_DEPTH), anything else as raw json."""
    if isinstance(data, Mapping):
        if not data:
            return []
        vals = list(data.values())
        if all(is_number(v) for v in vals):
            return [bars(title, data.items(), **extra)]
        if all(isinstance(v, Mapping) for v in vals) and _alike(vals):
            return [table(title, vals, key_column=extra.pop("key_column", "name"), keys=list(data), **extra)]
        if depth >= FACET_MAX_DEPTH:
            return [raw(title, data, **extra)]
        out: List[Block] = []
        flat = [(label(k), v) for k, v in data.items() if _kv_able(v)]
        if flat:
            out.append(kv(title, flat, keep_empty=True, **extra))
        for k, v in data.items():
            if not _kv_able(v):
                out += from_json(v, TITLE_JOIN.join(x for x in (title, label(k)) if x), depth + 1, **extra)
        return out
    if isinstance(data, (list, tuple)):
        if not data:
            return []
        if all(isinstance(v, Mapping) for v in data):
            return [table(title, data, **extra)]
        if all(is_scalar(v) for v in data):
            return [kv(title, [(str(i), v) for i, v in enumerate(data)], **extra)]
        return [raw(title, data, **extra)]
    return [kv(title, [("value", data)], **extra)]


def _kv_able(v: Any) -> bool:
    """Shown as one row of the kv block: a scalar, or a short list of scalars (empty lists too)."""
    return is_scalar(v) or (isinstance(v, (list, tuple)) and all(is_scalar(x) for x in v))


def _alike(records: Sequence[Mapping[str, Any]]) -> bool:
    """Do these dicts read as rows of one table (some key in common, or a single record with flat values)?"""
    if len(records) == 1:
        return any(is_scalar(v) for v in records[0].values())
    common = set(records[0])
    for r in records[1:]:
        common &= set(r)
    return bool(common)
