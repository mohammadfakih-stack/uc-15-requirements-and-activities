"""Read UC-15's table definitions from the database catalogue. SELECT only (readonly connection); prints no
settings or credentials. Writes schema.json and schema.sql (generated DDL) to the output folder.
Usage: python storage/read_schema.py <project folder holding .env> <output folder>"""
import json, os, sys
proj, out = sys.argv[1:3]
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(proj, ".env"))
import pyodbc
e = os.environ
auth = f"UID={e['MSSQL_USERNAME']};PWD={e['MSSQL_PASSWORD']};" if e.get("MSSQL_USERNAME") else "Trusted_Connection=yes;"
conn = pyodbc.connect(f"DRIVER={e['MSSQL_DRIVER']};SERVER={e['MSSQL_SERVER']};DATABASE={e['MSSQL_DATABASE']};{auth}"
                      "TrustServerCertificate=yes;", timeout=20, readonly=True)
cur = conn.cursor()


def q(sql, *a):
    cur.execute(sql, *a)
    names = [c[0] for c in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


core = ["Requirement", "RequirementSpan", "Activity", "ActivitySpan", "RequirementType", "llm_settings", "llm_usage"]
FK_OUT = """SELECT DISTINCT rt.name FROM sys.foreign_keys fk JOIN sys.tables pt ON pt.object_id = fk.parent_object_id
            JOIN sys.tables rt ON rt.object_id = fk.referenced_object_id WHERE pt.name = ?"""
FK_IN = """SELECT DISTINCT pt.name FROM sys.foreign_keys fk JOIN sys.tables pt ON pt.object_id = fk.parent_object_id
           JOIN sys.tables rt ON rt.object_id = fk.referenced_object_id WHERE rt.name = ?"""
LOOKUPS = ["Department", "ActivityType"]        # lookup lists from earlier migrations; no foreign key to these tables
tables, todo = [], list(core) + LOOKUPS
while todo:                                     # the UC-15 tables, plus any table they reference by foreign key
    t = todo.pop(0)
    if t not in tables:
        tables.append(t)
        todo += [r["name"] for r in q(FK_OUT, t)]
refs_in = {t: [r["name"] for r in q(FK_IN, t)] for t in core}

COLS = """SELECT c.column_id, c.name, ty.name AS type, c.max_length, c.precision, c.scale, c.is_nullable, c.is_identity,
          CAST(ic.seed_value AS nvarchar(40)) AS seed, CAST(ic.increment_value AS nvarchar(40)) AS incr,
          dc.name AS default_name, dc.definition AS default_def, cc.definition AS computed
          FROM sys.columns c JOIN sys.types ty ON ty.user_type_id = c.user_type_id
          LEFT JOIN sys.identity_columns ic ON ic.object_id = c.object_id AND ic.column_id = c.column_id
          LEFT JOIN sys.default_constraints dc ON dc.object_id = c.default_object_id
          LEFT JOIN sys.computed_columns cc ON cc.object_id = c.object_id AND cc.column_id = c.column_id
          WHERE c.object_id = OBJECT_ID(?) ORDER BY c.column_id"""
IDX = """SELECT i.name, i.type_desc, i.is_primary_key, i.is_unique, i.is_unique_constraint, i.has_filter,
         i.filter_definition,
         STRING_AGG(CASE WHEN ic.is_included_column = 0 THEN c.name + CASE WHEN ic.is_descending_key = 1
                    THEN ' DESC' ELSE '' END END, ', ') WITHIN GROUP (ORDER BY ic.key_ordinal) AS keys,
         STRING_AGG(CASE WHEN ic.is_included_column = 1 THEN c.name END, ', ') AS included
         FROM sys.indexes i JOIN sys.index_columns ic ON ic.object_id = i.object_id AND ic.index_id = i.index_id
         JOIN sys.columns c ON c.object_id = ic.object_id AND c.column_id = ic.column_id
         WHERE i.object_id = OBJECT_ID(?)
         GROUP BY i.name, i.type_desc, i.is_primary_key, i.is_unique, i.is_unique_constraint, i.has_filter,
                  i.filter_definition
         ORDER BY i.is_primary_key DESC, i.name"""
FKS = """SELECT fk.name, STRING_AGG(pc.name, ', ') WITHIN GROUP (ORDER BY fkc.constraint_column_id) AS cols,
         rt.name AS ref_table, STRING_AGG(rc.name, ', ') WITHIN GROUP (ORDER BY fkc.constraint_column_id) AS ref_cols,
         fk.delete_referential_action_desc AS on_delete, fk.update_referential_action_desc AS on_update,
         fk.is_disabled, fk.is_not_trusted
         FROM sys.foreign_keys fk JOIN sys.foreign_key_columns fkc ON fkc.constraint_object_id = fk.object_id
         JOIN sys.columns pc ON pc.object_id = fkc.parent_object_id AND pc.column_id = fkc.parent_column_id
         JOIN sys.columns rc ON rc.object_id = fkc.referenced_object_id AND rc.column_id = fkc.referenced_column_id
         JOIN sys.tables rt ON rt.object_id = fk.referenced_object_id
         WHERE fk.parent_object_id = OBJECT_ID(?)
         GROUP BY fk.name, rt.name, fk.delete_referential_action_desc, fk.update_referential_action_desc,
                  fk.is_disabled, fk.is_not_trusted"""
META = """SELECT s.name AS sch, CONVERT(varchar(19), o.create_date, 120) AS created,
          CONVERT(varchar(19), o.modify_date, 120) AS modified
          FROM sys.tables o JOIN sys.schemas s ON s.schema_id = o.schema_id WHERE o.object_id = OBJECT_ID(?)"""

schema = {}
for t in tables:
    schema[t] = {"meta": q(META, t)[0], "columns": q(COLS, t), "indexes": q(IDX, t), "foreign_keys": q(FKS, t),
                 "checks": q("SELECT name, definition FROM sys.check_constraints WHERE parent_object_id = OBJECT_ID(?)", t),
                 "triggers": q("SELECT name, is_disabled FROM sys.triggers WHERE parent_id = OBJECT_ID(?)", t),
                 "uc15": t in core, "referenced_by": refs_in.get(t)}
cur.execute("SELECT CAST(SERVERPROPERTY('ProductVersion') AS nvarchar(50)), "
            "CAST(DATABASEPROPERTYEX(DB_NAME(), 'Collation') AS nvarchar(100))")
ver, coll = cur.fetchone()
conn.close()


def coltype(c):
    t, n = c["type"], c["max_length"]
    if t in ("nvarchar", "nchar"):
        return f"{t}({'max' if n == -1 else n // 2})"
    if t in ("varchar", "char", "varbinary", "binary"):
        return f"{t}({'max' if n == -1 else n})"
    if t in ("decimal", "numeric"):
        return f"{t}({c['precision']},{c['scale']})"
    if t in ("datetime2", "time", "datetimeoffset"):
        return f"{t}({c['scale']})"
    return t


order, seen = [], set()


def visit(t):
    if t in seen:
        return
    seen.add(t)
    for fk in schema[t]["foreign_keys"]:
        if fk["ref_table"] in schema:
            visit(fk["ref_table"])
    order.append(t)


for t in tables:
    visit(t)

import datetime
ddl = [f"-- Generated {datetime.date.today()} from the database catalogue (SQL Server {ver}, collation {coll}). Read only.",
       "-- Referenced tables first; foreign keys at the end.", ""]
for t in order:
    s, sch = schema[t], schema[t]["meta"]["sch"]
    lines = []
    for c in s["columns"]:
        if c["computed"]:
            lines.append(f"    [{c['name']}] AS {c['computed']}")
            continue
        line = f"    [{c['name']}] {coltype(c)}"
        if c["is_identity"]:
            line += f" IDENTITY({c['seed']},{c['incr']})"
        line += " NULL" if c["is_nullable"] else " NOT NULL"
        if c["default_def"]:
            line += f" CONSTRAINT [{c['default_name']}] DEFAULT {c['default_def']}"
        lines.append(line)
    for i in s["indexes"]:
        if i["is_primary_key"]:
            lines.append(f"    CONSTRAINT [{i['name']}] PRIMARY KEY {i['type_desc']} ({i['keys']})")
        elif i["is_unique_constraint"]:
            lines.append(f"    CONSTRAINT [{i['name']}] UNIQUE {i['type_desc']} ({i['keys']})")
    for k in s["checks"]:
        lines.append(f"    CONSTRAINT [{k['name']}] CHECK {k['definition']}")
    ddl.append(f"CREATE TABLE [{sch}].[{t}] (\n" + ",\n".join(lines) + "\n);")
    for i in s["indexes"]:
        if not (i["is_primary_key"] or i["is_unique_constraint"]):
            ddl.append(f"CREATE {'UNIQUE ' if i['is_unique'] else ''}{i['type_desc']} INDEX [{i['name']}] "
                       f"ON [{sch}].[{t}] ({i['keys']})"
                       + (f" INCLUDE ({i['included']})" if i["included"] else "")
                       + (f" WHERE {i['filter_definition']}" if i["has_filter"] else "") + ";")
    for tr in s["triggers"]:
        ddl.append(f"-- trigger [{tr['name']}] exists on {t} (definition not read)")
    ddl.append("")
for t in order:
    for fk in schema[t]["foreign_keys"]:
        rs = schema[fk["ref_table"]]["meta"]["sch"] if fk["ref_table"] in schema else "dbo"
        ddl.append(f"ALTER TABLE [{schema[t]['meta']['sch']}].[{t}] ADD CONSTRAINT [{fk['name']}] FOREIGN KEY "
                   f"({fk['cols']}) REFERENCES [{rs}].[{fk['ref_table']}] ({fk['ref_cols']})"
                   + (f" ON DELETE {fk['on_delete'].replace('_', ' ')}" if fk["on_delete"] != "NO_ACTION" else "")
                   + (f" ON UPDATE {fk['on_update'].replace('_', ' ')}" if fk["on_update"] != "NO_ACTION" else "")
                   + ";" + ("  -- disabled" if fk["is_disabled"] else "")
                   + ("  -- not trusted" if fk["is_not_trusted"] else ""))
os.makedirs(out, exist_ok=True)
json.dump({"server_version": ver, "collation": coll, "tables": schema},
          open(os.path.join(out, "schema.json"), "w", encoding="utf-8"), indent=1, default=str)
open(os.path.join(out, "schema.sql"), "w", encoding="utf-8").write("\n".join(ddl) + "\n")
for t in order:
    s = schema[t]
    print(f"{t:22} uc15={s['uc15']!s:5} cols={len(s['columns']):2} idx={len(s['indexes'])} fk={len(s['foreign_keys'])} "
          f"chk={len(s['checks'])} trg={len(s['triggers'])} created={s['meta']['created']} "
          f"modified={s['meta']['modified']} referenced_by={s['referenced_by']}")
