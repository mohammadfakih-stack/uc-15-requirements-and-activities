"""UC-15's API service (2026-11-22, docs/FASTAPI_PROPOSAL.md in UC-2-Scratch): a thin FastAPI layer over uc15.py.
It adds jobs, caller identity, limits and an audit log; the analysis itself is the library's.

Run it with:  venv/Scripts/python.exe -m uvicorn api.app:create_app --factory --port 8015
Keys:         venv/Scripts/python.exe -m api.keys add <name> <role> [--client <client>]
Audit check:  venv/Scripts/python.exe -m api.audit verify
"""
