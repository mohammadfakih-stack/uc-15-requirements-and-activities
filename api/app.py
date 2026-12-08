"""UC-15's API service (docs/FASTAPI_PROPOSAL.md in UC-2-Scratch). A thin layer over uc15.py:

    GET  /v1/health                     anyone      up, and whether the kill switch is on
    GET  /v1/about                      any key     prompt versions, catalogue models, the default model
    GET  /v1/options                    service     the approved models a person may pick per analysis (B3)
    POST /v1/analyses                   service     start a job (202 + job_id); Idempotency-Key honoured
    POST /v1/analyses/upload            service     the same from a form: PDF / Word files (`files`, optional
                                                    `previous_files`) and the other fields as JSON (`request`)
    GET  /v1/analyses?archived=         service     the caller's own analyses, one row per regulation with its
                                                    earlier versions (not paged)
    GET  /v1/analyses/activity          service     the caller's analyses that ended in the last 7 days, at most 30
    POST /v1/analyses/{job_id}/archive | /restore   hide an ended analysis from the list, or show it again
    GET  /v1/analyses/{job_id}          its caller  state, cost, and the result with its AI disclosure when done
    POST /v1/analyses/{job_id}/cancel   its caller  queued: cancelled now; running: stops before its next call
    GET  /v1/analyses/{job_id}/requirements[/{local_id}] | /activities | /flags | /sections
    GET  /v1/analyses/{job_id}/export?format=xlsx|csv|json[&table=requirements|activities]
                                        its caller  a finished result as a file, with the AI notice (api/export.py)
                                        its caller  a finished result in pages of 50 ({total, page, size, items}),
                                                    one requirement with its source text, flags, section status
    GET  /v1/register/requirements[/{id}] | /activities | /filters
    GET  /v1/register/export?table=requirements|activities&format=xlsx|csv|json[&filters]
                                        service     the Requirement and Activity Register: every current requirement
                                                    and activity across analysed regulations, paged and filtered,
                                                    each with the caller's own latest analysis (storage on; B1)
    POST /v1/feedback                   client      a client's corrections; the client comes from the key
    GET  /v1/feedback                   reviewer    the review queue (storage on)
    POST /v1/feedback/{id}/review       reviewer    accept / reject, scope client / general; the reviewer is the key
    POST /v1/admin/pause | /resume      admin       the kill switch, no redeploy

A `gateway` key's request must name the signed-in person (api.user_header, X-User by default; department and roles
headers too); no other key's request may. People may start, read and cancel their own analyses when one of their
roles is in api.analysis_roles, and nothing else yet. Jobs and audit entries record the person beside the key.
A person's GET /v1/analyses/{job_id} gives summary counts, not the full lists (those come from the paged reads).

Run: venv/Scripts/python.exe -m uvicorn api.app:create_app --factory --port 8015 (behind a TLS proxy)."""
import base64
import contextlib
import binascii
import collections
import hashlib
import json
import logging
import secrets
import threading
import time
from dataclasses import replace
from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.concurrency import run_in_threadpool

import uc15
from api import export as exports
from api import upload_guard
from api import settings as api_settings
from api.audit import AuditLog, AuditTable
from api.jobs import JobStore, now as _now, summarise as _summary
from api.keys import Caller, KeyRing, Viewer
from api.runner import Runner

log = logging.getLogger("uc15.api")


# ------------------------------------------------------------------------------------------------ request bodies --
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")       # unknown fields refused: e.g. a file path, or a client name


class Section(_Strict):
    id: Optional[Union[str, int]] = None
    reference: str = ""
    text: str


class Document(_Strict):
    source_document: str = Field(min_length=1, max_length=200)
    text: str = ""
    file_base64: Optional[str] = Field(None, description="the PDF or Word file, base64; never a path")
    file_name: Optional[str] = Field(None, max_length=255)
    html: Optional[str] = None
    sections: Optional[List[Section]] = None

    @model_validator(mode="after")
    def _has_text(self):
        if not self.text.strip() and not self.sections and not self.file_base64:
            raise ValueError("a document needs text, sections or a file")
        return self


class AnalysisRequest(_Strict):
    documents: List[Document] = Field(min_length=1)
    previous_documents: Optional[List[Document]] = None
    document_title: str = Field("", max_length=500)
    regulator: str = Field("", max_length=300)
    reference: str = Field("", max_length=300)
    publication_date: str = Field("", max_length=50)
    requirement_types: Optional[List[str]] = None
    regulation_id: Optional[int] = None
    version_id: Optional[int] = None
    selection: bool = False
    reanalyse: bool = False
    layers: Literal["full", "requirements"] = "full"
    client_document: bool = Field(False, description="a client's own document: local models only")
    # plan item B3: a shortlist entry from GET /v1/options (config/llm.yml `options`), never a free model name
    extractor: Optional[str] = Field(None, max_length=100, description="the extractor option; activities follow it")
    reviewer: Optional[str] = Field(None, max_length=100, description="the reviewer option, another model family")


class FeedbackRequest(_Strict):
    findings: List[Dict[str, Any]] = Field(min_length=1)
    result: Dict[str, Any]
    regulation_id: Optional[int] = None


class ReviewRequest(_Strict):
    decision: Literal["accepted", "rejected"]
    scope: Literal["client", "general"] = "client"


# ------------------------------------------------------------------------------------------------------- helpers --
def _fingerprint(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _library_documents(docs: List[Document], s: dict) -> List[dict]:
    """The request's documents in the library's shape (processor/documents.py); files decoded and size-checked."""
    out = []
    for d in docs:
        if d.sections:
            out.append({"source_document": d.source_document,
                        "sections": [x.model_dump(exclude_none=True) for x in d.sections]})
            continue
        doc = {"source_document": d.source_document, "text": d.text}
        if d.html:
            doc["html"] = d.html
        if d.file_base64:
            try:
                data = base64.b64decode(d.file_base64, validate=True)
            except (binascii.Error, ValueError):
                raise HTTPException(400, f"{d.source_document}: file_base64 is not valid base64")
            if len(data) > s["max_file_bytes"]:
                raise HTTPException(413, f"{d.source_document}: file over {s['max_file_bytes']} bytes")
            try:                                       # checked before anything reads it (api/upload_guard.py)
                upload_guard.check(data, d.file_name or "", d.source_document)
            except ValueError as e:
                raise HTTPException(422, str(e))
            doc["file"] = data
            if d.file_name:
                doc["file_name"] = d.file_name
        out.append(doc)
    return out


def _text_size(docs: List[Document]) -> int:
    return sum(len(d.text) + len(d.html or "") + sum(len(x.text) for x in d.sections or []) for d in docs)


def _disclosure(result: dict) -> dict:
    """Every result says it was produced by AI, with which models and prompts, and what a person should check."""
    llm = result.get("llm") or {"requirements": result}
    models = sorted({m for layer in llm.values() for m in (layer.get("models") or {}).values()
                     if isinstance(m, str)})
    versions = {k: v for layer in llm.values() for k, v in (layer.get("prompt_versions") or {}).items()}
    return {"ai_generated": True,
            "notice": "Produced by AI models. A person should review it before relying on it.",
            "models": models, "prompt_versions": versions,
            "for_review": {"requirements_flagged": sum(1 for r in result.get("requirements") or []
                                                       if r.get("needs_manual_review")),
                           "sections_flagged": len(result.get("flagged_sections") or []),
                           "failed_steps": len(result.get("failed") or [])}}


PAGE, MAX_PAGE = 50, 200                             # rows a page, as UC-108's item lists
EXPORT_LIMIT = 10_000                                # rows in one register download; more asks for narrower filters
ACTIVITY_DAYS, ACTIVITY_MAX = 7, 30                  # the recent-activity feed, as UC-108's /check-activity


def _list_row(job: dict) -> dict:
    """A job as the list shows it: its public fields, whether its result is still there, and its archive mark."""
    row = JobStore.public(job)
    row["result"] = ("available" if job["has_result"] else "deleted") if job["state"] == "done" else None
    row["archived"] = {"at": job["archived_at"], "by": job["archived_by"]} if job["archived_at"] else None
    # the counts of a finished analysis whose result is still there (B2), so a list needs no job-view reads
    row["summary"] = json.loads(job["summary"]) if row["result"] == "available" and job.get("summary") else None
    return row


def _by_regulation(jobs: list) -> list:
    """Newest-first jobs as one row per regulation: its latest analysis, the earlier ones under `versions`
    (newest first). An analysis with no regulation is a row of its own."""
    rows, seen = [], {}
    for job in jobs:
        row = _list_row(job)
        key = job["regulation_id"]
        if key is not None and key in seen:
            seen[key]["versions"].append(row)
            continue
        row["versions"] = []
        rows.append(row)
        if key is not None:
            seen[key] = row
    return rows


def _choice(extractor: Optional[str], reviewer: Optional[str]) -> Optional[dict]:
    """The shortlist options a request picked (plan item B3), checked before any job exists: `None` when it picked
    none (config/llm.yml's steps run, as before). Activities follow the extractor; the reviewer must be another
    family, and when only the extractor is picked it is the default reviewer, or else the first of another family."""
    if extractor is None and reviewer is None:
        return None
    from processor import llm_config
    options = llm_config.get_config().options
    if not options:
        raise HTTPException(422, "this service offers no model options")
    pick = lambda role, name: next((o for o in options[role] if o.model == name), None)
    names = lambda role: ", ".join(o.model for o in options[role])
    e = pick("extractors", extractor) if extractor else next(o for o in options["extractors"] if o.default)
    if e is None:
        raise HTTPException(422, f"extractor {extractor!r} is not an offered option ({names('extractors')})")
    if reviewer:
        r = pick("reviewers", reviewer)
        if r is None:
            raise HTTPException(422, f"reviewer {reviewer!r} is not an offered option ({names('reviewers')})")
        if r.family == e.family:
            raise HTTPException(422, f"the reviewer must be from another model family than the extractor "
                                     f"({r.model} and {e.model} are both {e.family})")
    else:
        others = [o for o in options["reviewers"] if o.family != e.family]
        r = next((o for o in others if o.default), others[0] if others else None)
        if r is None:
            raise HTTPException(422, f"no offered reviewer is from another family than {e.model}")
    from processor.activity_analyzer import STEPS as ACTIVITY_STEPS
    from processor.requirement_analyzer import STEPS as REQUIREMENT_STEPS
    model = {step: e.model for step in REQUIREMENT_STEPS + ACTIVITY_STEPS}
    model["req-review"] = r.model
    return {"model": model, "review_labels": r.label_flags,
            "record": {"extractor": e.model, "reviewer": r.model, "reviewer_label_flags": r.label_flags}}


def _option_rows(options: list) -> list:
    return [{"model": o.model, "label": o.label, "tier": o.tier, "family": o.family, "default": o.default,
             **({"label_flags": o.label_flags} if not o.label_flags else {})} for o in options]


def _page(rows: list, page: int, size: int) -> dict:
    return {"total": len(rows), "page": page, "size": size, "items": rows[(page - 1) * size: page * size]}


class _RateLimit:
    def __init__(self, per_minute: int):
        self.per_minute, self.seen, self.lock = per_minute, collections.defaultdict(collections.deque), threading.Lock()

    def allow(self, name: str) -> bool:
        cutoff = time.monotonic() - 60
        with self.lock:
            q = self.seen[name]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(time.monotonic())
            return True


# ----------------------------------------------------------------------------------------------------------- app --
def create_app(overrides: Optional[dict] = None) -> FastAPI:
    s = api_settings.load(overrides)
    stored = uc15.storage_enabled()
    if stored:          # UC-15's own database: jobs, results (kept), audit and register (tracker UC-15-T26)
        from api.jobs_sqlserver import SqlJobStore
        from storage import db
        from storage.register import RegisterReader
        store, audit, register = SqlJobStore(db.params()), AuditTable(db.params()), RegisterReader(db.params())
    else:               # development and tests: the local job file and audit file, no register
        store, audit = JobStore(s["data_dir"]), AuditLog(f"{s['data_dir']}/audit.jsonl")
        register = None
    keys = KeyRing(s["keys_file"])
    runner = Runner(store, audit, s)
    limiter = _RateLimit(int(s["requests_per_minute"]))
    interrupted = store.interrupt_unfinished()
    store.purge(s["result_days"], s["collected_grace_minutes"])
    audit.write("service_started", interrupted_jobs=interrupted)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        runner.shutdown()

    app = FastAPI(title="UC-15 Regulatory Requirements and Activities", version="1", lifespan=lifespan,
                  docs_url="/v1/docs", openapi_url="/v1/openapi.json", redoc_url=None)
    app.state.store, app.state.audit, app.state.runner, app.state.settings = store, audit, runner, s

    @app.middleware("http")
    async def request_id_and_size(request: Request, call_next):
        request.state.request_id = secrets.token_hex(6)
        length = request.headers.get("content-length")
        if request.method in ("POST", "PUT", "PATCH") and not (length and length.isdigit()):
            return JSONResponse({"error": "Content-Length is required", "request_id": request.state.request_id},
                                status_code=411)
        if length and length.isdigit() and int(length) > s["max_body_bytes"]:
            return JSONResponse({"error": f"request over {s['max_body_bytes']} bytes",
                                 "request_id": request.state.request_id}, status_code=413)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse({"error": exc.detail, "request_id": getattr(request.state, "request_id", None)},
                            status_code=exc.status_code, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def bad_body(request: Request, exc: RequestValidationError):
        problems = [{"where": ".".join(str(p) for p in e.get("loc", ())), "problem": e.get("msg")}
                    for e in exc.errors()][:20]
        return JSONResponse({"error": "invalid request", "problems": problems,
                             "request_id": getattr(request.state, "request_id", None)}, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        rid = getattr(request.state, "request_id", None)
        log.exception("[request=%s] unexpected error", rid)
        return JSONResponse({"error": "internal error", "request_id": rid}, status_code=500)

    def refuse(request: Request, status: int, reason: str, who: Optional[Caller] = None):
        audit.write("refused", reason=reason, caller=who.name if who else None, path=request.url.path,
                    request_id=request.state.request_id)
        raise HTTPException(status, reason)

    def header(request: Request, who: Caller, name: str) -> Optional[str]:
        value = (request.headers.get(s[name]) or "").strip()
        if len(value) > 200 or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            refuse(request, 400, f"{s[name]} must be at most 200 characters, with no control characters", who)
        return value or None

    def person(request: Request, who: Caller) -> Optional[Viewer]:
        """The person a gateway key's request names; only a gateway key may name one, and it must."""
        user = header(request, who, "user_header")
        if who.role != "gateway":
            if user:
                refuse(request, 400, "only a gateway key may name a person", who)
            return None
        if not user:
            refuse(request, 400, f"a gateway request must name a person ({s['user_header']})", who)
        roles = header(request, who, "roles_header") or ""
        return Viewer(user, header(request, who, "department_header"),
                      tuple(r.strip() for r in roles.split(",") if r.strip()))

    def caller(request: Request, authorization: Optional[str] = Header(None)) -> Caller:
        key = authorization[7:].strip() if authorization and authorization.lower().startswith("bearer ") else None
        who = keys.lookup(key)
        if who is None:
            audit.write("refused", reason="missing or unknown key", path=request.url.path,
                        request_id=request.state.request_id)
            raise HTTPException(401, "a valid API key is required (Authorization: Bearer <key>)",
                                headers={"WWW-Authenticate": "Bearer"})
        named = person(request, who)
        if named:
            who = replace(who, person=named)
        if not limiter.allow(f"{who.name}/{who.user}" if named else who.name):   # people: a limit each
            raise HTTPException(429, f"over {s['requests_per_minute']} requests a minute for this "
                                     f"{'person' if named else 'key'}")
        request.state.caller = who
        return who

    def role(*allowed: str):
        def check(who: Caller = Depends(caller)) -> Caller:
            if who.role == "gateway":
                # people: analyses only for now (corrections and review wait on the client and role decisions)
                if "service" not in allowed:
                    raise HTTPException(403, "not open to people yet")
                if not set(who.person.roles) & set(s["analysis_roles"]):
                    raise HTTPException(403, "this person's roles can't do this")
                return who
            if who.role not in allowed:
                raise HTTPException(403, f"this key's role ({who.role}) can't do this")
            return who
        return check

    def purge() -> None:
        """Deletes stored results past their time (they hold document text); run on each job request."""
        store.purge(s["result_days"], s["collected_grace_minutes"])

    def own_job(job_id: str, who: Caller, request: Request) -> dict:
        job = store.get(job_id)
        if job is None or job["caller"] != who.name or job["submitted_by"] != who.user:   # another's job: no job
            if job is not None:                                # ... but the attempt is recorded (a made-up id isn't)
                audit.write("access_denied", job_id=job_id, caller=who.name, person=who.user,
                            request_id=request.state.request_id)
            raise HTTPException(404, "no such job")
        return job

    # ---------------------------------------------------------------------------------------------------------- #
    @app.get("/v1/health")
    def health():
        return {"status": "ok", "paused": store.paused()}

    @app.get("/v1/about")
    def about(who: Caller = Depends(caller)):
        from processor import llm_config, prompts
        cfg = llm_config.get_config()
        versions = {k: getattr(prompts, k) for k in ("EXTRACT", "CLASSIFY", "QUOTE", "DUPLICATE_CHECK",
                                                      "ACTIVITY", "GAP_CHECK", "EXAMPLES", "REVIEW", "DATA_RULE")}
        return {"service": "uc15", "api_version": "1", "prompt_versions": versions,
                "models": sorted(cfg.models), "default_model": cfg.default, "storage": uc15.storage_enabled()}

    @app.get("/v1/options")
    def model_options(who: Caller = Depends(role("service"))):
        """The approved models a person may pick for an analysis (plan item B3). Empty lists: no choice offered."""
        from processor import llm_config
        options = llm_config.get_config().options
        return {"extractors": _option_rows(options.get("extractors", [])),
                "reviewers": _option_rows(options.get("reviewers", [])),
                "rules": {"activities": "follow the extractor", "reviewer": "another model family than the extractor"}}

    @app.post("/v1/analyses", status_code=202)
    def start_analysis(body: AnalysisRequest, request: Request, who: Caller = Depends(role("service")),
                       idempotency_key: Optional[str] = Header(None, max_length=200)):
        return start(body, request, who, idempotency_key)

    @app.post("/v1/analyses/upload", status_code=202)
    async def upload_analysis(request: Request, files: List[UploadFile] = File(...),
                              previous_files: List[UploadFile] = File(default=[]),
                              fields: Optional[str] = Form(None, alias="request"),
                              who: Caller = Depends(role("service")),
                              idempotency_key: Optional[str] = Header(None, max_length=200)):
        """The JSON endpoint's analysis from a form: each file is one document, labelled with its file name; the
        other fields come as JSON in `request`. Runs exactly the JSON path (same limits, checks, job and audit)."""
        try:
            extra = json.loads(fields) if fields else {}
        except ValueError:
            raise HTTPException(422, "request must be JSON")
        if not isinstance(extra, dict):
            raise HTTPException(422, "request must be a JSON object")
        if {"documents", "previous_documents"} & set(extra):
            raise HTTPException(422, "send the documents as files, not inside request")

        async def documents(parts: List[UploadFile], field: str) -> List[dict]:
            out, names = [], set()
            for part in parts:
                name = (part.filename or "").strip() or f"{field}-{len(out) + 1}"
                if name in names:
                    raise HTTPException(422, f"{field}: two files are named {name!r}")
                names.add(name)
                data = await part.read(s["max_file_bytes"] + 1)
                if len(data) > s["max_file_bytes"]:
                    raise HTTPException(413, f"{name}: file over {s['max_file_bytes']} bytes")
                out.append({"source_document": name, "file_name": name,
                            "file_base64": base64.b64encode(data).decode("ascii")})
            return out
        try:
            body = AnalysisRequest.model_validate(
                {**extra, "documents": await documents(files, "files"),
                 **({"previous_documents": await documents(previous_files, "previous_files")}
                    if previous_files else {})})
        except ValidationError as e:
            raise RequestValidationError(e.errors())
        return await run_in_threadpool(start, body, request, who, idempotency_key)

    def start(body: AnalysisRequest, request: Request, who: Caller, idempotency_key: Optional[str]) -> dict:
        purge()
        if store.paused():
            raise HTTPException(503, "the service is paused")
        docs = body.documents + (body.previous_documents or [])
        if len(docs) > s["max_documents"]:
            raise HTTPException(413, f"over {s['max_documents']} documents")
        if _text_size(docs) > s["max_text_chars"]:
            raise HTTPException(413, f"over {s['max_text_chars']} characters of text")
        if store.daily_cost(who.name) >= s["daily_cap_per_key_usd"]:
            raise HTTPException(429, "this key's daily cost cap is reached")
        documents = _library_documents(body.documents, s)
        previous = _library_documents(body.previous_documents, s) if body.previous_documents is not None else None
        chosen = _choice(body.extractor, body.reviewer)       # a bad pick is refused before any job exists
        fingerprint = _fingerprint(body.model_dump())
        if body.regulation_id is not None and not idempotency_key:
            running = store.active_for_regulation(body.regulation_id)
            if running:
                raise HTTPException(409, f"regulation {body.regulation_id} is already being analysed "
                                         f"(job {running})")
        job, created = store.create(who.name, body.layers, fingerprint, idempotency_key, body.regulation_id,
                                    request.state.request_id, submitted_by=who.user,
                                    labels={"title": body.document_title, "regulator": body.regulator,
                                            "reference": body.reference, "version_id": body.version_id})
        if not created:
            if job["input_sha256"] != fingerprint:
                raise HTTPException(422, "this Idempotency-Key was used with a different request")
            return {**store.public(job), "poll": f"/v1/analyses/{job['job_id']}", "repeated": True}
        meta = {k: getattr(body, k) for k in ("document_title", "regulator", "reference", "publication_date")}
        regulation_id, version_id = body.regulation_id, body.version_id
        if stored:      # the register needs a regulation and version: the library's, or UC-15's own for an upload
            try:
                regulation_id, version_id = uc15.open_storage().record_source(
                    body.regulation_id, body.version_id, _fingerprint([d.model_dump() for d in body.documents]),
                    title=body.document_title, regulator=body.regulator, reference=body.reference,
                    publication_date=body.publication_date)
            except ValueError as e:                    # a version that belongs to another regulation
                store.finish(job["job_id"], "failed", error=str(e)[:300])
                raise HTTPException(422, str(e))
            except Exception:
                log.exception("[request=%s] the regulation could not be recorded", request.state.request_id)
                store.finish(job["job_id"], "failed", error="the database did not answer")
                raise HTTPException(503, "the database did not answer; try again")
            store.set_saved(job["job_id"], regulation_id, version_id)
        common = dict(requirement_types=body.requirement_types, regulation_id=regulation_id,
                      version_id=version_id, previous_documents=previous, reanalyse=body.reanalyse,
                      **meta)

        if chosen:
            common.update(model=chosen["model"], review_labels=chosen["review_labels"])

        def work(hooks: dict) -> dict:
            if body.layers == "requirements":
                result = uc15.analyze_requirements(documents, hooks=hooks, **common)
            else:
                result = uc15.analyze(documents, selection=body.selection, hooks=hooks, **common)
            if chosen:
                result["options"] = chosen["record"]           # which shortlist entries ran (B3)
            return result

        audit.write("job_submitted", job_id=job["job_id"], caller=who.name, person=who.user,
                    request_id=request.state.request_id,
                    kind=body.layers, input_sha256=fingerprint, regulation_id=body.regulation_id,
                    version_id=body.version_id, documents=len(body.documents), client_document=body.client_document,
                    options=chosen["record"] if chosen else None)
        runner.submit(job["job_id"], who, request.state.request_id, work, body.regulation_id, body.client_document)
        return {**store.public(job), "poll": f"/v1/analyses/{job['job_id']}"}

    @app.get("/v1/analyses")
    def list_analyses(archived: bool = False, who: Caller = Depends(role("service"))):
        purge()
        jobs = store.owned(who.name, who.user, archived)
        for job in jobs:                                   # finished before counts were saved: fill them in once
            if job["state"] == "done" and job["has_result"] and not job.get("summary"):
                result = store.result(job["job_id"])
                if result is not None:
                    counts = _summary(result)
                    store.set_summary(job["job_id"], counts)
                    job["summary"] = json.dumps(counts)
        return {"archived": archived, "analyses": _by_regulation(jobs)}

    @app.get("/v1/analyses/activity")
    def recent_activity(who: Caller = Depends(role("service"))):
        from datetime import datetime, timedelta, timezone
        since = (datetime.now(timezone.utc) - timedelta(days=ACTIVITY_DAYS)).isoformat(timespec="seconds")
        ended = store.ended_since(who.name, who.user, since, ACTIVITY_MAX)
        return {"now": _now(), "ended": [{k: job[k] for k in ("job_id", "title", "state", "status", "finished_at")}
                                         for job in ended]}

    def archive_or_restore(job_id: str, request: Request, who: Caller, archive: bool) -> dict:
        job = own_job(job_id, who, request)
        if job["state"] in ("queued", "running"):
            raise HTTPException(409, f"the analysis is {job['state']}: cancel it first, or wait for it to end")
        store.set_archived(job_id, (who.user or who.name) if archive else None)
        audit.write("job_archived" if archive else "job_restored", job_id=job_id, caller=who.name, person=who.user,
                    request_id=request.state.request_id)
        job = store.get(job_id)
        return {**store.public(job),
                "archived": {"at": job["archived_at"], "by": job["archived_by"]} if job["archived_at"] else None}

    @app.post("/v1/analyses/{job_id}/archive")
    def archive_analysis(job_id: str, request: Request, who: Caller = Depends(role("service"))):
        return archive_or_restore(job_id, request, who, True)

    @app.post("/v1/analyses/{job_id}/restore")
    def restore_analysis(job_id: str, request: Request, who: Caller = Depends(role("service"))):
        return archive_or_restore(job_id, request, who, False)

    @app.get("/v1/analyses/{job_id}")
    def get_analysis(job_id: str, request: Request, who: Caller = Depends(role("service"))):
        purge()
        job = own_job(job_id, who, request)
        out = store.public(job)
        if job["state"] == "done":
            result = store.result(job_id)
            if result is None:
                if who.person:                                 # a person's result is only ever deleted by age
                    raise HTTPException(410, gone(who))
                out["result"] = None
                out["note"] = "the result has been deleted (collected, or past its retention); run the job again"
            else:
                if who.person:                                 # people page through the lists (below)
                    out["summary"] = _summary(result)
                else:
                    out["result"] = result
                out["disclosure"] = _disclosure(result)
                store.mark_collected(job_id)
        return out

    def gone(who: Caller) -> str:
        if who.person:
            return f"the result was deleted {s['result_days']:g} days after the analysis finished; run it again"
        return "the result has been deleted (collected, or past its retention); run the job again"

    def finished(job_id: str, who: Caller, request: Request) -> dict:
        """The stored result of the caller's own finished job: 409 before it's done, 410 once deleted."""
        purge()
        job = own_job(job_id, who, request)
        if job["state"] != "done":
            raise HTTPException(409, f"the analysis is {job['state']}: there is no result to read")
        result = store.result(job_id)
        if result is None:
            raise HTTPException(410, gone(who))
        store.mark_collected(job_id)
        return result

    def activities_by_requirement(result: dict) -> dict:
        return {a.get("requirement_local_id"): a for a in result.get("activities") or []}

    @app.get("/v1/analyses/{job_id}/requirements")
    def list_requirements(job_id: str, request: Request, page: int = Query(1, ge=1),
                          size: int = Query(PAGE, ge=1, le=MAX_PAGE), q: Optional[str] = Query(None, max_length=200),
                          disposition: Optional[str] = None, type: Optional[str] = None,
                          review: Optional[bool] = None, document: Optional[str] = None,
                          who: Caller = Depends(role("service"))):
        result = finished(job_id, who, request)
        activity = activities_by_requirement(result)
        needle = (q or "").strip().lower()
        rows = []
        for r in result.get("requirements") or []:
            if (disposition and r.get("disposition") != disposition) or (type and r.get("requirement_type") != type):
                continue
            if document and r.get("source_document") != document:
                continue
            if review is not None and bool(r.get("needs_manual_review")) != review:
                continue
            if needle and not any(needle in str(r.get(k) or "").lower() for k in ("title", "description", "quote")):
                continue
            a = activity.get(r.get("requirement_local_id"))
            rows.append({**r, "activity": {k: a.get(k) for k in ("activity_needed", "title", "priority")}
                         if a else None})
        return _page(rows, page, size)

    @app.get("/v1/analyses/{job_id}/requirements/{local_id}")
    def get_requirement(job_id: str, local_id: str, request: Request, who: Caller = Depends(role("service"))):
        result = finished(job_id, who, request)
        found = next((r for r in result.get("requirements") or [] if r.get("requirement_local_id") == local_id), None)
        if found is None:
            raise HTTPException(404, "no such requirement")
        chunk = found.get("chunk_id")
        return {**found, "activity": activities_by_requirement(result).get(local_id),
                "source_text": (result.get("chunk_texts") or {}).get(str(chunk)) if chunk is not None else None}

    @app.get("/v1/analyses/{job_id}/activities")
    def list_activities(job_id: str, request: Request, page: int = Query(1, ge=1),
                        size: int = Query(PAGE, ge=1, le=MAX_PAGE), needed: bool = True,
                        priority: Optional[str] = None, frequency_type: Optional[str] = None,
                        department: Optional[str] = None, who: Caller = Depends(role("service"))):
        result = finished(job_id, who, request)
        rows = [a for a in result.get("activities") or []
                if bool(a.get("activity_needed")) == needed
                and (not priority or a.get("priority") == priority)
                and (not frequency_type or a.get("frequency_type") == frequency_type)
                and (not department or a.get("suggested_department") == department)]
        return _page(rows, page, size)

    @app.get("/v1/analyses/{job_id}/export")
    def export_analysis(job_id: str, request: Request, format: Literal["xlsx", "csv", "json"] = "xlsx",
                        table: Literal["requirements", "activities"] = "requirements",
                        who: Caller = Depends(role("service"))):
        result = finished(job_id, who, request)
        job, disclosure = store.get(job_id), _disclosure(result)
        if format == "xlsx":
            about = [("Analysis", job["title"] or ""), ("Job ID", job_id), ("Finished at", job["finished_at"] or ""),
                     ("Exported at", _now()), ("Exported by", who.user or who.name),
                     ("Models", ", ".join(disclosure["models"])),
                     ("Prompt versions", "; ".join(f"{k} = {v}" for k, v in disclosure["prompt_versions"].items())),
                     ("Format version", str(exports.FORMAT_VERSION))]
            data, name = exports.to_xlsx(result, about), exports.file_name(job["title"], job_id, "xlsx")
        elif format == "csv":
            data, name = exports.to_csv(result, table), exports.file_name(job["title"], job_id, "csv", table)
        else:
            data = exports.to_json(result, store.public(job), disclosure)
            name = exports.file_name(job["title"], job_id, "json")
        audit.write("result_exported", job_id=job_id, caller=who.name, person=who.user, format=format,
                    table=table if format == "csv" else None, request_id=request.state.request_id)
        return Response(content=data, media_type=exports.MEDIA[format],
                        headers={"Content-Disposition": exports.disposition(name)})

    @app.get("/v1/analyses/{job_id}/flags")
    def get_flags(job_id: str, request: Request, who: Caller = Depends(role("service"))):
        result = finished(job_id, who, request)
        return {k: result.get(k) for k in ("flagged_sections", "failed", "selection", "gap_check", "review")}

    @app.get("/v1/analyses/{job_id}/sections")
    def get_sections(job_id: str, request: Request, who: Caller = Depends(role("service"))):
        result = finished(job_id, who, request)
        return {k: result.get(k) for k in ("sections", "reading")}

    @app.post("/v1/analyses/{job_id}/cancel")
    def cancel_analysis(job_id: str, request: Request, who: Caller = Depends(role("service"))):
        job = own_job(job_id, who, request)
        if job["state"] not in ("queued", "running"):
            return store.public(job)
        state = store.request_cancel(job_id)
        audit.write("job_cancel_requested", job_id=job_id, caller=who.name, person=who.user,
                    request_id=request.state.request_id,
                    state=state)
        return store.public(store.get(job_id))

    # ---------------------------------------------------------------------------------------------------------- #
    # The register (suite plan B1, tracker UC-15-T28): read-only, everyone the analysis routes let in (a regulation's
    # requirements aren't one person's); `job_id` is the caller's own latest analysis of the regulation, or None.
    def reader():
        if register is None:
            raise HTTPException(503, "the register needs storage on (config/uc15.yml storage.enabled)")
        return register

    def linked(rows: list, who: Caller) -> list:
        from storage.register import job_ids
        return job_ids(rows, store.latest_saved(who.name, who.user, {r.get("regulation_id") for r in rows}))

    Text = Optional[str]
    Disposition = Optional[Literal["OBL", "COND", "REG", "DEF", "INFO"]]
    Nature = Optional[Literal["mandatory", "prohibition", "conditional", "discretionary", "definition",
                              "informational"]]
    FrequencyType = Optional[Literal["One-Time", "Recurring", "Event-Driven"]]
    Source = Optional[Literal["library", "upload"]]

    @app.get("/v1/register/requirements")
    def register_requirements(page: int = Query(1, ge=1), size: int = Query(PAGE, ge=1, le=MAX_PAGE),
                              regulation_id: Optional[int] = None, regulator: Text = Query(None, max_length=300),
                              source: Source = None, type: Text = Query(None, max_length=100),
                              disposition: Disposition = None, nature: Nature = None, review: Optional[bool] = None,
                              q: Text = Query(None, max_length=200), who: Caller = Depends(role("service"))):
        out = reader().requirements({"regulation_id": regulation_id, "regulator": regulator, "source": source,
                                     "type": type, "disposition": disposition, "nature": nature, "review": review,
                                     "q": (q or "").strip() or None}, page, size)
        linked(out["items"], who)
        return out

    @app.get("/v1/register/requirements/{requirement_id}")
    def register_requirement(requirement_id: int, who: Caller = Depends(role("service"))):
        found = reader().requirement(requirement_id)
        if found is None:
            raise HTTPException(404, "no such requirement")
        return linked([found], who)[0]

    @app.get("/v1/register/activities")
    def register_activities(page: int = Query(1, ge=1), size: int = Query(PAGE, ge=1, le=MAX_PAGE),
                            regulation_id: Optional[int] = None, regulator: Text = Query(None, max_length=300),
                            source: Source = None, priority: Text = Query(None, max_length=50),
                            frequency_type: FrequencyType = None, department: Text = Query(None, max_length=255),
                            q: Text = Query(None, max_length=200), who: Caller = Depends(role("service"))):
        out = reader().activities({"regulation_id": regulation_id, "regulator": regulator, "source": source,
                                   "priority": priority, "frequency_type": frequency_type, "department": department,
                                   "q": (q or "").strip() or None}, page, size)
        linked(out["items"], who)
        return out

    @app.get("/v1/register/filters")
    def register_filters(who: Caller = Depends(role("service"))):
        return reader().filter_values()

    @app.get("/v1/register/export")
    def register_export(request: Request, table: Literal["requirements", "activities"] = "requirements",
                        format: Literal["xlsx", "csv", "json"] = "xlsx",
                        regulation_id: Optional[int] = None, regulator: Text = Query(None, max_length=300),
                        source: Source = None, type: Text = Query(None, max_length=100),
                        disposition: Disposition = None, nature: Nature = None, review: Optional[bool] = None,
                        priority: Text = Query(None, max_length=50), frequency_type: FrequencyType = None,
                        department: Text = Query(None, max_length=255), q: Text = Query(None, max_length=200),
                        who: Caller = Depends(role("service"))):
        """One register table as a file, under the same filters as its list route (the other table's filters are
        ignored), with the AI notice. Refused over EXPORT_LIMIT rows, so a file never grows without bound."""
        common = {"regulation_id": regulation_id, "regulator": regulator, "source": source, "q": (q or "").strip() or None}
        extra = ({"type": type, "disposition": disposition, "nature": nature, "review": review} if table == "requirements"
                 else {"priority": priority, "frequency_type": frequency_type, "department": department})
        filters = {**common, **extra}
        items, over = reader().export(table, filters, EXPORT_LIMIT)
        if over:
            raise HTTPException(422, f"over {EXPORT_LIMIT} rows match; narrow the filters to export")
        used = {k: v for k, v in filters.items() if v is not None}
        now = _now()
        if format == "xlsx":
            about = [("Register", exports.REGISTER_TITLE[table]),
                     ("Filters", "; ".join(f"{k} = {v}" for k, v in used.items()) or "none"),
                     ("Rows", str(len(items))), ("Exported at", now), ("Exported by", who.user or who.name),
                     ("Format version", str(exports.FORMAT_VERSION))]
            data = exports.register_xlsx(items, table, about)
        elif format == "csv":
            data = exports.register_csv(items, table)
        else:
            data = exports.register_json(items, table, {"exported_at": now, "filters": used})
        audit.write("register_exported", caller=who.name, person=who.user, table=table, format=format, filters=used,
                    rows=len(items), request_id=request.state.request_id)
        return Response(content=data, media_type=exports.MEDIA[format],
                        headers={"Content-Disposition": exports.disposition(
                            exports.register_file_name(table, format, now[:10]))})

    # ---------------------------------------------------------------------------------------------------------- #
    @app.post("/v1/feedback")
    def record_feedback(body: FeedbackRequest, request: Request, who: Caller = Depends(role("client"))):
        from processor.feedback import FeedbackError
        if len(body.findings) > s["max_findings"]:
            raise HTTPException(413, f"over {s['max_findings']} findings")
        try:
            out = uc15.record_feedback(body.findings, result=body.result, client=who.client, person=who.name,
                                       regulation_id=body.regulation_id)
        except (FeedbackError, ValueError) as e:
            raise HTTPException(400, str(e)[:300])
        block = out.get("feedback") or {}
        audit.write("feedback_recorded", caller=who.name, client=who.client, request_id=request.state.request_id,
                    regulation_id=body.regulation_id, applied=len(block.get("applied") or []),
                    rejected=len(block.get("rejected") or []), stored_ids=block.get("stored_ids"),
                    comments_flagged=sum(1 for a in block.get("applied") or [] if a.get("comment_flagged")))
        return out

    def _storage():
        storage = uc15.open_storage()
        if storage is None:
            raise HTTPException(503, "the review queue needs storage on (corrections are only stored then)")
        storage.ready()
        return storage

    @app.get("/v1/feedback")
    def feedback_queue(status: Literal["received", "accepted", "rejected"] = "received",
                       regulation_id: Optional[int] = None, who: Caller = Depends(role("reviewer"))):
        return {"status": status, "feedback": _storage().feedback_queue(status, regulation_id)}

    @app.post("/v1/feedback/{feedback_id}/review")
    def review(feedback_id: int, body: ReviewRequest, request: Request, who: Caller = Depends(role("reviewer"))):
        found = _storage().review_feedback(feedback_id, body.decision, who.name, scope=body.scope)
        if not found:
            raise HTTPException(404, "no such correction")
        audit.write("feedback_reviewed", caller=who.name, request_id=request.state.request_id,
                    feedback_id=feedback_id, decision=body.decision, scope=body.scope)
        return {"feedback_id": feedback_id, "decision": body.decision, "scope": body.scope, "reviewer": who.name}

    # ---------------------------------------------------------------------------------------------------------- #
    @app.post("/v1/admin/pause")
    def pause(request: Request, who: Caller = Depends(role("admin"))):
        store.set_paused(True)
        audit.write("paused", caller=who.name, request_id=request.state.request_id)
        return {"paused": True}

    @app.post("/v1/admin/resume")
    def resume(request: Request, who: Caller = Depends(role("admin"))):
        store.set_paused(False)
        audit.write("resumed", caller=who.name, request_id=request.state.request_id)
        return {"paused": False}

    return app
