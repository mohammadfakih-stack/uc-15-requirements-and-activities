"""Runs analysis jobs on a small thread pool, with the per-call checks the service needs: the kill switch, cancel,
the per-job and daily cost caps, and the client-document rule (local models only). Each check runs before the call,
so nothing is sent for a call it stops (llm_client.RunStopped). Each call's usage goes to the job file and the
audit log."""
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional
from urllib.parse import urlparse

from processor.llm_client import RunStopped

from api.audit import AuditLog
from api.jobs import JobStore
from api.keys import Caller

log = logging.getLogger("uc15.api")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local(base_url: str) -> bool:
    return (urlparse(base_url).hostname or "").lower() in LOCAL_HOSTS


class Runner:
    def __init__(self, store: JobStore, audit: AuditLog, settings: dict):
        self.store, self.audit, self.settings = store, audit, settings
        self.pool = ThreadPoolExecutor(max_workers=int(settings["max_jobs"]), thread_name_prefix="uc15-job")
        self._regulations = set()
        self._lock = threading.Lock()

    def submit(self, job_id: str, caller: Caller, request_id: str, work: Callable[[dict], dict],
               regulation_id: Optional[int], client_document: bool) -> None:
        self.pool.submit(self._run, job_id, caller, request_id, work, regulation_id, client_document)

    def _hooks(self, job_id: str, caller: Caller, request_id: str, client_document: bool) -> dict:
        s, store = self.settings, self.store

        def before_call(client) -> None:
            if store.paused():
                raise RunStopped("paused: the service's kill switch is on")
            if store.cancel_requested(job_id):
                raise RunStopped("cancelled")
            if client_document and not is_local(client.provider.base_url):
                raise RunStopped(f"client document: model {client.entry.name!r} is not a local model; client "
                                 f"documents go to local models only")
            if store.job_cost(job_id) >= s["cost_cap_per_job_usd"]:
                raise RunStopped(f"cost cap per job reached (${s['cost_cap_per_job_usd']})")
            if store.daily_cost(caller.name) >= s["daily_cap_per_key_usd"]:
                raise RunStopped(f"daily cost cap for this key reached (${s['daily_cap_per_key_usd']})")

        def on_usage(u: dict) -> None:
            cost = float(u.get("cost") or 0)
            store.add_call(job_id, caller.name, cost)
            self.audit.write("model_call", job_id=job_id, caller=caller.name, person=caller.user, request_id=request_id,
                             model=u.get("model_name") or u.get("model"), host=u.get("provider_name"),
                             upstream=u.get("provider"), prompt_tokens=u.get("prompt_tokens"),
                             completion_tokens=u.get("completion_tokens"), cost_usd=cost,
                             finish_reason=u.get("finish_reason"), input_sha256=u.get("input_sha256"),
                             output_sha256=u.get("output_sha256"))

        def on_progress(step: str, done: int, total: int) -> None:
            store.set_progress(job_id, step, done, total)

        return {"before_call": before_call, "on_usage": on_usage, "on_progress": on_progress, "job_id": job_id}

    def _run(self, job_id, caller, request_id, work, regulation_id, client_document) -> None:
        tag = f"[caller={caller.name}{'/' + caller.user if caller.user else ''} request={request_id} job={job_id}]"
        if regulation_id is not None:
            with self._lock:
                if regulation_id in self._regulations:          # the API refuses this first; a guard for races
                    self.store.finish(job_id, "failed", error="regulation already being analysed")
                    return
                self._regulations.add(regulation_id)
        try:
            if not self.store.start(job_id):
                log.info("%s cancelled before it started", tag)
                return
            log.info("%s started", tag)
            try:
                result = work(self._hooks(job_id, caller, request_id, client_document))
            except RunStopped as e:
                state = "cancelled" if str(e) == "cancelled" else "stopped"
                self.store.finish(job_id, state, error=str(e)[:300])
                self.audit.write("job_finished", job_id=job_id, caller=caller.name, person=caller.user,
                                 request_id=request_id,
                                 state=state, reason=str(e)[:300], cost_usd=self.store.job_cost(job_id))
                log.info("%s %s: %s", tag, state, e)
                return
            except Exception as e:                              # the caller sees the type and a short message
                log.exception("%s failed", tag)
                message = f"{type(e).__name__}: {str(e)[:200]}"
                self.store.finish(job_id, "failed", error=message)
                self.audit.write("job_finished", job_id=job_id, caller=caller.name, person=caller.user,
                                 request_id=request_id,
                                 state="failed", reason=type(e).__name__, cost_usd=self.store.job_cost(job_id))
                return
            self.store.finish(job_id, "done", status=result.get("status"), result=result)
            self.audit.write("job_finished", job_id=job_id, caller=caller.name, person=caller.user,
                             request_id=request_id,
                             state="done", status=result.get("status"),
                             requirements=len(result.get("requirements") or []),
                             activities=len(result.get("activities") or []),
                             failed=len(result.get("failed") or []), cost_usd=self.store.job_cost(job_id))
            log.info("%s done (%s)", tag, result.get("status"))
        finally:
            if regulation_id is not None:
                with self._lock:
                    self._regulations.discard(regulation_id)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
