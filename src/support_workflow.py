"""Scoped support-tool contract; synthetic, not a Salesforce/ServiceNow client."""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Annotated, Callable, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from .retriever import GroundedChain, query

Identifier = Annotated[str, StringConstraints(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]


class AttachDraftCall(BaseModel):
    """Untrusted tool arguments cannot supply a role, tenant or approver identity."""

    model_config = ConfigDict(extra="forbid", strict=True)
    tool: Literal["attach_draft"]
    ticket_id: Identifier
    draft_id: Identifier
    approval_id: Identifier
    idempotency_key: Identifier


@dataclass(frozen=True)
class Actor:
    # Host-provided identity/scopes, never derived from an LLM or request JSON.
    tenant: str
    actor_id: str
    scopes: frozenset[str]


@dataclass(frozen=True)
class Ticket:
    tenant: str
    ticket_id: str
    question: str


@dataclass(frozen=True)
class Evidence:
    id: str
    source: str
    quote: str


@dataclass(frozen=True)
class Draft:
    draft_id: str
    tenant: str
    actor_id: str
    ticket_id: str
    answer: str
    citations: tuple[Evidence, ...]


@dataclass(frozen=True)
class Approval:
    tenant: str
    reviewer_id: str
    draft_id: str


@dataclass(frozen=True)
class Outcome:
    code: str
    draft_id: str | None = None
    approval_id: str | None = None


class _MemoryStore:
    def __init__(self):
        self._drafts = {}
        self._approvals = {}
        self._receipts = {}
        self._attached = set()
        self._lock = Lock()

    @contextmanager
    def transaction(self):
        with self._lock:
            yield self

    def get_draft(self, id):
        return self._drafts.get(id)

    def put_draft(self, draft):
        self._drafts[draft.draft_id] = draft

    def get_approval(self, id):
        return self._approvals.get(id)

    def put_approval(self, id, approval):
        self._approvals[id] = approval

    def get_receipt(self, key):
        return self._receipts.get(key)

    def is_attached(self, draft_id):
        return draft_id in self._attached

    def record_attachment(self, key, fingerprint):
        self._attached.add(fingerprint[1])
        self._receipts[key] = fingerprint

    def count(self):
        return len(self._attached)


class _SQLiteTransaction:
    """One local transaction; the attachment row IS the mock write and its receipt."""

    def __init__(self, connection):
        self.db = connection

    def get_draft(self, id):
        row = self.db.execute("SELECT payload FROM drafts WHERE id=?", (id,)).fetchone()
        if row is None:
            return None
        payload = json.loads(row[0])
        payload["citations"] = tuple(Evidence(**item) for item in payload["citations"])
        return Draft(**payload)

    def put_draft(self, draft):
        self.db.execute("INSERT INTO drafts VALUES (?,?)", (draft.draft_id, json.dumps(asdict(draft))))

    def get_approval(self, id):
        row = self.db.execute("SELECT payload FROM approvals WHERE id=?", (id,)).fetchone()
        return None if row is None else Approval(**json.loads(row[0]))

    def put_approval(self, id, approval):
        self.db.execute("INSERT INTO approvals VALUES (?,?)", (id, json.dumps(asdict(approval))))

    def get_receipt(self, key):
        return self.db.execute(
            "SELECT ticket_id,draft_id,approval_id FROM attachments "
            "WHERE tenant=? AND actor_id=? AND idem_key=?", key).fetchone()

    def is_attached(self, draft_id):
        return self.db.execute("SELECT 1 FROM attachments WHERE draft_id=?", (draft_id,)).fetchone() is not None

    def record_attachment(self, key, fingerprint):
        self.db.execute("INSERT INTO attachments VALUES (?,?,?,?,?,?)", (*key, *fingerprint))

    def count(self):
        return self.db.execute("SELECT count(*) FROM attachments").fetchone()[0]


class _SQLiteStore:
    def __init__(self, path):
        self.path = Path(path)
        if str(self.path) == ":memory:":
            raise ValueError("Use a filesystem database for durable simulation")
        with self.transaction() as store:
            store.db.execute("CREATE TABLE IF NOT EXISTS drafts (id TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL)")
            store.db.execute("CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL)")
            store.db.execute("""CREATE TABLE IF NOT EXISTS attachments (
                tenant TEXT NOT NULL, actor_id TEXT NOT NULL, idem_key TEXT NOT NULL,
                ticket_id TEXT NOT NULL, draft_id TEXT NOT NULL UNIQUE REFERENCES drafts(id),
                approval_id TEXT NOT NULL REFERENCES approvals(id),
                PRIMARY KEY(tenant,actor_id,idem_key))""")

    @contextmanager
    def transaction(self):
        connection = sqlite3.connect(self.path, timeout=2, isolation_level=None)
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("BEGIN IMMEDIATE")
            yield _SQLiteTransaction(connection)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()


class _SimulatedRollback(Exception):
    pass


class SupportWorkflow:
    """Synthetic scoped read, grounded draft, explicit approval, guarded write.

    Default state lives in memory. A trusted local file path opts into SQLite.
    In either mode the caller supplies trusted identity context.
    """

    def __init__(self, tickets: list[Ticket], chain_for: Callable[[Ticket], GroundedChain],
                 *, db_path: str | Path | None = None):
        self._tickets = {(t.tenant, t.ticket_id): t for t in tickets}
        self._chain_for = chain_for
        self._store = _MemoryStore() if db_path is None else _SQLiteStore(db_path)

    @property
    def write_count(self) -> int:
        with self._store.transaction() as store:
            return store.count()

    def prepare(self, actor: Actor, ticket_id: str) -> Outcome:
        if "support:read" not in actor.scopes:
            return Outcome("not_authorized")
        # Tenant comes from trusted context. No lookup of another tenant's ticket.
        ticket = self._tickets.get((actor.tenant, ticket_id))
        if ticket is None:
            return Outcome("not_authorized")
        try:
            result = query(self._chain_for(ticket), ticket.question)
        except Exception:
            return Outcome("query_unavailable")
        if result["abstained"]:
            return Outcome("grounding_abstained")
        draft = Draft(uuid4().hex, actor.tenant, actor.actor_id, ticket_id, result["answer"],
                      tuple(Evidence(**citation) for citation in result["citations"]))
        with self._store.transaction() as store:
            store.put_draft(draft)
        return Outcome("draft_ready", draft_id=draft.draft_id)

    def review_draft(self, actor: Actor, draft_id: str) -> Draft | None:
        """Show the immutable answer and evidence to its requester or scoped reviewer."""
        if "support:read" not in actor.scopes:
            return None
        with self._store.transaction() as store:
            draft = store.get_draft(draft_id)
            if (draft is None or draft.tenant != actor.tenant or
                    (actor.tenant, draft.ticket_id) not in self._tickets):
                return None
            if draft.actor_id != actor.actor_id and "support:approve" not in actor.scopes:
                return None
            return draft

    def approve(self, approver: Actor, draft_id: str) -> Outcome:
        if not {"support:read", "support:approve"} <= approver.scopes:
            return Outcome("not_authorized")
        with self._store.transaction() as store:
            draft = store.get_draft(draft_id)
            if (draft is None or draft.tenant != approver.tenant or draft.actor_id == approver.actor_id or
                    (approver.tenant, draft.ticket_id) not in self._tickets):
                return Outcome("not_authorized")
            approval_id = uuid4().hex
            store.put_approval(approval_id, Approval(approver.tenant, approver.actor_id, draft_id))
            return Outcome("approved", approval_id=approval_id)

    def execute(self, actor: Actor, raw_call: dict, *, fail_before_write: bool = False,
                fail_before_commit: bool = False, fail_after_commit: bool = False) -> Outcome:
        """Recheck scope/approval before every write or replay.

        Trusted fault flags simulate a failure before write, rollback after insert,
        or loss of the acknowledgement after commit. The last two require SQLite.
        Retry an unknown outcome using exactly the same call and idempotency key.
        """
        if (fail_before_commit or fail_after_commit) and not isinstance(self._store, _SQLiteStore):
            raise ValueError("Commit fault simulation requires SQLite")
        if not isinstance(raw_call, dict):
            return Outcome("invalid_tool_call")
        try:
            call = AttachDraftCall.model_validate(raw_call)
        except ValidationError:
            return Outcome("invalid_tool_call")
        if (not {"support:read", "support:write"} <= actor.scopes or
                (actor.tenant, call.ticket_id) not in self._tickets):
            return Outcome("not_authorized")
        try:
            with self._store.transaction() as store:
                draft = store.get_draft(call.draft_id)
                if (draft is None or draft.tenant != actor.tenant or
                        draft.actor_id != actor.actor_id or draft.ticket_id != call.ticket_id):
                    return Outcome("not_authorized")
                approval = store.get_approval(call.approval_id)
                if (approval is None or approval.draft_id != draft.draft_id or
                        approval.tenant != actor.tenant or approval.reviewer_id == actor.actor_id):
                    return Outcome("approval_required")
                key = (actor.tenant, actor.actor_id, call.idempotency_key)
                fingerprint = (call.ticket_id, call.draft_id, call.approval_id)
                previous = store.get_receipt(key)
                if previous is not None:
                    return Outcome("replayed" if previous == fingerprint else "idempotency_conflict")
                if store.is_attached(draft.draft_id):
                    return Outcome("already_attached")
                if fail_before_write:
                    return Outcome("connector_unavailable")
                store.record_attachment(key, fingerprint)
                if fail_before_commit:
                    raise _SimulatedRollback()
        except _SimulatedRollback:
            return Outcome("connector_unavailable")
        except sqlite3.Error:
            # A failed storage operation must never produce a success or suggest a
            # new idempotency key. The original call is safe to retry.
            return Outcome("write_outcome_unknown")
        return Outcome("write_outcome_unknown" if fail_after_commit else "attached")
