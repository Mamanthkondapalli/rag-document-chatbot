"""Scoped support-tool contract; synthetic, not a Salesforce/ServiceNow client."""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter_ns, time_ns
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
    # Trusted host version, strictly monotonic for this tenant/ticket.
    revision: int | None = None


def _stamp(ticket: Ticket) -> tuple[int, str] | None:
    """The host's version plus a fingerprint guards against accidental reuse."""
    if (type(ticket.revision) is not int or not 1 <= ticket.revision <= 2**63 - 1
            or not isinstance(ticket.question, str) or not ticket.question.strip()):
        return None
    try:
        return ticket.revision, sha256(ticket.question.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return None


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
    # Older persisted drafts lack this proof; never infer it from today's ticket.
    ticket_revision: int | None = None
    ticket_fingerprint: str | None = None


@dataclass(frozen=True)
class Approval:
    tenant: str
    reviewer_id: str
    draft_id: str
    # Older SQLite grants omit both fields. They can identify a committed
    # receipt, but cannot authorize a new attachment.
    issued_at_ns: int | None = None
    expires_at_ns: int | None = None


@dataclass(frozen=True)
class Outcome:
    code: str
    draft_id: str | None = None
    approval_id: str | None = None
    # Only populated for prepare() with the opt-in read-retry policy.
    read_attempts: int | None = None


class TransientReadError(Exception):
    """A trusted read-only adapter explicitly classifies a retryable failure.

    Do not use for permission failures, arbitrary exceptions, generation, or
    uncertain writes. The workflow never exposes this exception's message.
    """


class _ReadStopped(Exception):
    pass


class _MemoryStore:
    def __init__(self):
        self._ticket_versions = {}
        self._drafts = {}
        self._approvals = {}
        self._revoked = set()
        self._receipts = {}
        self._attached = set()
        self._lock = Lock()

    @contextmanager
    def transaction(self):
        with self._lock:
            yield self

    def get_ticket_stamp(self, tenant, ticket_id):
        return self._ticket_versions.get((tenant, ticket_id))

    def initialize_ticket_stamp(self, tenant, ticket_id, stamp):
        self._ticket_versions.setdefault((tenant, ticket_id), stamp)

    def set_ticket_stamp(self, tenant, ticket_id, stamp):
        self._ticket_versions[(tenant, ticket_id)] = stamp

    def get_draft(self, id):
        return self._drafts.get(id)

    def put_draft(self, draft):
        self._drafts[draft.draft_id] = draft

    def get_approval(self, id):
        return self._approvals.get(id)

    def put_approval(self, id, approval):
        self._approvals[id] = approval

    def is_revoked(self, approval_id):
        return approval_id in self._revoked

    def revoke_approval(self, approval_id):
        self._revoked.add(approval_id)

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

    def get_ticket_stamp(self, tenant, ticket_id):
        return self.db.execute(
            "SELECT revision,fingerprint FROM ticket_versions WHERE tenant=? AND ticket_id=?",
            (tenant, ticket_id)).fetchone()

    def initialize_ticket_stamp(self, tenant, ticket_id, stamp):
        self.db.execute("INSERT OR IGNORE INTO ticket_versions VALUES (?,?,?,?)",
                        (tenant, ticket_id, *stamp))

    def set_ticket_stamp(self, tenant, ticket_id, stamp):
        self.db.execute("UPDATE ticket_versions SET revision=?, fingerprint=? WHERE tenant=? AND ticket_id=?",
                        (*stamp, tenant, ticket_id))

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

    def is_revoked(self, approval_id):
        return self.db.execute("SELECT 1 FROM revocations WHERE approval_id=?", (approval_id,)).fetchone() is not None

    def revoke_approval(self, approval_id):
        self.db.execute("INSERT OR IGNORE INTO revocations VALUES (?)", (approval_id,))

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
            store.db.execute("""CREATE TABLE IF NOT EXISTS ticket_versions (
                tenant TEXT NOT NULL, ticket_id TEXT NOT NULL, revision INTEGER NOT NULL,
                fingerprint TEXT NOT NULL, PRIMARY KEY(tenant,ticket_id))""")
            store.db.execute("CREATE TABLE IF NOT EXISTS drafts (id TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL)")
            store.db.execute("CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY NOT NULL, payload TEXT NOT NULL)")
            store.db.execute("""CREATE TABLE IF NOT EXISTS revocations (
                approval_id TEXT PRIMARY KEY NOT NULL REFERENCES approvals(id))""")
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


# These are fixed workflow state codes, never adapter text or external labels.
_ACTION_OUTCOMES = frozenset({
    "already_attached", "approval_expired", "approval_outcome_unknown",
    "approval_required", "approval_revoked", "approval_unavailable", "approved",
    "attached", "connector_unavailable", "draft_ready", "grounding_abstained",
    "idempotency_conflict", "invalid_tool_call", "not_authorized", "query_unavailable",
    "read_retry_exhausted", "replayed", "ticket_revision_changed",
    "ticket_revision_outcome_unknown", "ticket_revision_unavailable",
    "ticket_revision_updated", "write_outcome_unknown",
})


def _safe_trace_time(clock):
    try:
        value = clock()
    except Exception:
        return None
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


def _observe_action(method):
    """Emit after the action returns/raises, outside its storage transaction."""
    @wraps(method)
    def observed(self, *args, **kwargs):
        sink = self._trace_sink
        if sink is None:
            return method(self, *args, **kwargs)
        started = _safe_trace_time(self._trace_clock_ns)
        outcome, attempts = "operation_error", None
        try:
            result = method(self, *args, **kwargs)
            if (isinstance(result, Outcome) and type(result.code) is str and
                    result.code in _ACTION_OUTCOMES):
                outcome = result.code
                if type(result.read_attempts) is int and 0 <= result.read_attempts <= 3:
                    attempts = result.read_attempts
            elif method.__name__ == "review_draft":
                outcome = "reviewed" if isinstance(result, Draft) else "not_authorized"
            return result
        finally:
            # No arguments, persisted identifiers, exception detail or raw content.
            # Trace failures must never replace an actual result or exception.
            try:
                ended = _safe_trace_time(self._trace_clock_ns)
                elapsed = (round((ended - started) / 1_000_000, 3)
                           if started is not None and ended is not None and ended >= started
                           else None)
                sink({"event": "support.action.v1", "action": method.__name__,
                      "outcome": outcome, "read_attempts": attempts, "elapsed_ms": elapsed})
            except Exception:
                pass
    return observed


class SupportWorkflow:
    """Synthetic scoped read, grounded draft, explicit approval, guarded write.

    Default state lives in memory. A trusted local file path opts into SQLite.
    In either mode the caller supplies trusted identity context.
    """

    def __init__(self, tickets: list[Ticket], chain_for: Callable[[Ticket], GroundedChain],
                 *, db_path: str | Path | None = None,
                 approval_ttl_seconds: int = 300, clock_ns: Callable[[], int] = time_ns,
                 max_read_attempts: int = 1,
                 trace_sink: Callable[[dict], None] | None = None,
                 trace_clock_ns: Callable[[], int] = perf_counter_ns):
        if type(max_read_attempts) is not int or not 1 <= max_read_attempts <= 3:
            raise ValueError("Read attempts must be an integer from 1 to 3")
        self._max_read_attempts = max_read_attempts
        self._trace_sink = trace_sink
        self._trace_clock_ns = trace_clock_ns
        if type(approval_ttl_seconds) is not int or not 1 <= approval_ttl_seconds <= 86400:
            raise ValueError("Approval TTL must be an integer from 1 to 86400 seconds")
        self._approval_ttl_ns = approval_ttl_seconds * 1_000_000_000
        self._clock_ns = clock_ns
        self._tickets = {(t.tenant, t.ticket_id): t for t in tickets}
        if len(self._tickets) != len(tickets):
            raise ValueError("Duplicate tenant/ticket in trusted catalog")
        self._chain_for = chain_for
        self._store = _MemoryStore() if db_path is None else _SQLiteStore(db_path)
        with self._store.transaction() as store:
            for ticket in tickets:
                stamp = _stamp(ticket)
                if stamp is not None:
                    # A stale/restarted worker must never roll back current state.
                    store.initialize_ticket_stamp(ticket.tenant, ticket.ticket_id, stamp)

    @_observe_action
    def advance_ticket(self, ticket: Ticket, *, expected_revision: int) -> Outcome:
        """Trusted host transition, not a tool endpoint or a remote CRM update.

        Compare-and-set and attachment share the same local transaction. A
        repeated identical target state is safe; a different or older state
        cannot overwrite it. Other workers must refresh their trusted ticket snapshot.
        """
        key = (ticket.tenant, ticket.ticket_id)
        if key not in self._tickets:
            return Outcome("not_authorized")
        stamp = _stamp(ticket)
        if (stamp is None or type(expected_revision) is not int
                or not 1 <= expected_revision < stamp[0]):
            return Outcome("ticket_revision_unavailable")
        try:
            with self._store.transaction() as store:
                current = store.get_ticket_stamp(*key)
                if current != stamp:
                    if current is None:
                        return Outcome("ticket_revision_unavailable")
                    if current[0] != expected_revision:
                        return Outcome("ticket_revision_changed")
                    store.set_ticket_stamp(*key, stamp)
        except sqlite3.Error:
            return Outcome("ticket_revision_outcome_unknown")
        # Do not update the local question until the durable transition commits.
        # A stale local snapshot can only cause a safe refusal, not authorize a write.
        self._tickets[key] = ticket
        return Outcome("ticket_revision_updated")

    def _revision_status(self, store, draft: Draft) -> str | None:
        if (type(draft.ticket_revision) is not int or draft.ticket_revision < 1
                or not isinstance(draft.ticket_fingerprint, str)
                or len(draft.ticket_fingerprint) != 64):
            return "ticket_revision_unavailable"
        current = store.get_ticket_stamp(draft.tenant, draft.ticket_id)
        if current is None:
            return "ticket_revision_unavailable"
        if current != (draft.ticket_revision, draft.ticket_fingerprint):
            return "ticket_revision_changed"
        ticket = self._tickets.get((draft.tenant, draft.ticket_id))
        local = None if ticket is None else _stamp(ticket)
        if local is None:
            return "ticket_revision_unavailable"
        if local != current:
            return "ticket_revision_changed"
        return None

    @property
    def write_count(self) -> int:
        with self._store.transaction() as store:
            return store.count()

    @_observe_action
    def prepare(self, actor: Actor, ticket_id: str) -> Outcome:
        attempts = 0
        retry_enabled = self._max_read_attempts > 1
        def outcome(code, *, draft_id=None):
            return Outcome(code, draft_id=draft_id,
                           read_attempts=attempts if retry_enabled else None)

        if "support:read" not in actor.scopes:
            return outcome("not_authorized")
        # Tenant comes from trusted context. No lookup of another tenant's ticket.
        ticket = self._tickets.get((actor.tenant, ticket_id))
        if ticket is None:
            return outcome("not_authorized")
        stamp = _stamp(ticket)
        if stamp is None:
            return outcome("ticket_revision_unavailable")
        with self._store.transaction() as store:
            if store.get_ticket_stamp(ticket.tenant, ticket.ticket_id) != stamp:
                return outcome("ticket_revision_changed")

        stop_code = "query_unavailable"

        def check_read_context():
            nonlocal stop_code
            # The actor is a trusted immutable snapshot, not a live identity
            # service. Recheck its scope and the current local ticket version;
            # do not hold a storage lock across a provider call.
            if "support:read" not in actor.scopes:
                stop_code = "not_authorized"
                raise _ReadStopped()
            local = self._tickets.get((actor.tenant, ticket_id))
            with self._store.transaction() as store:
                if (local is None or _stamp(local) != stamp or
                        store.get_ticket_stamp(ticket.tenant, ticket.ticket_id) != stamp):
                    stop_code = "ticket_revision_changed"
                    raise _ReadStopped()

        def retrieve(question):
            nonlocal attempts, stop_code
            while attempts < self._max_read_attempts:
                check_read_context()
                attempts += 1
                try:
                    # Consume the complete read before returning evidence.
                    # A failed iterator cannot leave partial hits in the query.
                    docs = list(chain.retrieve(question))
                except TransientReadError:
                    # Revision denial wins even when the final attempt failed.
                    check_read_context()
                    if attempts == self._max_read_attempts:
                        stop_code = "read_retry_exhausted"
                        raise _ReadStopped() from None
                    continue
                check_read_context()
                return docs

        try:
            chain = self._chain_for(ticket)
            # Retry only the read adapter, not construction, generation,
            # validation, approval, or any write/reconciliation path.
            guarded = GroundedChain(retrieve=retrieve, generate=chain.generate) if retry_enabled else chain
            result = query(guarded, ticket.question)
        except _ReadStopped:
            return outcome(stop_code)
        except Exception:
            return outcome("query_unavailable")
        if result["abstained"]:
            return outcome("grounding_abstained")
        draft = Draft(uuid4().hex, actor.tenant, actor.actor_id, ticket_id, result["answer"],
                      tuple(Evidence(**citation) for citation in result["citations"]), *stamp)
        with self._store.transaction() as store:
            revision_status = self._revision_status(store, draft)
            if revision_status is not None:
                return outcome(revision_status)
            store.put_draft(draft)
        return outcome("draft_ready", draft_id=draft.draft_id)

    @_observe_action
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

    def _now(self) -> int | None:
        try:
            value = self._clock_ns()
        except Exception:
            return None
        return value if type(value) is int and value >= 0 else None

    @_observe_action
    def approve(self, approver: Actor, draft_id: str) -> Outcome:
        if not {"support:read", "support:approve"} <= approver.scopes:
            return Outcome("not_authorized")
        with self._store.transaction() as store:
            draft = store.get_draft(draft_id)
            if (draft is None or draft.tenant != approver.tenant or draft.actor_id == approver.actor_id or
                    (approver.tenant, draft.ticket_id) not in self._tickets):
                return Outcome("not_authorized")
            revision_status = self._revision_status(store, draft)
            if revision_status is not None:
                return Outcome(revision_status)
            now = self._now()
            if now is None:
                return Outcome("approval_unavailable")
            approval_id = uuid4().hex
            store.put_approval(approval_id, Approval(approver.tenant, approver.actor_id, draft_id,
                                                      now, now + self._approval_ttl_ns))
            return Outcome("approved", approval_id=approval_id)

    @_observe_action
    def revoke(self, approver: Actor, approval_id: str) -> Outcome:
        """Trusted reviewer action; revokes only that grant, never an attachment."""
        if not {"support:read", "support:approve"} <= approver.scopes:
            return Outcome("not_authorized")
        try:
            with self._store.transaction() as store:
                approval = store.get_approval(approval_id)
                if (approval is None or approval.tenant != approver.tenant or
                        approval.reviewer_id != approver.actor_id):
                    return Outcome("not_authorized")
                draft = store.get_draft(approval.draft_id)
                if (draft is None or draft.tenant != approver.tenant or
                        draft.actor_id == approver.actor_id or
                        (approver.tenant, draft.ticket_id) not in self._tickets):
                    return Outcome("not_authorized")
                store.revoke_approval(approval_id)
        except sqlite3.Error:
            # Safe to retry the same reviewer action. Never claim it succeeded.
            return Outcome("approval_outcome_unknown")
        return Outcome("approval_revoked")

    @_observe_action
    def execute(self, actor: Actor, raw_call: dict, *, fail_before_write: bool = False,
                fail_before_commit: bool = False, fail_after_commit: bool = False) -> Outcome:
        """Recheck scope and grant binding before every write or replay.

        Ticket revision and grant expiry/revocation are checked inside the
        transaction before a first attachment; they do not hide an exact
        committed receipt.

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
                # Receipt reconciliation is read-only. Revision and grant lifecycle
                # prevent first writes, not discovery of an already committed receipt.
                revision_status = self._revision_status(store, draft)
                if revision_status is not None:
                    return Outcome(revision_status)
                if store.is_revoked(call.approval_id):
                    return Outcome("approval_revoked")
                if (type(approval.issued_at_ns) is not int or type(approval.expires_at_ns) is not int or
                        not 0 <= approval.issued_at_ns < approval.expires_at_ns <=
                        approval.issued_at_ns + 86400 * 1_000_000_000):
                    return Outcome("approval_required")
                now = self._now()  # evaluate only after obtaining the write lock
                if now is None or now < approval.issued_at_ns:
                    return Outcome("approval_unavailable")
                if now >= approval.expires_at_ns:
                    return Outcome("approval_expired")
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
