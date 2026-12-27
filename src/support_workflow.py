"""In-memory support-tool contract; synthetic, not a Salesforce/ServiceNow client."""

from dataclasses import dataclass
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


class SupportWorkflow:
    """A synthetic scoped read, grounded draft, explicit approval, guarded write.

    All state lives in one process. The caller supplies trusted identity context.
    Drafts are immutable, so an issued approval binds the exact stored answer.
    """

    def __init__(self, tickets: list[Ticket], chain_for: Callable[[Ticket], GroundedChain]):
        self._tickets = {(t.tenant, t.ticket_id): t for t in tickets}
        self._chain_for = chain_for
        self._drafts: dict[str, Draft] = {}
        self._approvals: dict[str, Approval] = {}
        self._receipts: dict[tuple[str, str, str], tuple[str, str, str]] = {}
        self._attached: dict[str, Draft] = {}
        self._lock = Lock()

    @property
    def write_count(self) -> int:
        with self._lock:
            return len(self._attached)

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
        with self._lock:
            self._drafts[draft.draft_id] = draft
        return Outcome("draft_ready", draft_id=draft.draft_id)

    def review_draft(self, actor: Actor, draft_id: str) -> Draft | None:
        """Show the immutable answer and evidence to its requester or scoped reviewer."""
        if "support:read" not in actor.scopes:
            return None
        with self._lock:
            draft = self._drafts.get(draft_id)
            if draft is None or draft.tenant != actor.tenant:
                return None
            if draft.actor_id != actor.actor_id and "support:approve" not in actor.scopes:
                return None
            return draft

    def approve(self, approver: Actor, draft_id: str) -> Outcome:
        if not {"support:read", "support:approve"} <= approver.scopes:
            return Outcome("not_authorized")
        with self._lock:
            draft = self._drafts.get(draft_id)
            if draft is None or draft.tenant != approver.tenant or draft.actor_id == approver.actor_id:
                return Outcome("not_authorized")
            approval_id = uuid4().hex
            self._approvals[approval_id] = Approval(approver.tenant, approver.actor_id, draft_id)
            return Outcome("approved", approval_id=approval_id)

    def execute(self, actor: Actor, raw_call: dict, *, fail_before_write: bool = False) -> Outcome:
        """Reject invalid calls or scope/approval violations before any mutation.

        A trusted failure switch simulates a connector error before the write.
        Scope is checked on every invocation, including a replay.
        """
        if not isinstance(raw_call, dict):
            return Outcome("invalid_tool_call")
        try:
            call = AttachDraftCall.model_validate(raw_call)
        except ValidationError:
            return Outcome("invalid_tool_call")
        if not {"support:read", "support:write"} <= actor.scopes:
            return Outcome("not_authorized")
        with self._lock:
            draft = self._drafts.get(call.draft_id)
            if (draft is None or draft.tenant != actor.tenant or
                    draft.actor_id != actor.actor_id or draft.ticket_id != call.ticket_id):
                return Outcome("not_authorized")
            approval = self._approvals.get(call.approval_id)
            if (approval is None or approval.draft_id != draft.draft_id or
                    approval.tenant != actor.tenant or approval.reviewer_id == actor.actor_id):
                return Outcome("approval_required")
            key = (actor.tenant, actor.actor_id, call.idempotency_key)
            fingerprint = (call.ticket_id, call.draft_id, call.approval_id)
            previous = self._receipts.get(key)
            if previous is not None:
                return Outcome("replayed" if previous == fingerprint else "idempotency_conflict")
            if draft.draft_id in self._attached:
                return Outcome("already_attached")
            if fail_before_write:
                return Outcome("connector_unavailable")
            # Both in-memory state changes are protected by the same lock.
            self._attached[draft.draft_id] = draft
            self._receipts[key] = fingerprint
            return Outcome("attached")
