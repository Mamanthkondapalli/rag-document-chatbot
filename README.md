# RAG Document Chatbot

Retrieval-Augmented Generation (RAG) pipeline that lets you chat with your own PDF/text documents. Uses local sentence-transformer embeddings (no API cost for retrieval) and GPT-4o-mini for generation.

## Architecture

```
Documents (PDF/TXT)
      ↓
  PyPDF + LangChain loaders (stable document IDs)
      ↓
  RecursiveCharacterTextSplitter (512 characters, 64 overlap)
      ↓
  HuggingFace all-MiniLM-L6-v2 embeddings
      ↓
  ChromaDB vector store (persistent, stable chunk IDs)
      ↓
  MMR retrieval (top-5, diversity-optimized)
      ↓
  GPT-4o-mini generation (evidence IDs + verbatim quotes)
      ↓
  Citation validation / abstention
      ↓
  FastAPI REST endpoint / CLI
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env          # add your OPENAI_API_KEY
mkdir docs && cp your_files.pdf docs/
```

## Usage

**Ingest documents:**
```bash
python src/ingest.py
```

**CLI chat:**
```bash
python src/retriever.py
```

**REST API:**
```bash
uvicorn src.api:app --reload
# POST /ask  {"question": "What does the document say about X?"}
```

## Repeatable ingestion and stable evaluation IDs

Every nonempty source gets a deterministic `document_id` derived from its path
relative to the docs root (POSIX separators). All chunks and PDF pages from that
source share the ID; files with the same basename in separate directories do
not. The ID survives content edits and relocation of the corpus root, but a
rename changes the ID. The API/CLI still expose the `source` field; for new
indexes it is the stable root-relative path (e.g. `policies/export.txt`).

Chunks get deterministic IDs from the document ID, page, chunk position and
text. Reingesting identical input does not duplicate or re-embed chunks.
When a present source changes, ingestion first upserts new/changed chunks and
then removes obsolete managed chunks belonging to that source. A loader failure
or an entirely blank source fails before vectorstore writes. Empty PDF pages
are ignored. Hidden files and symlinks are not ingested.

Limitations and safe migration:

- One Chroma collection is one logical corpus. Removed/renamed files are not
  silently purged; start a fresh index to remove their previous chunks.
- Existing random-ID/pre-upgrade records are not modified automatically.
  Choose a new `CHROMA_PATH` in `.env` and reingest from the original source files.
- Use a new index when changing embedding models/configurations. Stable IDs
  are corpus identities, not access controls or a privacy/anonymization guarantee.
- Reindexing is a local, single-writer workflow, not an atomic transaction.
  A failed write may leave partially updated chunks; retry from the same
  source corpus. Pause concurrent query/ingestion work if consistency matters.

Reproduce with actual PDF/TXT loaders, splitting, persistence, and MMR retrieval
using tiny deterministic local test embeddings instead of a downloaded model:

```bash
pip install langchain==0.2.13 langchain-community==0.2.12 langchain-core==0.2.30 \
  chromadb==0.5.3 pypdf==4.3.1 numpy==1.26.4 posthog==5.4.0 python-dotenv==1.0.1
ANONYMIZED_TELEMETRY=False python -m unittest discover -s tests -p 'test_ingestion.py' -v
```

The integration tests exercise duplicate basenames, relocated roots, PDF page
identity, unchanged and edited reingestion, loader/upsert failures, old-index
refusal, and export of a document ID through the actual Chroma retrieval path.
Synthetic embeddings and a scripted response validate the indexing/citation
contract, not actual embedding quality, live GPT answers, or authorization.

## Evidence-first response contract

The retrieval adapter assigns temporary IDs (`S1`, `S2`, …) to nonempty
retrieved passages. Generation receives the question and passage text as
data, then returns an answer and exact quotes keyed by those IDs. The server
validates every quote against its cited retrieved passage. It fails closed
on missing, malformed, unknown or mismatched evidence and avoids a generation
call entirely when no passages are returned.

The existing `answer` and `sources` response fields are preserved; sources now
list only validated citations. The API also returns `citations` and `abstained`.
Example (synthetic fixture):

```json
{
  "answer": "CSV is supported.",
  "sources": ["exports.txt"],
  "citations": [
    {"id": "S1", "source": "exports.txt", "quote": "CSV files"}
  ],
  "abstained": false
}
```

A missing/invalid citation returns a consistent abstention with empty sources
and citations. Retrieval/provider failures return HTTP 503, not an abstention.

Run the offline contract tests (no API key, index or embedding model needed):

```bash
pip install fastapi==0.111.1 pydantic==2.8.2 httpx==0.27.2 python-dotenv==1.0.1
python -m unittest discover -s tests -v
```

The citation/export suite tests successful evidence matching, nonexistent IDs, fabricated
quotes, empty retrieval, malformed output and HTTP endpoint behavior. The ingestion
tests are skipped in this minimal setup unless their local index dependencies
are installed using the command above. Citation and export tests use
synthetic documents and fake adapters, not actual GPT calls. Exact quotation
matching proves the citation exists in retrieved text, **not** that its meaning
entails the entire answer. This project does not claim production-grade prompt
injection defense or tenant authorization; deploy only after adding appropriate
authentication, isolation and semantic evaluation.

## Opt-in query diagnostics (content-free JSONL)

Set `RAG_TRACE=1` in `.env` or the process environment to emit one JSON event
per processed `/ask` request or CLI query to stderr, without changing the
answer or HTTP response. Tracing is off by default. The evaluation export
intentionally remains untraced and deterministic.

```bash
RAG_TRACE=1 uvicorn src.api:app --reload
# Or: RAG_TRACE=1 python src/retriever.py
# Run the actual query contract on synthetic success and failure adapters (no API key):
python -m src.trace_demo
```

Each `rag.query.v1` event includes an opaque random request ID, an outcome
(`answered`, `abstained`, `error`), and a bounded diagnostic reason. Counts
include retrieved chunks (including blanks), usable evidence chunks, and
unique validated citations (zero on abstention/error). Retrieval, generation,
validation, and total duration are monotonic elapsed milliseconds; skipped
stages are null. Counts can be partial if retrieval fails mid-stream. The
seven synthetic demo cases show:

| Outcome | Diagnostic reason | Operational interpretation |
|---|---|---|
| answered | `validated_citations` | Citation-checked response |
| abstained | `no_evidence` | Nothing usable retrieved; generation skipped |
| abstained | `model_abstained` | Model returned an explicit abstention |
| abstained | `malformed_response` | Invalid or ambiguous model response |
| abstained | `invalid_citation` | Citation rejected; fail closed |
| error | `retrieval_error` | Retrieval/evidence preparation failed |
| error | `generation_error` | Generation failed |

The endpoint also records blank-question `invalid_request` and uninitialized
chain `service_unavailable` preflight errors. Unexpected validation failures
use `validation_error`; other unexpected execution errors use
`unexpected_error`. Requests rejected by FastAPI schema validation (422) do
not reach this query path and are not traced.

The event schema deliberately excludes questions, document text, source paths,
stable document IDs, prompts, answers, quotes, raw model output, and exception
details. An opaque ID distinguishes individual events without hashing sensitive inputs;
it is not returned to clients or propagated across services. Trace sink
ordinary exceptions are best-effort and never replace a response or provider
error, but synchronous stderr writes can add latency and have no timeout.
Counts can still reveal request activity; apply retention and access controls
before collection. These are local query-execution diagnostics, not end-to-end
HTTP latency, provider monitoring, authentication, or a production telemetry
pipeline. Other server/provider logs are outside this schema; the synthetic
demo timings demonstrate instrumentation, not performance.

## Export real query results to the RAG Release Gate (offline)

The evaluation adapter `query_for_release_gate(chain, question)` runs the same
retrieval, generation and citation validation as `query()`. It emits only
stable document IDs in the gate's `ranked` and `citations` schema, not passage
text, file paths, prompts, answers or temporary S IDs. Evaluation chunks must
provide a nonblank `metadata["document_id"]` matching the labeled fixture;
ordinary API/CLI queries do not require this metadata. Repeated chunks from
one document collapse to its first ranking position; all retrieved IDs are
included, even blank or uncited chunks. Missing IDs and provider errors fail
the export rather than counting as abstentions. There is no latency metric
because the demo uses fake adapters.

Reproduce the integration without an API key, embedding model or index:

```bash
pip install python-dotenv==1.0.1
python -m src.export_demo --output-dir /tmp/chatbot-exports
git clone https://github.com/Mamanthkondapalli/rag-release-gate.git
git -C rag-release-gate checkout 84d4955a078141ea7ea64cc300218edc5daf2f55
python rag-release-gate/release_gate.py --k 2 --fixture examples/release-fixture.json \
  --baseline /tmp/chatbot-exports/baseline.json --candidate /tmp/chatbot-exports/baseline.json
python rag-release-gate/release_gate.py --k 2 --fixture examples/release-fixture.json \
  --baseline /tmp/chatbot-exports/baseline.json --candidate /tmp/chatbot-exports/invalid-quote.json
python rag-release-gate/release_gate.py --k 2 --fixture examples/release-fixture.json \
  --baseline /tmp/chatbot-exports/baseline.json --candidate /tmp/chatbot-exports/access-leak.json
```

The first comparison passes. The second intentionally exits 1: invalid quote
validation causes a previously answerable question to abstain, reducing
citation coverage. The third intentionally exits 1: an uncited unauthorized
document below top-2 leaves quality metrics unchanged but violates the
fixture's access policy. These are synthetic support questions and scripted
retrieval/generation, **not** a live model evaluation or real authorization.
To use the adapter with a newly ingested index, independently label evaluation
queries against the corresponding source-level IDs (for example,
`from src.ingest import document_id; document_id("tenant/export.txt")`).
Ingestion now assigns those deterministic IDs to all chunks; use a fresh
index if migrating from an older pre-ID collection. The synthetic fixture above
retains its hand-labeled IDs because it tests the scripted retrieval path.

## Scoped support-tool demo (offline)

This separate synthetic workflow demonstrates how I would put a strict tool
boundary around a RAG-generated support draft. It uses the same
`src.retriever.query` citation validation as the chatbot, with a scripted local
retrieval/generation adapter and a mock ticket store. It does not contact any
enterprise service, embedding model, or LLM API.

```bash
python -m src.support_demo approved-replay
python -m src.support_demo cross-tenant
python -m src.support_demo no-approval
python -m src.support_demo connector-retry
python -m src.support_demo conflict
python -m src.support_demo durable-retry
python -m src.support_demo approval-expiry
python -m src.support_demo approval-revocation
python -m src.support_demo ticket-revision
python -m src.support_demo ticket-revision-replay
python -m src.support_demo read-retry-recovered
python -m src.support_demo read-retry-exhausted
python -m unittest discover -s tests -p "test_support*.py" -v
```

A host-provided actor context scopes the ticket lookup before retrieval. The
requester and a separate, same-tenant reviewer can inspect an immutable draft
and its validated evidence; only the reviewer can issue a grant for that
specific draft, recording reviewer identity and an expiration deadline. A candidate
`attach_draft` tool call has a strict Pydantic schema with no role, tenant, approver or free-form answer field. The write guard checks
current requester read/write scopes, requester identity, tenant, ticket and
approval binding before considering idempotency. A single lock protects the
mock append and receipt: the same key + same call returns a replay; reuse for
a different approved draft is a conflict; a second key cannot attach the same
draft again. A simulated pre-write connector error leaves zero writes and
can be retried. The demo reports only outcome codes and counts.

| Synthetic scenario | Observed outcome | Writes |
|---|---|---:|
| `approved-replay` | attach, replay, reject second key | 1 |
| `cross-tenant` | denied before retrieval (0 retrieval calls) | 0 |
| `no-approval` / `self-approval` | approval required | 0 |
| `revoked-scope` / `invalid-schema` | denied / invalid call | 0 |
| `abstain` / `provider-failure` / `generation-failure` | no draft | 0 |
| `connector-retry` | failure before write, retry, replay | 1 |
| `conflict` | first attach, conflicting key rejected | 1 |

The tests also exercise 64 concurrent identical calls (one in-memory attach,
63 replays), invalid citations, cross-tenant reviewer/write access, immutable
evidence and scope rechecking on replay. The existing chatbot API/CLI and
release export are unchanged; the demo is a separate CLI.

### Bounded read-only retry budget

The support workflow defaults to one retrieval attempt, as before. A trusted
host can opt into a maximum of two or three attempts by passing
`max_read_attempts=2` or `3` at construction. The read-only adapter must
explicitly raise `TransientReadError` to classify a failure as retryable;
timeouts, permission errors and other unclassified exceptions are not retried
automatically. Only retrieval is retried: the chain factory, generation,
citation validation, approval, attachment and receipt reconciliation are
outside the retry loop. The entire read is collected before handing it to
the grounded query, so a partially consumed failing iterator cannot provide
evidence to generation.

The trusted actor's read scope (an immutable identity snapshot) and the
ticket's local and persisted revision/fingerprint are checked before each
attempt and after a success or explicitly transient failure. A changed ticket
stops the work even if the last attempt failed, and the existing transactional
check still prevents storing a draft if the ticket changes during generation.
Checks are local; they do not prove remote permissions or snapshot isolation.
A failed read never grants approval or creates an attachment. All retries are
immediate and bounded in this synthetic demonstration; an actual provider
adapter must separately implement request deadlines, rate-limit/backoff policy
and trusted error classification. No automatic write retry is introduced.

| Synthetic scenario | Support outcomes | Read attempts | Generation calls | Mock writes |
|---|---|---:|---:|---:|
| `read-retry-recovered` | draft_ready, approved, attached | 2 | 1 | 1 |
| `read-retry-exhausted` | read_retry_exhausted | 3 | 0 | 0 |
| `read-retry-terminal` | query_unavailable | 1 | 0 | 0 |
| `read-retry-stale` | ticket_revision_changed | 1 | 0 | 0 |
| `read-retry-generation` | query_unavailable | 2 | 1 | 0 |

Opt-in preparation outcomes carry only the bounded `read_attempts` count
alongside the usual outcome code and (on success) draft ID; the new demo
scenarios print just codes, counts and the synthetic fixture label. Existing
demo output fields are unchanged. No error message, raw provider payload,
ticket ID or question is emitted in those summaries. Regression tests cover
discarding partial iterators, blocking stale retries (including the last
attempt), an exhausted read budget, unclassified failures, failed generation,
and exact authorized write reconciliation without retrieving again.

### Opt-in support action diagnostics

Query traces describe retrieval and generation, but not the decisions made
before a query, reviewer actions, or the mock write boundary. To observe
those decisions without changing the original CLI JSON summary, enable
action-level JSONL on stderr:

```bash
python -m src.support_demo read-retry-recovered --trace
python -m src.support_demo read-retry-stale --trace
python -m src.support_demo durable-retry --trace
python -m src.support_demo cross-tenant --trace
python -m unittest discover -s tests -p "test_support_trace.py" -v
```

A trusted caller may also supply `trace_sink=events.append` (or its own
collector) when constructing `SupportWorkflow`. By default no action
events are emitted. Each `support.action.v1` event has exactly five fields:
`event`, `action`, `outcome`, `read_attempts` and `elapsed_ms`. The action
is one of `prepare`, `review_draft`, `approve`, `revoke`, `execute` or
`advance_ticket`; the outcome is a fixed workflow code (`reviewed` for a
successful draft read and `operation_error` for an unexpected exception).
The retry count is a bounded integer only when the opt-in preparation
retry policy reports it, otherwise null. Elapsed milliseconds cover the
whole action, measured with a monotonic clock independent of the approval
clock; invalid or unavailable timing is null, not a false zero. For
example, a deterministic test with injected timing observes:

```json
{"event":"support.action.v1","action":"prepare","outcome":"draft_ready","read_attempts":2,"elapsed_ms":1.5}
```

| Synthetic diagnostic sequence | What the operator learns | Mock attachments |
|---|---|---:|
| prepare: `not_authorized` | Tenant decision before retrieval | 0 |
| prepare: `draft_ready` (2 reads), review, approve, attach | Transient read recovered; write still needed approval | 1 |
| prepare: `read_retry_exhausted` (3 reads) | Retry budget exhausted; no generation or write | 0 |
| advance_ticket: `ticket_revision_updated`, prepare: `ticket_revision_changed` (1 read) | A stale read was blocked instead of retried | 0 |
| execute: `connector_unavailable`, `write_outcome_unknown`, `not_authorized`, `replayed`, `already_attached` | Rollback, lost acknowledgement and exact replay are distinct | 1 |

The tests exercise default/opt-in behavior, all 21 actual CLI scenarios,
retry counts, denied reads, revision changes, and committed receipt
reconciliation after restart. Events contain no tenant, actor, document,
ticket, draft, approval or idempotency IDs, questions, evidence, answers,
or raw exceptions. A trace is a completed action attempt, **not** a count
of attachments, a persisted audit record or a live service KPI. Nested
actions emit separately in completion order and concurrent calls may
interleave; the schema intentionally does not correlate requests. It has
no external monitoring backend. The caller-provided sink is synchronous,
runs after the action's storage transaction exits, and should be
thread-safe/nonblocking when used concurrently. Ordinary sink or clock
errors are best effort and do not change outcomes, authorization checks,
retry budgets or writes. Real integrations still need data-retention and
access policies, an operationally isolated collector, and actual service
latency/error monitoring.

### Offline support workflow release gate

Run the real 21-scenario local workflow before changing the retrieval, approval
or attachment contract. The gate checks each scenario against an independent,
explicit contract: exact ordered action/outcome/attempt tuples, all five trace
fields and finite timing, retrieval and generation counts (generation only in
the five opt-in retry fixtures), and final mock attachment counts. Changing
the scenario catalog without updating the contract blocks the release.

```bash
python -m src.support_release_gate
python -m src.support_release_gate --simulate-trace-loss durable-retry
python -m unittest discover -s tests -p "test_support_release_gate.py" -v
```

The first command emits deterministic JSON (no variable elapsed times) and
exits **0** for a passing rehearsal. The second deliberately drops one
diagnostic event in the real durable replay and exits **2**: the write still
occurs in its temporary database, but its trace no longer satisfies the
contract. This is a release decision, not a write rollback or a change to
the workflow's best-effort diagnostic behavior. The CI offline job runs the
normal gate after its regression tests.

| Observed passing rehearsal (synthetic) | Count |
|---|---:|
| Scenarios covering the contract | 21 / 21 |
| Completed action events | 92 |
| Retrieval calls | 26 |
| Execute attempts | 35 |
| Attachments verified by the mock store | 9 |
| Execute outcomes reporting `attached` | 6 |
| Unknown write acknowledgement attempts | 3 |
| Authorized replay attempts | 7 |

The report exposes per-scenario, verified counts and fixed reason codes.
The **9** attachment rows come from the mock store (memory or SQLite), not
from counting traces. Unknown acknowledgements and replays are separate
execute outcomes; a replay is not another committed attachment. For example,
the durable-retry scenario reports one actual attachment, one unknown
acknowledgement and one replay, even though no execute outcome says
`attached`. The deliberately incomplete trace reports 20/21 scenarios
passing, a blocked durable-retry row with seven of eight expected events,
and no aggregate verified totals. All received events are counted, but their payloads are retained only up to
expected count plus one, enough to block without collecting a growing log.
Malformed or inconsistent summaries, unexpected action codes, missing/extra
events, invalid or unavailable timing, and execution failures block the gate;
raw payloads and exception messages are never copied into its report.

Use the blocked scenario and reason code to reproduce the failure via
`python -m src.support_demo <scenario> --trace`. Inspect the underlying
fixture/store and diagnose the changed contract rather than changing an
expected value to silence a regression. Intentional contract changes should
update the independent expectation and focused failure test together. Do not
infer a production error budget, latency SLO, unresolved-write rate, CRM
integration result or guaranteed audit completeness from these deterministic
synthetic replays: the action trace is anonymous and not correlated across
requests, and final counts are for the disposable local mock stores only.

### Local durable mock and lost acknowledgement

The default remains the in-memory tool contract. Passing a trusted filesystem
`db_path` to `SupportWorkflow` stores immutable drafts, approvals and mock
attachments in a SQLite database. The attachment row is also its receipt,
with a unique (tenant, requester, key) and unique draft ID. Scope, requester,
ticket availability in the supplied catalog and binding to a reviewer grant
are rechecked before replay; a serialized SQLite transaction protects the
lookup and insert. Do not regenerate or use a new key to resolve an unknown
write result: retry the exact authorized call. A replay means the same local
mock attachment exists, not that another external service accepted it.

```bash
python -m src.support_demo durable-retry
```

The demo creates a temporary database, rolls back after an insert, then
simulates a lost response after a successful commit. A fresh workflow opens
the same file and denies a replay with removed write scope before an authorized
retry finds the receipt. A different key is rejected. Observed synthetic
outcomes: `draft_ready → approved → connector_unavailable → write_outcome_unknown
→ not_authorized → replayed → already_attached`; one retrieval and one local
mock attachment. Tests also use a separate Python interpreter to reconcile the
committed receipt and an abruptly terminated interpreter after insert but before
commit (zero attachments after reopen). Concurrent calls across eight
independent instances for two tenant namespaces yield two mock attachments
and 62 replays from 64 calls. A held SQLite write lock returns
`write_outcome_unknown`, never a false success; same-call retry works once the
lock clears.

### Time-bounded and revocable approval grants

An approval is a separate, host-issued grant tied to the exact immutable draft
and reviewer. It expires after 300 seconds by default. A trusted host may set
`approval_ttl_seconds` to an integer from 1 to 86400 at workflow construction;
each grant stores its issue time and deadline, so reopening with a longer TTL
does not extend existing grants. The same reviewer with current read/approve
scopes can call `revoke(reviewer, approval_id)`; revocation is durable in SQLite,
idempotent and restricted to that grant, not the whole draft or ticket. An
explicit new reviewer decision can issue a new grant for an unattached draft
whose ticket revision is still current.
There is no un-revoke operation. Revocation never cancels an existing attachment.

Both backends serialize revocation and attachment. A new write is allowed only
if the grant is not revoked and the trusted current epoch time (nanoseconds)
is in the half-open interval `[issued_at_ns, expires_at_ns)` when checked under
the write lock immediately before the mock insert. An unavailable clock or a
time earlier than issuance returns `approval_unavailable`. A legacy SQLite
grant without timestamps returns `approval_required` for a new write; reopening
adds the revocations table without rewriting old records. The reviewer must
issue a new bounded grant on a current revision-bound draft to proceed.

After an unknown write result, retry **the exact same call/key first**. Current
requester scopes, tenant, ticket, draft and grant identity are still required.
If that exact receipt already committed, it remains recoverable even if the
grant later expires or is revoked. If no receipt committed, expiry/revocation
prevents the first write; only an explicit new approval can authorize it.
A different fingerprint with the same key remains a conflict, and another key
cannot attach an already attached draft. A storage failure during revocation
returns `approval_outcome_unknown`; retry that reviewer action without assuming
revocation committed. These boundaries concern a local SQLite transaction only.

```bash
python -m src.support_demo approval-expiry
# draft_ready → approved → connector_unavailable → approval_expired
# → approved → attached → replayed
python -m src.support_demo approval-revocation
# draft_ready → approved → approval_revoked → approval_revoked
# → approved → write_outcome_unknown → approval_revoked → not_authorized
# → replayed → already_attached
```

Each demo uses a deterministic injected clock and temporary synthetic SQLite
database: one retrieval, zero attachments until a fresh approval, and one
attachment at the end. Tests verify the exact expiry boundary in both stores,
revocation authorization and persistence, serialized writes and revocations,
legacy grants, and receipt recovery in a separate interpreter.

### Ticket-revision guard for reviewed answers

The trusted host supplies a positive, monotonic integer `Ticket.revision`
for each (tenant, ticket). A draft captures that revision and a SHA-256
fingerprint of the exact question before retrieval. The workflow checks both
against a local version registry before retrieval, again before saving the
result, when issuing the grant, and immediately before the first attachment.
Missing/invalid revision metadata fails closed; a changed question with a
reused revision cannot pass the fingerprint check. The tool schema cannot
supply or override a ticket revision. An old draft remains inspectable by its
authorized requester/reviewer, but a new approval cannot make it current.

The trusted host (not the model) advances the local registry with
`advance_ticket(Ticket(tenant, ticket_id, new_question, revision=2),
expected_revision=1)`. Both memory and SQLite serialize the compare-and-set
with the mock attachment. A newer revision must be greater than the expected
one; an exact already-current target can be retried, but a stale expected
revision or conflicting target cannot overwrite it. SQLite persists the
registry across restarts. The first valid trusted catalog snapshot initializes
a missing entry; the host must supply its current value when initializing or
migrating. Reopening with old data cannot roll it back, and a
worker must refresh its supplied catalog to the current snapshot before new
drafts or writes. A storage error while advancing returns
`ticket_revision_outcome_unknown`; retry the exact host transition. The
registry stores revision/fingerprint, not another copy of the question.
It is not an anonymization mechanism: fingerprints may be guessable, and
the SQLite database remains trusted plaintext sample storage.

```bash
python -m src.support_demo ticket-revision
# draft_ready → approved → connector_unavailable → ticket_revision_updated
# → ticket_revision_changed → ticket_revision_changed → draft_ready
# → approved → attached → replayed
python -m src.support_demo ticket-revision-replay
# draft_ready → approved → write_outcome_unknown → ticket_revision_updated
# → not_authorized → replayed → already_attached
```

The first synthetic run changes the ticket after a pre-write failure: the
original approved call and a new approval on its old draft are blocked, with
zero writes; fresh retrieval and review produce one attachment (two retrieval
calls total). The second changes the ticket after a commit with a lost
acknowledgement: the exact authorized call still reconciles its historical
receipt, even though the old revision cannot authorize a first write
(one retrieval, one attachment). Both reopen the temporary SQLite file.

On upgrade SQLite creates the version table without rewriting old drafts.
Legacy drafts without revision metadata return `ticket_revision_unavailable`
for new approval/attachment; prepare and review a new draft. Exact committed
legacy receipts remain recoverable under the existing scope/binding checks.
Tests cover changes during retrieval, before/after approval, stale worker
reopen, cross-tenant independence, malformed revisions, rollback/lost response
in separate interpreters, lock ordering, and legacy records.

**Limits:** This is a synthetic local tool contract,
not an actual Salesforce/ServiceNow integration, production audit log,
human-review interface, authentication provider, LLM tool-calling orchestration or production
authorization layer. Actor identity and scopes, approver decisions and
`chain_for(ticket)` are trusted host inputs; the ticket lookup is tenant-scoped
but the adapter does not enforce tenant isolation on arbitrary returned
documents. The citation contract validates verbatim quote presence, not
semantic entailment. The flow rechecks requester scopes on every execution but
does not support remote ticket version discovery, draft-wide invalidation
beyond a local revision change, distributed atomicity, reconciliation of a
remote vendor write. Automatic retries are limited to the opt-in typed
read-only adapter path above, never generation or writes. The host must accurately supply
and advance the current version; an unsynchronized external edit or changed
knowledge-base content is unknown.
The compare-and-set is local, not an atomic conditional write to a CRM.
Expiry trusts the host wall clock (a rollback within the validity interval
or skew across hosts may affect expiry); it is not a distributed clock or
commit-time deadline guarantee. Only grant-time reviewer identity is recorded;
the host must supply current scopes and is responsible for identity lifecycle.
Do not run older workflow code against a lifecycle database because older
versions do not enforce expiry/revocation or ticket revisions.
SQLite is an opt-in, trusted local file with plaintext sample draft answers
and evidence, not a hardened database or an external connector. Storage errors
during execution return an unknown outcome; setup, draft and approval storage
errors surface to the caller (revocation and ticket-advance storage errors
are reported as unknown). The local fault scenarios are deliberately
synthetic; no power-loss or external service recovery guarantee, production
or customer-outcome metrics are claimed.

## Stack
LangChain · ChromaDB · HuggingFace Sentence Transformers · OpenAI GPT-4o-mini · FastAPI
