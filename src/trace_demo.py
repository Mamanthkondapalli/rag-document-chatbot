"""Exercise the actual query path using synthetic adapters; print JSONL traces."""
import json
from dataclasses import dataclass

from .retriever import GroundedChain, query


@dataclass(frozen=True)
class Chunk:
    page_content: str
    metadata: dict


def fail(_):
    raise RuntimeError("Private synthetic provider detail")


def main():
    docs = [Chunk("The example supports CSV export.", {"source": "example.txt"})]
    retrieve = lambda _: docs
    good = json.dumps({"answer": "CSV supported", "citations": [{"id": "S1", "quote": "CSV export"}]})
    bad = json.dumps({"answer": "CSV supported", "citations": [{"id": "S1", "quote": "Fabricated quote"}]})
    cases = (
        GroundedChain(retrieve, lambda _: good),
        GroundedChain(lambda _: [], fail),
        GroundedChain(retrieve, lambda _: '{"answer":null,"citations":[]}'),
        GroundedChain(retrieve, lambda _: "Private malformed output"),
        GroundedChain(retrieve, lambda _: bad),
        GroundedChain(fail, fail),
        GroundedChain(retrieve, fail),
    )
    for chain in cases:
        try:
            query(chain, "Private synthetic question", trace_sink=lambda event: print(json.dumps(event)))
        except RuntimeError:
            # Deliberate fault injection. The query path already emitted the error event.
            continue
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
