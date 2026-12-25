"""Generate offline release gate exports from synthetic chatbot adapters."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .retriever import GroundedChain, query_for_release_gate

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "examples" / "release-fixture.json"
VARIANTS = ("baseline", "invalid-quote", "access-leak")


@dataclass(frozen=True)
class FixtureChunk:
    page_content: str
    metadata: dict


def demo_exports() -> dict:
    """Run the real query/citation validation, not a standalone scoring mock."""
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    docs = {
        doc["id"]: FixtureChunk(doc["text"], {"document_id": doc["id"], "source": doc["id"] + ".txt"})
        for doc in fixture["docs"]
    }
    rankings = {
        "q-export": ["a-export", "a-billing"],
        "q-billing": ["a-billing", "a-export"],
        "q-unknown": [],
    }

    def run(variant):
        rows = {}
        for case in fixture["queries"]:
            qid = case["id"]
            ranked = list(rankings[qid])
            if variant == "access-leak" and qid == "q-export":
                ranked.append("b-internal")

            def retrieve(question):
                if question != case["question"]:
                    raise AssertionError("Unexpected fixture question")
                return [docs[doc_id] for doc_id in ranked]

            def generate(messages):
                if not ranked:
                    raise AssertionError("Empty retrieval must skip generation")
                # Scripted provider result; no model, index, or network calls.
                evidence = json.loads(messages[1][1])["evidence"]
                quote = evidence[0]["text"]
                if variant == "invalid-quote" and qid == "q-export":
                    quote = "This quotation does not exist in the passage."
                return json.dumps({
                    "answer": "See the cited synthetic passage.",
                    "citations": [{"id": evidence[0]["id"], "quote": quote}],
                })

            rows[qid] = query_for_release_gate(GroundedChain(retrieve, generate), case["question"])
        return rows

    return {variant: run(variant) for variant in VARIANTS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    exports = demo_exports()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for variant, rows in exports.items():
        path = args.output_dir / f"{variant}.json"
        path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
