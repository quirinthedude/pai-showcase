import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from core.database import open_db, rebuild_fts
from core.rag import (
    QueryPlan,
    assess_evidence,
    build_fts_query,
    build_query_plan,
    evaluate_evidence,
    retrieve,
)


def _demo_chunks():
    base_dir = Path(__file__).resolve().parent.parent
    corpus_dir = base_dir / "demo" / "sample_corpus"
    chunks = []
    for filepath in sorted(corpus_dir.glob("*.md")):
        content = filepath.read_text(encoding="utf-8")
        for para in (p.strip() for p in content.split("\n\n")):
            if len(para) < 20:
                continue
            chunks.append(
                {
                    "doc_title": filepath.stem.replace("_", " ").title(),
                    "source": "demo_corpus",
                    "path": str(filepath.relative_to(base_dir)),
                    "text": para,
                }
            )
    return chunks


class RagTests(unittest.TestCase):
    def test_build_query_plan_extracts_phrases_and_filters_common_question_words(self):
        plan = build_query_plan('"our control" what is in our control?')

        self.assertEqual(plan.phrases, ["our control"])
        self.assertEqual(plan.terms, ["our", "control"])

    def test_build_fts_query_uses_exact_phrase_with_term_fallback(self):
        plan = QueryPlan(
            raw_query='"our control"',
            phrases=["our control"],
            terms=["our", "control"],
        )

        self.assertEqual(build_fts_query(plan), '"our control" OR (our AND control)')

    def test_assess_evidence_requires_quoted_phrase_to_match(self):
        contexts = [{"text": "Foo appears in this chunk, and bar appears later in the same chunk."}]

        self.assertEqual(assess_evidence('"foo bar"', contexts), "WEAKLY_GROUNDED")

    def test_assess_evidence_accepts_exact_quoted_phrase(self):
        contexts = [{"text": "This chunk directly discusses foo bar as a combined phrase."}]

        self.assertEqual(assess_evidence('"foo bar"', contexts), "GROUNDED")

    def test_assess_evidence_refuses_context_without_overlap(self):
        contexts = [{"text": "Some things are in our control and others are not."}]

        self.assertEqual(assess_evidence("chocolate cake recipe", contexts), "INSUFFICIENT_CONTEXT")

    def test_retrieve_ranks_exact_phrase_above_loose_term_match(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            con = open_db(Path(tmp_dir) / "showcase.db")
            with contextlib.redirect_stdout(io.StringIO()):
                rebuild_fts(
                    con,
                    [
                        {
                            "doc_title": "Loose Match",
                            "source": "test",
                            "path": "loose.md",
                            "text": (
                                "Our attention matters when we think about "
                                "control and judgment."
                            ),
                        },
                        {
                            "doc_title": "Exact Match",
                            "source": "test",
                            "path": "exact.md",
                            "text": "Some things are in our control and others are not.",
                        },
                    ],
                )

            _, contexts = retrieve(con, '"our control"', k=2)
            con.close()

        self.assertEqual(
            [context["doc_title"] for context in contexts],
            ["Exact Match", "Loose Match"],
        )

    def test_demo_corpus_partial_quoted_phrase_queries_are_weakly_grounded(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            con = open_db(Path(tmp_dir) / "showcase.db")
            with contextlib.redirect_stdout(io.StringIO()):
                rebuild_fts(con, _demo_chunks())

            for query in ('"our control" climate', '"our control" climate change'):
                _, contexts = retrieve(con, query, k=3)
                self.assertEqual(len(contexts), 2)
                self.assertEqual(assess_evidence(query, contexts), "WEAKLY_GROUNDED")

                report = evaluate_evidence(query, contexts)
                self.assertEqual(report["status"], "WEAKLY_GROUNDED")
                for passage in report["passages"]:
                    self.assertEqual(passage["phrases_missing"], [])
                    self.assertIn("climate", passage["terms_missing"])
                    self.assertTrue(passage["source"].startswith("demo/sample_corpus/"))
            con.close()

    def test_mixed_query_requires_all_phrases_and_additional_terms_in_same_passage(self):
        cases = [
            ('"our control" climate', ["our control"], "WEAKLY_GROUNDED"),
            (
                '"our control" "climate change"',
                ["our control in a climate of change"],
                "WEAKLY_GROUNDED",
            ),
            (
                '"our control" climate change',
                ["our control", "climate change"],
                "WEAKLY_GROUNDED",
            ),
            (
                '"our control" climate change',
                ["our control of climate change"],
                "GROUNDED",
            ),
            (
                '"our control" "climate change"',
                ["our control of climate change"],
                "GROUNDED",
            ),
            ('"our control" climate', ["our control is shaped by climate"], "GROUNDED"),
        ]

        for query, texts, expected in cases:
            with self.subTest(query=query, texts=texts):
                contexts = [{"text": text} for text in texts]
                self.assertEqual(assess_evidence(query, contexts), expected)

    def test_partial_passage_reports_public_source_and_missing_items(self):
        report = evaluate_evidence(
            '"our control" climate',
            [
                {
                    "doc_title": "Epictetus Enchiridion",
                    "source": "demo_corpus",
                    "pdf_path": "demo/sample_corpus/epictetus_enchiridion.md",
                    "text": "Some things are in our control and others not.",
                }
            ],
        )

        self.assertEqual(report["status"], "WEAKLY_GROUNDED")
        self.assertIn("partial hits", report["decision_reason"])
        passage = report["passages"][0]
        self.assertEqual(passage["source"], "demo/sample_corpus/epictetus_enchiridion.md")
        self.assertEqual(passage["phrases_found"], ["our control"])
        self.assertEqual(passage["phrases_missing"], [])
        self.assertEqual(passage["terms_found"], [])
        self.assertEqual(passage["terms_missing"], ["climate"])
        self.assertFalse(passage["coverage_complete"])

    def test_phrase_matching_respects_word_boundaries(self):
        contexts = [{"text": "your control matters"}]

        self.assertEqual(assess_evidence('"our control"', contexts), "WEAKLY_GROUNDED")
        self.assertEqual(
            assess_evidence('"our control"', [{"text": "our control matters"}]),
            "GROUNDED",
        )

    def test_single_term_query_stays_weakly_grounded(self):
        contexts = [{"text": "climate change is real"}]

        for query in ("climate", '"climate"'):
            report = evaluate_evidence(query, contexts)
            self.assertEqual(report["status"], "WEAKLY_GROUNDED")
            self.assertIn("single-term policy", report["decision_reason"])
            self.assertTrue(report["passages"][0]["coverage_complete"])

    def test_single_term_phrase_separates_coverage_from_decision(self):
        report = evaluate_evidence(
            '"control"',
            [
                {
                    "doc_title": "Epictetus Enchiridion",
                    "source": "demo_corpus",
                    "pdf_path": "demo/sample_corpus/epictetus_enchiridion.md",
                    "text": "Some things are in our control and others not.",
                }
            ],
        )

        self.assertEqual(report["status"], "WEAKLY_GROUNDED")
        self.assertIn("single-term policy", report["decision_reason"])
        passage = report["passages"][0]
        self.assertEqual(passage["phrases_found"], ["control"])
        self.assertEqual(passage["phrases_missing"], [])
        self.assertTrue(passage["coverage_complete"])

    def test_min_hits_and_empty_contexts(self):
        contexts = [{"text": "our control of climate change"}]

        self.assertEqual(
            assess_evidence('"our control" climate change', contexts, min_hits=1),
            "GROUNDED",
        )
        self.assertEqual(
            assess_evidence('"our control" climate change', contexts, min_hits=2),
            "WEAKLY_GROUNDED",
        )
        report = evaluate_evidence('"our control" climate change', contexts, min_hits=2)
        self.assertIn("min_hits", report["decision_reason"])
        self.assertEqual(
            assess_evidence('"our control" climate change', [], min_hits=1),
            "INSUFFICIENT_CONTEXT",
        )

    def test_unquoted_query_threshold_is_unchanged(self):
        # The conservative all-terms rule is scoped to mixed (phrase) queries.
        self.assertEqual(
            assess_evidence(
                "what is in our control?",
                [{"text": "Some things are in our control and others not."}],
            ),
            "GROUNDED",
        )
        self.assertEqual(
            assess_evidence("granite maintenance", [{"text": "granite."}]),
            "GROUNDED",
        )
        self.assertEqual(
            assess_evidence("climate change evidence", [{"text": "climate change is real"}]),
            "GROUNDED",
        )

    def test_granite_case_is_not_delivered_by_regular_fts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            con = open_db(Path(tmp_dir) / "showcase.db")
            with contextlib.redirect_stdout(io.StringIO()):
                rebuild_fts(
                    con,
                    [
                        {
                            "doc_title": "Granite",
                            "source": "test",
                            "path": "granite.md",
                            "text": "granite.",
                        }
                    ],
                )

            fts_q, contexts = retrieve(con, "granite maintenance", k=3)
            con.close()

        self.assertEqual(fts_q, "granite AND maintenance")
        self.assertEqual(contexts, [])
        self.assertEqual(assess_evidence("granite maintenance", contexts), "INSUFFICIENT_CONTEXT")


if __name__ == "__main__":
    unittest.main()
