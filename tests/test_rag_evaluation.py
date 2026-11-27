import asyncio
import json

import httpx
import pytest
from pydantic import TypeAdapter

from app.ai.providers.base import LlmProviderError
from app.ai.providers.fake import FakeLlmProvider
from app.ai.providers.gemini import GeminiLlmProvider
from app.ai.providers.groq import GroqLlmProvider
from app.schemas.document import DocumentSearchHit
from evals import rag
from evals.rag import EvaluationCase, PreparedCase, score_answer, score_retrieval


def hit(filename: str, chunk_id: int, distance: float = 0.1) -> DocumentSearchHit:
    return DocumentSearchHit(
        document_id=chunk_id,
        chunk_id=chunk_id,
        filename=filename,
        chunk_index=0,
        page_number=None,
        text=f"Evidence in {filename}",
        cosine_distance=distance,
    )


def test_rag_cases_reference_published_demo_documents() -> None:
    cases = TypeAdapter(list[EvaluationCase]).validate_json(rag.CASES_FILE.read_bytes())
    filenames = {path.name for path in (rag.DEMO_DIR / "knowledge-base").glob("*.md")}
    assert len({case.id for case in cases}) == len(cases)
    assert any(case.expected_sources for case in cases)
    assert any(not case.expected_sources for case in cases)
    for case in cases:
        assert set(case.expected_sources) <= filenames
        assert bool(case.expected_sources) == bool(case.answer_terms)


def test_rag_evaluation_keeps_retrieval_and_answer_quality_separate() -> None:
    case = EvaluationCase(
        id="multi-source",
        question="What are both instructions?",
        expected_sources=["first.md", "second.md"],
        answer_terms=["seven minutes", "Wednesday"],
    )
    first = hit("first.md", 2)
    hits = [hit("irrelevant.md", 1), first, hit("first.md", 3)]
    score = score_retrieval(case, hits)
    assert score.recall_at_1 == 0.0
    assert score.recall == 0.5
    assert score.reciprocal_rank == 0.5
    checks = score_answer(
        case,
        outcome="answered",
        answer="Wait seven minutes.",
        cited_sources=[first.filename],
    )
    assert not checks.passed
    assert checks.facts_match is False
    assert checks.citations_match is False


@pytest.mark.parametrize(
    ("answer", "citations", "facts_match", "citations_match"),
    [
        ("Wait 7\nminutes, then reconnect.", ["vpn.md"], True, True),
        ("Wait SEVEN minutes before connecting.", ["extra.md", "vpn.md"], True, False),
        ("Wait 17 minutes before connecting.", ["vpn.md"], False, True),
        ("Wait 7 hours.", ["vpn.md"], False, True),
    ],
)
def test_rag_evaluation_accepts_fact_alternatives_and_scores_citations_separately(
    answer: str, citations: list[str], facts_match: bool, citations_match: bool
) -> None:
    case = EvaluationCase(
        id="vpn",
        question="How long?",
        expected_sources=["vpn.md"],
        answer_terms=[["seven minutes", "7 minutes"]],
    )
    checks = score_answer(
        case, outcome="answered", answer=answer, cited_sources=citations
    )
    assert checks.facts_match is facts_match
    assert checks.citations_match is citations_match
    assert checks.passed is (facts_match and citations_match)


def test_rag_evaluation_accepts_the_narrow_no_break_space_from_the_live_answer() -> (
    None
):
    case = EvaluationCase(
        id="restore",
        question="How long?",
        expected_sources=["restore.md"],
        answer_terms=["14 дней"],
    )
    checks = score_answer(
        case,
        outcome="answered",
        answer="В течение 14\u202fдней с момента удаления.",
        cited_sources=["restore.md"],
    )
    assert checks.passed


def test_rag_evaluation_recognizes_unsupported_questions() -> None:
    case = EvaluationCase(
        id="unanswerable", question="Unknown?", expected_sources=[], answer_terms=[]
    )
    unrelated = hit("unrelated.md", 1)
    retrieval = score_retrieval(case, [unrelated])
    assert retrieval.recall is None
    assert retrieval.reciprocal_rank is None
    assert score_answer(case, outcome="abstained").passed
    assert score_answer(case, outcome="no_context").passed
    assert not score_answer(case, outcome="invalid_response").passed
    assert not score_answer(
        case, outcome="answered", answer="Answer.", cited_sources=[unrelated.filename]
    ).passed


def test_context_coverage_measures_all_expected_sources_and_unsupported_cases() -> None:
    answerable = EvaluationCase(
        id="two-sources",
        question="Which sources?",
        expected_sources=["first.md", "second.md"],
        answer_terms=["Both"],
    )
    unsupported = EvaluationCase(
        id="unsupported", question="Unknown?", expected_sources=[], answer_terms=[]
    )
    cases = [
        PreparedCase(answerable, [hit("first.md", 1), hit("second.md", 2, 0.18)]),
        PreparedCase(unsupported, [hit("unrelated.md", 3, 0.17)]),
    ]
    strict = rag.measure_context_coverage(cases, 0.15)
    assert strict.answerable == strict.unsupported == 1
    assert strict.answerable_fully_covered == strict.unsupported_with_context == 0
    lenient = rag.measure_context_coverage(cases, 0.18)
    assert lenient.answerable_fully_covered == lenient.unsupported_with_context == 1


def test_comparison_shares_context_across_real_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = EvaluationCase(
        id="positive",
        question="Which source?",
        expected_sources=["first.md"],
        answer_terms=["Evidence"],
    )
    unsupported = EvaluationCase(
        id="negative", question="Unknown?", expected_sources=[], answer_terms=[]
    )
    first = hit("first.md", 1)
    weak = hit("weak.md", 2, distance=0.3)
    prepared_count = 0
    prompts = {"groq": [], "gemini": []}

    def prepare_cases(cases: list[EvaluationCase]) -> list[PreparedCase]:
        nonlocal prepared_count
        prepared_count += 1
        assert cases == [case, unsupported]
        return [PreparedCase(case, [first, weak]), PreparedCase(unsupported, [weak])]

    def groq_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        prompts["groq"].append(
            (
                payload["messages"][0]["content"],
                payload["messages"][1]["content"],
                payload["response_format"]["json_schema"]["schema"],
            )
        )
        content = '{"answer":"Evidence from first.md", "source_ids":[1]}'
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}]
            },
        )

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        prompts["gemini"].append(
            (
                payload["systemInstruction"]["parts"][0]["text"],
                payload["contents"][0]["parts"][0]["text"],
                payload["generationConfig"]["responseFormat"]["text"]["schema"],
            )
        )
        content = '{"answer":null,"source_ids":[]}'
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"finishReason": "STOP", "content": {"parts": [{"text": content}]}}
                ]
            },
        )

    monkeypatch.setattr(rag, "prepare_cases", prepare_cases)
    providers = [
        GroqLlmProvider("test", transport=httpx.MockTransport(groq_handler)),
        GeminiLlmProvider("test", transport=httpx.MockTransport(gemini_handler)),
    ]
    report, failed = asyncio.run(
        rag.evaluate([case, unsupported], providers, include_answers=True)
    )
    assert not failed
    assert prepared_count == 1
    assert prompts["groq"] == prompts["gemini"]
    ((_, user_prompt, _),) = prompts["groq"]
    assert json.loads(user_prompt)["sources"] == [{"id": 1, "text": first.text}]
    groq, gemini = report["providers"]
    assert groq["outcomes"] == {"answered": 1, "no_context": 1}
    assert gemini["outcomes"] == {"abstained": 1, "no_context": 1}
    assert groq["passed"] == 2
    assert groq["answerable_scored"] == 1
    assert groq["answerable_facts_matched"] == groq["answerable_citations_matched"] == 1
    assert groq["cases"][0]["answer"] == "Evidence from first.md"
    assert gemini["passed"] == 1
    assert (
        gemini["answerable_facts_matched"]
        == gemini["answerable_citations_matched"]
        == 0
    )
    assert gemini["cases"][0]["answer"] is None
    assert gemini["cases"][1]["duration_ms"] is None


def test_report_keeps_answer_text_opt_in() -> None:
    case = EvaluationCase(
        id="positive",
        question="What is the evidence?",
        expected_sources=["first.md"],
        answer_terms=["Evidence"],
    )
    prepared = PreparedCase(case, [hit("first.md", 1)])
    report = asyncio.run(rag.evaluate_provider([prepared], FakeLlmProvider()))
    assert report.cases[0].checks_passed is True
    assert report.cases[0].answer is None


def test_failed_provider_stops_without_counting_a_correct_abstention() -> None:
    case = EvaluationCase(
        id="negative", question="Unknown?", expected_sources=[], answer_terms=[]
    )
    prepared = PreparedCase(case, [hit("related.md", 1)])

    class UnavailableProvider:
        name = "unavailable"
        calls = 0

        async def generate(self, **_kwargs: object) -> str:
            self.calls += 1
            raise LlmProviderError("Private provider metadata", retry_after=23)

    provider = UnavailableProvider()
    report = asyncio.run(rag.evaluate_provider([prepared, prepared], provider))
    assert provider.calls == 1
    assert report.outcomes == {"provider_error": 1, "not_run": 1}
    assert report.cases[0].retry_after == 23
    assert report.passed == report.scored == report.unsupported_scored == 0
    assert "Private provider metadata" not in str(report)


def test_request_interval_paces_calls_without_inflating_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    starts: list[float] = []
    pauses: list[float] = []

    async def sleep(seconds: float) -> None:
        nonlocal now
        pauses.append(seconds)
        now += seconds

    class MeasuredProvider:
        name = "test"

        async def generate(self, **_kwargs: object) -> str:
            nonlocal now
            starts.append(now)
            now += 2.0
            return '{"answer": "Evidence", "source_ids": [1]}'

    case = EvaluationCase(
        id="positive",
        question="What?",
        expected_sources=["evidence.md"],
        answer_terms=["Evidence"],
    )
    prepared = PreparedCase(case, [hit("evidence.md", 1)])
    monkeypatch.setattr(rag, "perf_counter", lambda: now)
    monkeypatch.setattr(rag.asyncio, "sleep", sleep)
    report = asyncio.run(
        rag.evaluate_provider([prepared] * 3, MeasuredProvider(), request_interval=15)
    )
    assert starts == [100.0, 115.0, 130.0]
    assert pauses == [13.0, 13.0]
    assert report.mean_request_ms == 2000.0


@pytest.mark.parametrize("interval", ["-1", "nan", "inf"])
def test_cli_rejects_invalid_request_intervals(
    interval: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="2"):
        rag.main(["--request-interval", interval])
    assert "finite nonnegative" in capsys.readouterr().err


def test_cli_requires_confirmation_before_creating_remote_provider(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected_provider(*_args: object) -> None:
        pytest.fail("No provider should be created before free-tier confirmation")

    monkeypatch.setattr(rag, "create_llm_provider", unexpected_provider)
    with pytest.raises(SystemExit, match="2"):
        rag.main(["--providers", "groq", "gemini"])
    assert "--confirm-free-tier" in capsys.readouterr().err


def test_case_selection_requires_known_ids() -> None:
    assert [case.id for case in rag.load_cases(["vpn-direct"])] == ["vpn-direct"]
    with pytest.raises(ValueError, match="Unknown evaluation case IDs"):
        rag.load_cases(["missing"])
