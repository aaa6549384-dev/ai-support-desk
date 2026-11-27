import asyncio
import json
import re
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from itertools import batched
from math import isfinite
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Annotated, Literal
from unicodedata import normalize

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter
from sqlalchemy import create_engine, insert
from sqlalchemy.orm import Session

from app.ai.embedding_assets import EMBEDDING_MODEL_ID
from app.ai.embeddings import MAX_EMBEDDING_BATCH_SIZE, embed_passages
from app.ai.providers.base import LlmProvider, LlmProviderError
from app.ai.providers.factory import create_llm_provider
from app.ai.providers.gemini import GEMINI_MODEL
from app.ai.providers.groq import GROQ_MODEL
from app.ai.rag import (
    MAX_CONTEXT_DISTANCE,
    RAG_CONTEXT_LIMIT,
    SYSTEM_PROMPT,
    RagOutcome,
    generate_rag_answer,
)
from app.ai.retrieval import retrieve_document_chunks
from app.core.config import get_database_url
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.schemas.document import DocumentSearchHit
from app.services.document_chunking import iter_document_chunks
from app.services.document_extraction import extract_document_text

DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
CASES_FILE = Path(__file__).with_name("rag_cases.json")
MODELS = {"fake": "fake", "groq": GROQ_MODEL, "gemini": GEMINI_MODEL}
AnswerTerm = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
AnswerAlternatives = Annotated[list[AnswerTerm], Field(min_length=1)]


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str
    question: str
    expected_sources: list[str]
    answer_terms: list[AnswerTerm | AnswerAlternatives]


@dataclass(frozen=True)
class RetrievalScore:
    id: str
    expected_sources: list[str]
    ranked_sources: list[str]
    nearest_distance: float | None
    recall_at_1: float | None
    recall: float | None
    reciprocal_rank: float | None


@dataclass(frozen=True)
class PreparedCase:
    case: EvaluationCase
    hits: list[DocumentSearchHit]


@dataclass(frozen=True)
class ContextCoverage:
    max_distance: float
    answerable: int
    answerable_fully_covered: int
    unsupported: int
    unsupported_with_context: int


@dataclass(frozen=True)
class AnswerScore:
    id: str
    outcome: RagOutcome | Literal["provider_error", "not_run"]
    checks_passed: bool | None = None
    cited_sources: tuple[str, ...] = ()
    duration_ms: float | None = None
    retry_after: int | None = None
    answer: str | None = None
    facts_match: bool | None = None
    citations_match: bool | None = None


@dataclass(frozen=True)
class AnswerChecks:
    passed: bool
    facts_match: bool | None = None
    citations_match: bool | None = None


@dataclass(frozen=True)
class ProviderReport:
    provider: str
    model: str
    scored: int
    passed: int
    answerable_scored: int
    answerable_facts_matched: int
    answerable_citations_matched: int
    unsupported_scored: int
    unsupported_passed: int
    unsupported_answered: int
    mean_request_ms: float | None
    outcomes: dict[str, int]
    cases: list[AnswerScore]


def score_retrieval(
    case: EvaluationCase, hits: Sequence[DocumentSearchHit]
) -> RetrievalScore:
    expected = set(case.expected_sources)
    ranked = [hit.filename for hit in hits[:RAG_CONTEXT_LIMIT]]
    distance = round(hits[0].cosine_distance, 4) if hits else None
    recall_at_1, recall, reciprocal_rank = None, None, None
    if expected:
        recall_at_1 = len(expected.intersection(ranked[:1])) / len(expected)
        recall = len(expected.intersection(ranked)) / len(expected)
        reciprocal_rank = next(
            (
                1 / rank
                for rank, filename in enumerate(ranked, 1)
                if filename in expected
            ),
            0.0,
        )
    return RetrievalScore(
        id=case.id,
        expected_sources=case.expected_sources,
        ranked_sources=ranked,
        nearest_distance=distance,
        recall_at_1=recall_at_1,
        recall=recall,
        reciprocal_rank=reciprocal_rank,
    )


def measure_context_coverage(
    prepared_cases: Sequence[PreparedCase], max_distance: float
) -> ContextCoverage:
    answerable = fully_covered = unsupported_with_context = 0
    for prepared in prepared_cases:
        sources = {
            hit.filename
            for hit in prepared.hits[:RAG_CONTEXT_LIMIT]
            if hit.cosine_distance <= max_distance
        }
        expected = set(prepared.case.expected_sources)
        if expected:
            answerable += 1
            fully_covered += expected <= sources
        else:
            unsupported_with_context += bool(sources)
    return ContextCoverage(
        max_distance=max_distance,
        answerable=answerable,
        answerable_fully_covered=fully_covered,
        unsupported=len(prepared_cases) - answerable,
        unsupported_with_context=unsupported_with_context,
    )


def normalized_text(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def score_answer(
    case: EvaluationCase,
    *,
    outcome: RagOutcome,
    answer: str | None = None,
    cited_sources: Sequence[str] = (),
) -> AnswerChecks:
    if not case.expected_sources:
        return AnswerChecks(outcome in {"abstained", "no_context"})
    if outcome != "answered" or answer is None:
        return AnswerChecks(False, facts_match=False, citations_match=False)

    normalized_answer = normalized_text(answer)
    facts_match = all(
        any(
            re.search(
                rf"(?<!\w){re.escape(normalized_text(term))}(?!\w)", normalized_answer
            )
            for term in ([fact] if isinstance(fact, str) else fact)
        )
        for fact in case.answer_terms
    )
    citations_match = set(cited_sources) == set(case.expected_sources)
    return AnswerChecks(facts_match and citations_match, facts_match, citations_match)


def average(values: Iterable[float | None], digits: int = 4) -> float | None:
    measured = [value for value in values if value is not None]
    return round(fmean(measured), digits) if measured else None


async def evaluate_provider(
    prepared_cases: Sequence[PreparedCase],
    provider: LlmProvider,
    *,
    include_answers: bool = False,
    request_interval: float = 0.0,
) -> ProviderReport:
    scores: list[AnswerScore] = []
    provider_failed = False
    next_case_at = 0.0
    for prepared in prepared_cases:
        case = prepared.case
        if provider_failed:
            scores.append(AnswerScore(case.id, "not_run"))
            continue
        delay = next_case_at - perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        started = perf_counter()
        try:
            result = await generate_rag_answer(case.question, prepared.hits, provider)
        except LlmProviderError as error:
            scores.append(
                AnswerScore(
                    case.id,
                    "provider_error",
                    duration_ms=round((perf_counter() - started) * 1000, 2),
                    retry_after=error.retry_after,
                )
            )
            provider_failed = True
            continue
        elapsed = round((perf_counter() - started) * 1000, 2)
        if result.outcome != "no_context":
            next_case_at = started + request_interval
        cited_sources = tuple(sorted({source.filename for source in result.sources}))
        checks = score_answer(
            case,
            outcome=result.outcome,
            answer=result.answer,
            cited_sources=cited_sources,
        )
        scores.append(
            AnswerScore(
                case.id,
                result.outcome,
                checks_passed=checks.passed,
                cited_sources=cited_sources,
                duration_ms=None if result.outcome == "no_context" else elapsed,
                answer=result.answer if include_answers else None,
                facts_match=checks.facts_match,
                citations_match=checks.citations_match,
            )
        )

    unsupported = [
        score
        for prepared, score in zip(prepared_cases, scores, strict=True)
        if not prepared.case.expected_sources
    ]
    return ProviderReport(
        provider=provider.name,
        model=MODELS.get(provider.name, provider.name),
        scored=sum(score.checks_passed is not None for score in scores),
        passed=sum(score.checks_passed is True for score in scores),
        answerable_scored=sum(score.citations_match is not None for score in scores),
        answerable_facts_matched=sum(score.facts_match is True for score in scores),
        answerable_citations_matched=sum(
            score.citations_match is True for score in scores
        ),
        unsupported_scored=sum(
            score.checks_passed is not None for score in unsupported
        ),
        unsupported_passed=sum(score.checks_passed is True for score in unsupported),
        unsupported_answered=sum(score.outcome == "answered" for score in unsupported),
        mean_request_ms=average((score.duration_ms for score in scores), digits=2),
        outcomes=dict(Counter(score.outcome for score in scores)),
        cases=scores,
    )


def load_demo_documents(db: Session) -> None:
    document_id = 0
    chunk_id = 0
    media_type = "text/markdown"
    for directory, published in (("knowledge-base", True), ("drafts", False)):
        for path in sorted((DEMO_DIR / directory).glob("*.md")):
            document_id += 1
            content = path.read_bytes()
            text = extract_document_text(content, media_type)
            db.execute(
                insert(Document).values(
                    id=document_id,
                    filename=path.name,
                    media_type=media_type,
                    size_bytes=len(content),
                    content=content,
                    extracted_text=text,
                    uploaded_by_id=1,
                    is_published=published,
                    created_at=datetime.now(UTC),
                )
            )
            indexed_chunks = enumerate(iter_document_chunks(text, media_type))
            for batch in batched(indexed_chunks, MAX_EMBEDDING_BATCH_SIZE):
                vectors = embed_passages([chunk.text for _, chunk in batch])
                rows = []
                for (index, chunk), vector in zip(batch, vectors, strict=True):
                    chunk_id += 1
                    rows.append(
                        {
                            "id": chunk_id,
                            "document_id": document_id,
                            "chunk_index": index,
                            "text": chunk.text,
                            "embedding": vector,
                            "embedding_model": EMBEDDING_MODEL_ID,
                            "page_number": chunk.page_number,
                        }
                    )
                db.execute(insert(DocumentChunk), rows)


def prepare_cases(cases: Sequence[EvaluationCase]) -> list[PreparedCase]:
    prepared: list[PreparedCase] = []
    engine = create_engine(get_database_url(), hide_parameters=True)
    try:
        with engine.connect() as connection, connection.begin() as transaction:
            connection.exec_driver_sql(
                "CREATE TEMP TABLE documents (LIKE public.documents) ON COMMIT DROP"
            )
            connection.exec_driver_sql(
                "CREATE TEMP TABLE document_chunks (LIKE public.document_chunks) ON COMMIT DROP"
            )
            connection.exec_driver_sql("SET LOCAL search_path TO pg_temp, public")
            with Session(bind=connection) as db:
                load_demo_documents(db)
                for case in cases:
                    hits = [
                        DocumentSearchHit.model_validate(row)
                        for row in retrieve_document_chunks(
                            db, case.question, RAG_CONTEXT_LIMIT, viewer_role="user"
                        )
                    ]
                    prepared.append(PreparedCase(case, hits))
            transaction.rollback()
    finally:
        engine.dispose()
    return prepared


def load_cases(case_ids: Sequence[str]) -> list[EvaluationCase]:
    cases = TypeAdapter(list[EvaluationCase]).validate_json(CASES_FILE.read_bytes())
    unknown_ids = set(case_ids).difference(case.id for case in cases)
    if unknown_ids:
        raise ValueError(
            f"Unknown evaluation case IDs: {', '.join(sorted(unknown_ids))}"
        )
    return [case for case in cases if not case_ids or case.id in case_ids]


async def evaluate(
    cases: Sequence[EvaluationCase],
    providers: Sequence[LlmProvider],
    *,
    include_answers: bool = False,
    request_interval: float = 0.0,
    context_thresholds: Sequence[float] = (),
) -> tuple[dict[str, object], bool]:
    prepared = prepare_cases(cases)
    retrieval_scores = [score_retrieval(item.case, item.hits) for item in prepared]
    # Release the temporary database connection before calling any external model.
    provider_reports = await asyncio.gather(
        *(
            evaluate_provider(
                prepared,
                provider,
                include_answers=include_answers,
                request_interval=request_interval,
            )
            for provider in providers
        )
    )

    report = {
        "embedding_model": EMBEDDING_MODEL_ID,
        "rag_prompt_sha256": sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "request_interval_seconds": request_interval,
        "limit": RAG_CONTEXT_LIMIT,
        "max_context_distance": MAX_CONTEXT_DISTANCE,
        "recall_at_1": average(score.recall_at_1 for score in retrieval_scores),
        "recall_at_k": average(score.recall for score in retrieval_scores),
        "mrr_at_k": average(score.reciprocal_rank for score in retrieval_scores),
        "retrieval_cases": [asdict(score) for score in retrieval_scores],
        "context_coverage": [
            asdict(measure_context_coverage(prepared, threshold))
            for threshold in sorted({MAX_CONTEXT_DISTANCE, *context_thresholds})
        ],
        "providers": [asdict(item) for item in provider_reports],
    }
    failed = any("provider_error" in item.outcomes for item in provider_reports)
    return report, failed


def main(argv: Sequence[str] | None = None) -> int:
    parser = ArgumentParser(description="Compare RAG providers on a fixed demo corpus.")
    parser.add_argument("--providers", nargs="+", choices=MODELS, default=["fake"])
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run a labeled case by ID (repeatable).",
    )
    parser.add_argument(
        "--confirm-free-tier",
        action="store_true",
        help="Confirm free-tier access for each external provider selected.",
    )
    parser.add_argument(
        "--include-answers",
        action="store_true",
        help="Include validated answer text for review.",
    )
    parser.add_argument(
        "--request-interval",
        type=float,
        default=0.0,
        help="Minimum seconds between cases that call the same provider.",
    )
    parser.add_argument(
        "--context-thresholds",
        nargs="+",
        type=float,
        default=[],
        help="Additional cosine distances for the context coverage report.",
    )
    args = parser.parse_args(argv)
    if not isfinite(args.request_interval) or args.request_interval < 0:
        parser.error("--request-interval must be a finite nonnegative number")
    if any(not 0 <= threshold <= 2 for threshold in args.context_thresholds):
        parser.error("--context-thresholds must be between 0 and 2")
    if any(name != "fake" for name in args.providers) and not args.confirm_free_tier:
        parser.error(
            "External providers require --confirm-free-tier after checking account tier and quota"
        )
    try:
        cases = load_cases(args.case)
        providers = [
            create_llm_provider(name) for name in dict.fromkeys(args.providers)
        ]
    except ValueError as error:
        parser.error(str(error))
    report, failed = asyncio.run(
        evaluate(
            cases,
            providers,
            include_answers=args.include_answers,
            request_interval=args.request_interval,
            context_thresholds=args.context_thresholds,
        )
    )
    print(json.dumps(report, indent=2))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
