"""Answer a question: find the closest articles, stream the LLM answer, check its citations.

Yields events that /chat streams to the client.
"""

import asyncio
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import date

from sqlalchemy.ext.asyncio import AsyncSession

from app.citations import DISCLAIMER, CitationCheck, check_citations, remove_invalid_citations
from app.embeddings import Embedder
from app.llm import ChatMessage, LLMClient, Usage
from app.retrieval import Passage, dense_search

# Any change to this prompt must be measured on the eval set.
SYSTEM_PROMPT = """\
Tu es un assistant d'information juridique sur le contrat de travail en droit français.

Règles :
- Réponds uniquement à partir des passages fournis entre balises <sources>.
- Cite chaque affirmation avec le numéro du passage entre crochets, par exemple [2].
- Si les passages ne permettent pas de répondre, dis-le clairement et n'invente rien.
- Mentionne le numéro d'article quand la réponse repose sur un article du Code.
- Quand le sujet s'y prête (préavis, période d'essai, indemnités), précise que la
  convention collective ou le contrat peut prévoir des dispositions plus favorables.
- Tu donnes une information générale, pas un conseil juridique personnalisé.
- Réponds en français, de façon claire et concise, sans jargon inutile."""


@dataclass(frozen=True, slots=True)
class Source:
    ref: int  # the [n] used in the answer
    title: str
    article_num: str
    url: str
    updated: date | None


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: str  # invalid citations removed
    sources: tuple[Source, ...]  # passages actually cited
    passages: tuple[Passage, ...]  # everything given to the model
    citations: CitationCheck
    notice: str
    usage: Usage | None
    latency_ms: int
    model: str


@dataclass(frozen=True, slots=True)
class RetrievalDone:
    passages: tuple[Passage, ...]


@dataclass(frozen=True, slots=True)
class Token:
    text: str


@dataclass(frozen=True, slots=True)
class Done:
    result: AnswerResult


PipelineEvent = RetrievalDone | Token | Done


def build_messages(question: str, passages: Sequence[Passage]) -> list[ChatMessage]:
    """System prompt, then the numbered passages [1]..[n] and the question."""
    sources = "\n\n".join(f"[{i}] {p.content}" for i, p in enumerate(passages, start=1))
    user = f"<sources>\n{sources}\n</sources>\n\nQuestion : {question}"
    return [ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", user)]


async def answer_question(
    question: str,
    *,
    session: AsyncSession,
    embedder: Embedder,
    llm: LLMClient,
    top_k: int,
    temperature: float,
) -> AsyncIterator[PipelineEvent]:
    started = time.perf_counter()

    query_vector = await asyncio.to_thread(embedder.embed_query, question)
    passages = tuple(
        await dense_search(session, query_vector, model_name=embedder.model_name, top_k=top_k)
    )
    yield RetrievalDone(passages)

    parts: list[str] = []
    usage: Usage | None = None
    async for chunk in llm.stream(build_messages(question, passages), temperature=temperature):
        if chunk.text:
            parts.append(chunk.text)
            yield Token(chunk.text)
        if chunk.usage is not None:
            usage = chunk.usage

    raw_answer = "".join(parts).strip()
    citations = check_citations(raw_answer, len(passages))
    sources = tuple(
        Source(
            ref=ref,
            title=passages[ref - 1].title,
            article_num=passages[ref - 1].article_num,
            url=passages[ref - 1].url,
            updated=passages[ref - 1].valid_from,
        )
        for ref in citations.cited
    )
    yield Done(
        AnswerResult(
            answer=remove_invalid_citations(raw_answer, len(passages)),
            sources=sources,
            passages=passages,
            citations=citations,
            notice=DISCLAIMER,
            usage=usage,
            latency_ms=round((time.perf_counter() - started) * 1000),
            model=llm.model,
        )
    )
