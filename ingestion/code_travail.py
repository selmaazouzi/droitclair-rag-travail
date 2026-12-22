"""Code du travail articles: scope filter, parsing, and the local snapshot in data/."""

import asyncio
import json
import logging
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from ingestion.html_text import html_to_paragraphs
from ingestion.legifrance import LegifranceClient

logger = logging.getLogger(__name__)

CODE_DU_TRAVAIL_ID = "LEGITEXT000006072050"
ARTICLE_URL = "https://www.legifrance.gouv.fr/codes/article_lc/{article_id}"
# V1 scope: Livre II, titres II to IV. Légifrance numbers are already canonical ("L1237-19").
SCOPE_PATTERN = re.compile(r"^[LRD]12[2-4]\d")
IN_FORCE = "VIGUEUR"
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class Article:
    """One article, as indexed (one article = one passage)."""

    source_id: str  # stable across versions (LEGIARTI cid)
    article_num: str  # e.g. "L1237-19"
    hierarchy: tuple[str, ...]  # e.g. ("Partie législative", ..., "Section 4 : ...")
    url: str
    paragraphs: tuple[str, ...]  # alinéas, in order; never empty
    nota: str | None = None
    valid_from: date | None = None

    @property
    def title(self) -> str:
        return f"Article {self.article_num}"

    @property
    def text(self) -> str:
        """The indexed text: a header naming the article and its place in the code, then
        one alinéa per line, then the nota."""
        lines = [f"[Code du travail — {self.title}]"]
        if self.hierarchy:
            lines.append(" > ".join(self.hierarchy))
        lines.extend(self.paragraphs)
        if self.nota:
            lines.append(f"NOTA : {self.nota}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class TocArticle:
    id: str  # version id (LEGIARTI...), used to fetch the text
    cid: str  # stable id across versions
    num: str
    etat: str
    hierarchy: tuple[str, ...]


def _clean(text: str | None) -> str:
    return _WHITESPACE.sub(" ", text or "").strip()


def is_article_in_scope(article_num: str, etat: str) -> bool:
    return etat == IN_FORCE and SCOPE_PATTERN.match(article_num) is not None


def iter_toc_articles(node: Mapping[str, Any], trail: tuple[str, ...] = ()) -> Iterator[TocArticle]:
    """Walk the table of contents recursively, rebuilding each article's section path."""
    for article in node.get("articles") or []:
        yield TocArticle(
            id=article["id"],
            cid=article["cid"],
            num=_clean(article.get("num")),
            etat=article.get("etat") or "",
            hierarchy=trail,
        )
    for section in node.get("sections") or []:
        yield from iter_toc_articles(section, (*trail, _clean(section.get("title"))))


def select_in_scope(toc: Mapping[str, Any]) -> list[TocArticle]:
    return [a for a in iter_toc_articles(toc) if is_article_in_scope(a.num, a.etat)]


def _epoch_ms_to_date(value: Any) -> date | None:
    if value in (None, ""):
        return None
    return datetime.fromtimestamp(int(value) / 1000, tz=UTC).date()


def parse_article(payload: Mapping[str, Any], toc_article: TocArticle) -> Article:
    article = payload["article"]
    if article.get("id") != toc_article.id:
        raise ValueError(f"Expected article {toc_article.id}, got {article.get('id')}")

    num = toc_article.num
    paragraphs = tuple(html_to_paragraphs(article.get("texteHtml") or ""))
    if not paragraphs:  # fall back on the plain text, which loses alinéa breaks
        paragraphs = tuple(p for p in [_clean(article.get("texte"))] if p)
    if not paragraphs:
        raise ValueError(f"Article {num} ({toc_article.id}) has no text")

    return Article(
        source_id=toc_article.cid,
        article_num=num,
        hierarchy=toc_article.hierarchy,
        url=ARTICLE_URL.format(article_id=toc_article.id),
        paragraphs=paragraphs,
        nota=_clean(article.get("nota")) or None,
        valid_from=_epoch_ms_to_date(article.get("dateDebut")),
    )


# --- Snapshot on disk --------------------------------------------------------------
#
#   <data_dir>/legifrance/code_travail/
#       toc.json                   table of contents (structure, no text)
#       articles_bruts/<id>.json   raw getArticle response, one per article version


RAW_DIR = "articles_bruts"


def snapshot_dir(data_dir: Path) -> Path:
    return data_dir / "legifrance" / "code_travail"


def _write_json(path: Path, payload: object) -> None:
    """Write indented JSON (readable in an editor), atomically: an interrupted
    run never leaves a truncated file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


async def download_code_travail(client: LegifranceClient, dest: Path, *, on: date) -> int:
    """Save the raw in-scope articles in force on ``on`` under ``dest``; return how many
    were downloaded.

    An article version (LEGIARTI id) never changes, so files already on disk are reused.
    """
    toc = await client.table_of_contents(CODE_DU_TRAVAIL_ID, on)
    selected = select_in_scope(toc)
    logger.info("Table of contents: %d in-scope articles in force on %s", len(selected), on)

    raw_dir = dest / RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing = [a for a in selected if not (raw_dir / f"{a.id}.json").exists()]

    async def fetch(toc_article: TocArticle) -> None:
        _write_json(raw_dir / f"{toc_article.id}.json", await client.get_article(toc_article.id))

    await asyncio.gather(*(fetch(a) for a in missing))

    # The TOC is written last: a snapshot never references articles that are not on disk.
    _write_json(dest / "toc.json", toc)
    return len(missing)


@dataclass(frozen=True, slots=True)
class Snapshot:
    code_version: date | None  # version of the Code du travail (TOC "dateDebutVersion")
    articles: list[Article]


def load_code_travail(snapshot: Path) -> Snapshot:
    """Read the in-scope articles of the snapshot written by ``download_code_travail``."""
    toc_path = snapshot / "toc.json"
    if not toc_path.exists():
        raise FileNotFoundError(
            f"No snapshot in {snapshot}: run `python -m ingestion.cli fetch` first."
        )
    toc = json.loads(toc_path.read_text(encoding="utf-8"))
    articles = []
    for toc_article in select_in_scope(toc):
        raw_path = snapshot / RAW_DIR / f"{toc_article.id}.json"
        if not raw_path.exists():
            raise FileNotFoundError(
                f"{raw_path} is missing: snapshot incomplete, run `python -m ingestion.cli fetch`."
            )
        articles.append(
            parse_article(json.loads(raw_path.read_text(encoding="utf-8")), toc_article)
        )
    version = toc.get("dateDebutVersion")
    return Snapshot(date.fromisoformat(version) if version else None, articles)
