import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from ingestion.code_travail import (
    Article,
    TocArticle,
    download_code_travail,
    is_article_in_scope,
    iter_toc_articles,
    load_code_travail,
    parse_article,
)
from ingestion.legifrance import LegifranceClient


def toc_article(num: str, etat: str = "VIGUEUR", id_: str = "LEGIARTI1") -> dict[str, Any]:
    return {"id": id_, "cid": f"C{id_}", "num": num, "etat": etat}


# Same shape as /consult/legi/tableMatieres, trimmed.
MINI_TOC: dict[str, Any] = {
    "cid": "LEGITEXT000006072050",
    "title": "Code du travail",
    "articles": [],
    "sections": [
        {
            "title": "Partie législative  ",
            "etat": "VIGUEUR",
            "articles": [],
            "sections": [
                {
                    "title": "Livre II : Le contrat de travail",
                    "etat": "VIGUEUR",
                    "articles": [toc_article("L1221-19", id_="A1")],
                    "sections": [
                        {
                            "title": "Section 4 :  Rupture  conventionnelle",
                            "etat": "VIGUEUR",
                            "sections": [],
                            "articles": [
                                toc_article("L1237-19", id_="A2"),
                                toc_article("L1237-20", etat="ABROGE", id_="A3"),
                                toc_article("L1251-1", id_="A4"),  # Titre V: out of V1 scope
                            ],
                        }
                    ],
                }
            ],
        },
        {
            "title": "Partie législative ancienne",
            "etat": "VIGUEUR",
            "sections": [],
            "articles": [toc_article("L122-14-3", id_="A5")],  # old numbering
        },
    ],
}


# --- Scope filter ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("num", "etat", "expected"),
    [
        ("L1221-19", "VIGUEUR", True),
        ("R1234-2", "VIGUEUR", True),
        ("L1237-19", "ABROGE", False),
        ("L1211-1", "VIGUEUR", False),  # Titre I
        ("L1251-1", "VIGUEUR", False),  # Titre V (intérim)
        ("L122-14-3", "VIGUEUR", False),  # old numbering
        ("Annexe I", "VIGUEUR", False),
    ],
)
def test_is_article_in_scope(num: str, etat: str, expected: bool) -> None:
    assert is_article_in_scope(num, etat) is expected


# --- Table of contents ----------------------------------------------------------


def test_iter_toc_rebuilds_cleaned_hierarchy() -> None:
    articles = {a.num: a for a in iter_toc_articles(MINI_TOC)}
    assert articles["L1221-19"].hierarchy == (
        "Partie législative",
        "Livre II : Le contrat de travail",
    )
    assert articles["L1237-19"].hierarchy == (
        "Partie législative",
        "Livre II : Le contrat de travail",
        "Section 4 : Rupture conventionnelle",
    )
    assert articles["L1237-19"].cid == "CA2"


# --- Article --------------------------------------------------------------------


@pytest.fixture
def payload() -> dict[str, Any]:
    """Real POST /consult/getArticle response (2026-11-05), only the fields the parser reads."""
    return {
        "article": {
            "id": "LEGIARTI000035623969",
            "cid": "LEGIARTI000035610511",
            "num": "L1237-19",
            "etat": "VIGUEUR",
            "dateDebut": 1514764800000,
            "texte": (
                "Un accord collectif peut déterminer le contenu d'une rupture "
                "conventionnelle collective excluant tout licenciement pour atteindre les "
                "objectifs qui lui sont assignés en termes de suppression d'emplois. "
                "L'administration est informée sans délai de l'ouverture d'une négociation "
                "en vue de l'accord précité."
            ),
            "texteHtml": (
                "<p>Un accord collectif peut déterminer le contenu d'une rupture "
                "conventionnelle collective excluant tout licenciement pour atteindre les "
                "objectifs qui lui sont assignés en termes de suppression "
                "d'emplois.<br/><br/>\nL'administration est informée sans délai de "
                "l'ouverture d'une négociation en vue de l'accord précité.</p>"
            ),
            "nota": (
                "Conformément aux dispositions du X de l'article 40 et du III de l'article "
                "10 de l'ordonnance n° 2017-1387 du 22 septembre 2017, les dispositions "
                "résultant de l'article 10 de ladite ordonnance et nécessitant des mesures "
                "d'application entrent en vigueur à la date de publication des décrets "
                "d'application, et au plus tard le 1er janvier 2018."
            ),
        }
    }


TOC_L1237_19 = TocArticle(
    id="LEGIARTI000035623969",
    cid="LEGIARTI000035610511",
    num="L1237-19",
    etat="VIGUEUR",
    hierarchy=("Partie législative", "Section 4"),
)


def test_parse_real_article(payload: dict[str, Any]) -> None:
    doc = parse_article(payload, TOC_L1237_19)

    assert doc.source_id == "LEGIARTI000035610511"  # stable cid, not the version id
    assert doc.article_num == "L1237-19"
    assert doc.title == "Article L1237-19"
    assert doc.hierarchy == ("Partie législative", "Section 4")
    assert doc.url == "https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000035623969"
    assert doc.valid_from == date(2018, 1, 1)  # 1514764800000 ms
    assert doc.paragraphs == (
        "Un accord collectif peut déterminer le contenu d'une rupture conventionnelle collective "
        "excluant tout licenciement pour atteindre les objectifs qui lui sont assignés en termes "
        "de suppression d'emplois.",
        "L'administration est informée sans délai de l'ouverture d'une négociation en vue de "
        "l'accord précité.",
    )
    assert doc.nota is not None and doc.nota.startswith("Conformément aux dispositions du X")


def test_parse_article_falls_back_on_plain_text(payload: dict[str, Any]) -> None:
    payload["article"]["texteHtml"] = "<p></p>"
    doc = parse_article(payload, TOC_L1237_19)
    assert len(doc.paragraphs) == 1
    assert doc.paragraphs[0].startswith("Un accord collectif")


def test_parse_article_without_text_fails(payload: dict[str, Any]) -> None:
    payload["article"]["texteHtml"] = ""
    payload["article"]["texte"] = "  "
    with pytest.raises(ValueError, match="no text"):
        parse_article(payload, TOC_L1237_19)


def test_indexed_text_has_header_alineas_and_nota() -> None:
    article = Article(
        source_id="C1",
        article_num="L1237-19",
        hierarchy=("Partie législative", "Section 4 : Rupture"),
        url="https://example.test",
        paragraphs=("A.", "B."),
        nota="En vigueur en 2018.",
    )
    assert article.text.splitlines() == [
        "[Code du travail — Article L1237-19]",
        "Partie législative > Section 4 : Rupture",
        "A.",
        "B.",
        "NOTA : En vigueur en 2018.",
    ]


# --- Snapshot on disk: download (API -> data/) and load (data/ -> articles) -------

REAL_ID = "LEGIARTI000035623969"  # id of the fixture article L1237-19

SNAPSHOT_TOC: dict[str, Any] = {
    "dateDebutVersion": "2026-11-01",
    "sections": [
        {
            "title": "Partie législative",
            "etat": "VIGUEUR",
            "sections": [],
            "articles": [
                {
                    "id": REAL_ID,
                    "cid": "LEGIARTI000035610511",
                    "num": "L1237-19",
                    "etat": "VIGUEUR",
                },
                {"id": "OLD", "cid": "C-OLD", "num": "L1237-20", "etat": "ABROGE"},
            ],
        }
    ],
}


def fake_legifrance(article: dict[str, Any], calls: list[str]) -> LegifranceClient:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/api/oauth/token":
            return httpx.Response(200, json={"access_token": "t", "expires_in": 3600})
        if request.url.path.endswith("/consult/legi/tableMatieres"):
            return httpx.Response(200, json=SNAPSHOT_TOC)
        return httpx.Response(200, json=article)

    async def no_sleep(_: float) -> None:
        return None

    return LegifranceClient(
        api_url="https://api.test",
        oauth_url="https://oauth.test",
        client_id="id",
        client_secret="secret",
        transport=httpx.MockTransport(handler),
        sleep=no_sleep,
    )


async def test_download_writes_raw_snapshot_then_reuses_it(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    calls: list[str] = []
    async with fake_legifrance(payload, calls) as client:
        first = await download_code_travail(client, tmp_path, on=date(2026, 11, 5))
        second = await download_code_travail(client, tmp_path, on=date(2026, 11, 5))

    assert (first, second) == (1, 0)  # the second run reads from disk
    assert calls.count("/consult/getArticle") == 1
    assert sorted(p.name for p in (tmp_path / "articles_bruts").iterdir()) == [f"{REAL_ID}.json"]
    assert json.loads((tmp_path / "toc.json").read_text()) == SNAPSHOT_TOC
    # Files are indented, one key per line, so they are readable in an editor.
    article_text = (tmp_path / "articles_bruts" / f"{REAL_ID}.json").read_text()
    assert article_text.startswith('{\n  "') and '\n    "num": "L1237-19",' in article_text


async def test_load_reads_the_downloaded_snapshot(tmp_path: Path, payload: dict[str, Any]) -> None:
    async with fake_legifrance(payload, []) as client:
        await download_code_travail(client, tmp_path, on=date(2026, 11, 5))

    snapshot = load_code_travail(tmp_path)

    assert snapshot.code_version == date(2026, 11, 1)
    assert len(snapshot.articles) == 1  # the repealed article of the TOC is left out
    assert snapshot.articles[0].article_num == "L1237-19"
    assert snapshot.articles[0].hierarchy == ("Partie législative",)


def test_load_incomplete_snapshot_fails(tmp_path: Path) -> None:
    (tmp_path / "toc.json").write_text(json.dumps(SNAPSHOT_TOC))
    with pytest.raises(FileNotFoundError, match="incomplete"):
        load_code_travail(tmp_path)
