"""Helpers shared by the integration tests."""

from datetime import date

from ingestion.code_travail import Article


def article(num: str, *paragraphs: str) -> Article:
    """A small test article; ``paragraphs`` defaults to one generic alinéa."""
    return Article(
        source_id=f"CID-{num}",
        article_num=num,
        hierarchy=("Partie législative",),
        url=f"https://www.legifrance.gouv.fr/codes/article_lc/ID-{num}",
        paragraphs=paragraphs or (f"Texte de l'article {num}.",),
        valid_from=date(2017, 9, 24),
    )
