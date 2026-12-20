<div align="center">

<img src="ui/public/favicon.svg" width="72" alt="Logo DroitClair">

# DroitClair

**Un assistant qui répond aux questions des salariés sur le contrat de travail, à partir du Code du travail officiel, en citant ses sources.**

[![CI](https://github.com/selmaazouzi/droitclair-rag-travail/actions/workflows/ci.yml/badge.svg)](https://github.com/selmaazouzi/droitclair-rag-travail/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Chainlit](https://img.shields.io/badge/UI-Chainlit-F80061)
![Streaming SSE](https://img.shields.io/badge/r%C3%A9ponse-streaming%20SSE-FF6F00)
![RAG](https://img.shields.io/badge/RAG-r%C3%A9ponses%20sourc%C3%A9es-7B3FE4)
![Données : Licence Ouverte 2.0](https://img.shields.io/badge/donn%C3%A9es-Licence%20Ouverte%202.0-198754)

<img src="docs/images/periode_essai.png" width="820" alt="DroitClair répond à une question sur la période d'essai d'un cadre, avec les articles du Code du travail cités en sources">

</div>

> [!NOTE]
> DroitClair aide à comprendre les règles générales du Code du travail. Pour une situation précise, pensez à consulter aussi votre convention collective et votre contrat de travail : ils peuvent vous accorder des droits plus favorables.

## Vue d'ensemble

DroitClair est un assistant **RAG** (*Retrieval-Augmented Generation*) : il retrouve les articles pertinents du Code du travail, puis fait rédiger par un modèle de langage une réponse fondée **uniquement sur ces articles**.

- **Sources officielles** : 686 articles en vigueur sur le contrat de travail, issus de l'API Légifrance.
- **Citations vérifiées** : chaque affirmation renvoie à un article `[n]` lié à Légifrance ; les citations invalides sont retirées.
- **Transparence** : articles retrouvés, modèle, temps de réponse et coût affichés à chaque question.
- **LLM interchangeable** : toute API compatible OpenAI.

## Exemples

<table>
<tr>
<td width="50%" valign="top">

**Une question en langage courant**

La question ne contient ni « rétractation » ni le numéro de l'article : la recherche par le sens retrouve quand même l'article L1237-13.

<img src="docs/images/rupture_conventionnelle.png" alt="Réponse sur le délai de rétractation d'une rupture conventionnelle, citant l'article L1237-13">

</td>
<td width="50%" valign="top">

**Les articles donnés au modèle**

L'étape « 6 articles du Code trouvés » se déplie : on voit ce que le modèle a lu avant de répondre, et avec quel score.

<img src="docs/images/articles_trouves.png" alt="Liste des articles du Code du travail retrouvés pour la question, avec leur score de similarité">

</td>
</tr>
</table>

## Fonctionnement

<p align="center">
  <img src="docs/images/fonctionnement.svg" width="900" alt="Schéma de fonctionnement de DroitClair : préparation des données (API Légifrance, articles bruts, articles nettoyés, PostgreSQL + pgvector, vecteurs bge-m3) puis réponse à une question (vectoriser, chercher les 6 articles les plus proches, construire le prompt, générer avec le LLM, vérifier les citations)">
</p>

## Choix techniques

- **Légifrance (API PISTE)** : la source officielle du Code du travail, avec sa structure et ses mises à jour.
- **Embeddings `bge-m3`, en local** : bon en français et assez long pour indexer chaque article d'un seul tenant.
- **PostgreSQL + pgvector** : une seule base pour les documents, la recherche vectorielle et le plein texte.
- **LLM compatible OpenAI (OpenRouter par défaut)** : un seul client pour tous les modèles, avec le coût de chaque appel.
- **FastAPI + SSE** : la réponse s'affiche mot à mot.
- **Chainlit** : une interface légère, sans logique métier.

Détail et justification des décisions : [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Démarrage rapide

Prérequis : [uv](https://docs.astral.sh/uv/), Docker, des identifiants [PISTE](https://piste.gouv.fr) (API Légifrance) et une clé [OpenRouter](https://openrouter.ai/keys) (ou d'une autre API compatible OpenAI).

```bash
# 1. Installation et configuration
uv sync
cp .env.example .env            # renseigner LEGIFRANCE_CLIENT_ID / _SECRET et LLM_API_KEY

# 2. Base de données
docker compose -f infra/docker-compose.yml up -d
uv run alembic upgrade head

# 3. Données : téléchargement depuis Légifrance, puis indexation (~1 min)
uv run python -m ingestion.cli fetch
uv run python -m ingestion.cli index      # télécharge bge-m3 (~2 Go) la première fois
```

Puis, dans deux terminaux :

```bash
uv run uvicorn app.main:app --reload                       # API      → http://localhost:8000
cd ui && uv run chainlit run chainlit_app.py --port 8001    # interface → http://localhost:8001
```

Ou directement dans le terminal : `uv run python -m app.cli chat --passages`.

## Tests et qualité

```bash
uv run ruff format . && uv run ruff check .     # format et lint
uv run mypy                                     # typage strict
uv run pytest                                   # tests unitaires
TEST_DATABASE_URL=postgresql+psycopg://chatbot:chatbot@localhost:5433/chatbot_test \
  uv run pytest                                 # + tests d'intégration (base de test effacée)
```

La CI GitHub Actions exécute le lint, le typage et l'ensemble des tests sur une base PostgreSQL + pgvector, sans télécharger de modèle : l'embedding et le LLM sont simulés.

## Organisation du dépôt

```
app/         API FastAPI : configuration, recherche, clients LLM, prompts, garde-fous, /chat
ingestion/   ingestion : API Légifrance → data/ → vecteurs → PostgreSQL
ui/          interface Chainlit (thème, logo, traduction française)
infra/       Docker Compose, Dockerfile, migrations Alembic
tests/       tests unitaires et d'intégration
docs/        architecture, structure du code, captures d'écran
```

Le rôle de chaque fichier est décrit dans [docs/STRUCTURE.md](docs/STRUCTURE.md).

## Sources et licence des données

Textes issus de **Légifrance** (DILA), réutilisés sous [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/). Chaque source citée renvoie à l'article sur Légifrance, avec sa date d'entrée en vigueur.
