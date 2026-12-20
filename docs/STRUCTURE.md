# Structure du code

> Description de chaque fichier de code **existant**, tenue à jour à chaque création ou suppression de fichier.
> La structure **cible** du projet (fichiers prévus dans les phases suivantes) est décrite dans [ARCHITECTURE.md §6](ARCHITECTURE.md#6-structure-du-dépôt).

Dernière mise à jour : 20 décembre 2026 (ingestion simplifiée : `fetch` puis `index`, qui reconstruit tout l'index ; `sources/code_travail.py` et `sources/legifrance.py` remontés dans `ingestion/` ; suppression de `documents.py`, `chunking.py`, `filters.py`, `normalize.py`, `embed.py` ; migration 4 ; tests réduits aux nécessaires, suppression de `test_config.py`, `test_health.py`, `test_sse_client.py`).

## Vue d'ensemble

```
droitclair-rag-travail/
├── app/            API FastAPI (configuration, base de données, routes)
├── ingestion/      chaîne d'ingestion : API Légifrance -> data/ -> PostgreSQL
├── ui/             interface Chainlit, simple client de l'API
├── infra/          Docker, migrations Alembic
├── tests/          tests unitaires et d'intégration
├── docs/           documentation (ce fichier, ARCHITECTURE.md, captures d'écran dans images/)
├── data/           instantanés téléchargés (non versionné)
└── .github/        intégration continue
```

## `app/` — API

| Fichier | Rôle |
|---|---|
| `app/__init__.py` | Marque le dossier comme package Python. |
| `app/cli.py` | Test manuel du chatbot : `python -m app.cli ask "question"` ou `chat` (plusieurs questions). Affiche la réponse en direct, les sources citées, les avertissements de citation, la latence et les tokens ; `--passages` montre les passages donnés au modèle. |
| `app/pipeline.py` | Orchestration d'une question (version phase 3) : vectorise la question, cherche les passages les plus proches, construit le prompt avec les sources numérotées, diffuse la réponse du LLM, vérifie les citations. Émet des événements (passages, morceaux de texte, résultat final) réutilisables par la future route `/chat`. |
| `app/main.py` | Crée l'application FastAPI (`create_app`), branche les routes (`/health`, `/chat`), ferme le pool de connexions à l'arrêt. Point d'entrée : `uvicorn app.main:app`. |
| `app/config.py` | Tous les réglages, lus depuis les variables d'environnement et `.env` (Pydantic Settings) : base de données, identifiants Légifrance, dossier `data/`, modèle d'embedding (nom, appareil, taille des lots), LLM, nombre de passages donnés au LLM, version du prompt. Seuls les réglages utilisés par le code y figurent. Une variable vide (`KEY=`) vaut « non définie ». |
| `app/embeddings.py` | Interface `Embedder` (texte -> vecteur) et son implémentation locale `SentenceTransformerEmbedder` (`bge-m3`, 1024 dimensions, GPU Apple détecté automatiquement). Partagée par l'ingestion (documents) et, en phase 3, par l'API (questions). |
| `app/llm/__init__.py` | Point d'entrée des clients LLM : `create_llm_client` construit le client compatible OpenAI à partir de `LLM_BASE_URL`, `LLM_API_KEY` et `LLM_MODEL`. |
| `app/llm/base.py` | Interface commune `LLMClient` (réponse diffusée morceau par morceau) et types : message, morceau, consommation de tokens et coût, erreur. |
| `app/llm/openai_compat.py` | Client générique pour toute API compatible OpenAI (OpenRouter par défaut, OpenAI, Mistral, Hugging Face…) : `/chat/completions` en flux SSE, tokens de chaque appel (et coût avec OpenRouter), erreurs nommant le fournisseur, y compris en cours de flux. |
| `app/prompts/__init__.py` | Chargement des prompts versionnés (`load_prompt("system_v1")`). |
| `app/prompts/system_v1.txt` | Prompt système v1 (ARCHITECTURE §10.2) : répondre uniquement à partir des sources, citer [n], ne rien inventer. |
| `app/retrieval/__init__.py` | Package de la recherche de passages. |
| `app/retrieval/dense.py` | Recherche vectorielle pgvector : les passages les plus proches de la question (similarité cosinus), seulement parmi ceux vectorisés par le même modèle. |
| `app/guardrails/__init__.py` | Package des garde-fous. |
| `app/guardrails/output.py` | Vérification des citations [n] (valides, inexistantes, réponse sans citation), retrait des citations inexistantes, texte d'avertissement. |
| `app/api/__init__.py` | Package des routes HTTP. |
| `app/api/chat.py` | `POST /chat` : répond à une question en flux SSE (événements `meta`, `passages`, `token`, `sources`, `notice`, `done`, `error`), enregistre question et réponse dans `conversations` / `messages`. Simple couche au-dessus de `app/pipeline.py` ; le modèle d'embedding est chargé à la première question. |
| `app/api/health.py` | `GET /health` : vérifie la connexion à la base, répond 200 ou 503. |
| `app/db/__init__.py` | Package base de données. |
| `app/db/models.py` | Modèles SQLAlchemy des tables `documents`, `chunks` (texte, vecteur et modèle qui l'a produit), `conversations`, `messages`. Doivent rester identiques aux migrations (vérifié par `alembic check` en test). |
| `app/db/session.py` | Moteur et sessions PostgreSQL asynchrones, créés au premier usage ; `get_session` fournit une session par requête HTTP. |

## `ingestion/` — chaîne d'ingestion

Deux commandes : `fetch` (API Légifrance -> `data/`, seule étape réseau) puis `index` (`data/` -> vecteurs -> PostgreSQL, en reconstruisant tout l'index).

| Fichier | Rôle |
|---|---|
| `ingestion/__init__.py` | Package de l'ingestion. |
| `ingestion/cli.py` | Commandes `python -m ingestion.cli fetch` (télécharge les articles du périmètre) et `index` (reconstruit l'index avec `bge-m3`, environ une minute). |
| `ingestion/html_text.py` | Conversion du HTML Légifrance en alinéas de texte brut (paragraphes, sauts de ligne, liens, tableau ligne par ligne). |
| `ingestion/index.py` | `rebuild_index` : vectorise tous les articles, puis remplace tout l'index (`documents`, `chunks`) en une seule transaction ; l'API répond avec l'ancien index jusqu'à la fin. |
| `ingestion/legifrance.py` | Client de l'API Légifrance (PISTE) : un jeton OAuth par session, quelques requêtes à la fois, relances automatiques (429, 5xx, réseau) ; routes `tableMatieres` (sommaire) et `getArticle`. |
| `ingestion/code_travail.py` | Spécifique au Code du travail : `Article` (un article tel qu'indexé, avec son texte : en-tête, alinéas, note), parcours du sommaire, filtre du périmètre (L, R, D 122x à 124x, en vigueur), lecture d'un article brut (`parse_article`), téléchargement de l'instantané (`fetch`) et lecture de l'instantané (`index`). |

## `ui/` — interface

| Fichier | Rôle |
|---|---|
| `ui/__init__.py` | Package de l'interface. |
| `ui/chainlit_app.py` | Interface Chainlit : envoie la question à `POST /chat`, affiche la réponse en direct, les articles trouvés (étape dépliable « 6 articles du Code trouvés »), les sources cliquables, l'avertissement, le modèle, la durée et le coût. Aucune logique métier. Lancement : `cd ui && uv run chainlit run chainlit_app.py --port 8001`. |
| `ui/sse_client.py` | Lecture d'un flux Server-Sent Events (lignes `event:` / `data:`), séparée de Chainlit pour être testée sans lui. |
| `ui/chainlit.md` | Page d'accueil affichée par Chainlit (présentation, avertissement juridique). |
| `ui/.chainlit/config.toml` | Configuration de Chainlit : nom « DroitClair chatbot », interface en français, description, envoi de fichiers désactivé. Seul fichier versionné du dossier `.chainlit/` (le reste est généré). |
| `ui/.chainlit/translations/fr-FR.json` | Traduction française de Chainlit, versionnée pour une seule modification : retirer le préfixe « Utilisé » devant le nom des étapes. |
| `ui/public/theme.json` | Couleurs de l'interface (vert au lieu du rose par défaut), en clair et en sombre. |
| `ui/public/logo_light.svg`, `ui/public/logo_dark.svg` | Logo « DroitClair chatbot » (balance de la justice), pour les thèmes clair et sombre. |
| `ui/public/favicon.svg` | Icône de l'onglet du navigateur. |
| `ui/public/avatars/droitclair_chatbot.svg` | Avatar affiché à côté des réponses (nom de fichier = nom de l'assistant). |

## `infra/` — infrastructure

| Fichier | Rôle |
|---|---|
| `infra/docker-compose.yml` | Service `db` (PostgreSQL 16 + pgvector, port hôte 5433) et service `api` (profil `api`). |
| `infra/Dockerfile.api` | Image de l'API : dépendances via `uv`, migrations au démarrage, puis `uvicorn`. |
| `infra/initdb/01-create-test-db.sql` | Crée la base `chatbot_test` au premier démarrage du conteneur. |
| `infra/alembic/env.py` | Configuration d'Alembic : lit l'URL de la base dans les réglages, exécute les migrations en asynchrone. |
| `infra/alembic/script.py.mako` | Modèle utilisé pour générer une nouvelle migration. |
| `infra/alembic/versions/20261105_0001_initial_schema.py` | Migration 1 : extensions `vector` et `unaccent`, recherche plein texte `french_unaccent`, les 5 tables et leurs index. |
| `infra/alembic/versions/20261105_0002_nullable_embedding.py` | Migration 2 : `chunks.embedding` devient facultatif (rempli plus tard par l'étape d'embedding). |
| `infra/alembic/versions/20261109_0003_chunk_embedding_model.py` | Migration 3 : colonne `chunks.embedding_model`, le modèle qui a produit chaque vecteur. |
| `infra/alembic/versions/20261220_0004_simple_rebuild.py` | Migration 4 (ingestion simplifiée) : suppression de `documents.content_hash` et de la table `ingestion_runs` ; `chunks.embedding` et `embedding_model` redeviennent obligatoires. |

## `tests/`

| Fichier | Rôle |
|---|---|
| `tests/__init__.py`, `tests/unit/__init__.py`, `tests/integration/__init__.py` | Marqueurs de packages. |
| `tests/fakes.py` | Doublures de test partagées : `FakeEmbedder` (faux modèle d'embedding, sac de mots) et `FakeLLM` (réponse prédéfinie diffusée mot à mot), pour tester sans modèle ni API. |
| `tests/fixtures/legifrance/article_L1237-19.json` | Vraie réponse `getArticle` (champs réduits), utilisée sans appeler l'API. |
| `tests/unit/test_html_text.py` | Conversion HTML -> alinéas : paragraphes, `<br/>`, espace manquant après un lien, tableau de L1235-3. |
| `tests/unit/test_code_travail.py` | Filtre du périmètre, parcours du sommaire, lecture d'un article réel, texte indexé, téléchargement puis lecture de l'instantané avec une fausse API, instantané incomplet refusé. |
| `tests/unit/test_citations.py` | Détection des citations ([2], [1, 3], hors limites, texte entre crochets ignoré) et retrait des citations inexistantes. |
| `tests/unit/test_prompts_and_messages.py` | Construction du message envoyé au LLM, avec les sources numérotées. |
| `tests/unit/test_llm_clients.py` | Client compatible OpenAI face à de faux serveurs : OpenRouter (tokens et coût) et autre fournisseur (option standard, pas de coût), erreur HTTP, erreur en cours de flux. |
| `tests/unit/test_legifrance_client.py` | Client API avec un faux serveur : jeton, relances, erreurs. |
| `tests/integration/conftest.py` | Base de test réelle (`TEST_DATABASE_URL`, nom en `_test` obligatoire) : remise à zéro puis migrations. |
| `tests/integration/helpers.py` | Lance la commande Alembic contre la base de test ; fabrique de petits articles de test. |
| `tests/integration/test_schema.py` | `alembic check` : les modèles ORM correspondent au schéma créé par les migrations. |
| `tests/integration/test_chat_api.py` | `POST /chat` de bout en bout (base réelle, faux modèles) : ordre des événements, sources, enregistrement des messages, conversation réutilisée, erreur du LLM pendant la réponse. |
| `tests/integration/test_pipeline.py` | Chaîne complète sur une vraie base avec faux modèles : passages trouvés, réponse diffusée, sources citées, citation inexistante retirée, réponse sans citation signalée. |
| `tests/integration/test_index.py` | Reconstruction de l'index avec le faux modèle : un chunk vectorisé par article, remplacement complet de l'ancien index, dimension incorrecte refusée. |

## Configuration du dépôt

| Fichier | Rôle |
|---|---|
| `pyproject.toml` | Dépendances (groupes `ml` : sentence-transformers et torch, `ui` : Chainlit ; installés en local, absents de la CI), version de Python, configuration de ruff, mypy, pytest et Alembic. |
| `uv.lock` | Versions exactes de toutes les dépendances (généré par `uv`). |
| `.env.example` | Modèle du fichier `.env` : toutes les variables, sans secret. |
| `.gitignore` | Fichiers exclus de git : `.env`, `data/`, caches, `CLAUDE.md`, `.claude/`, fichiers générés par Chainlit (sauf `ui/.chainlit/config.toml` et la traduction française). |
| `.dockerignore` | Fichiers exclus de l'image Docker. |
| `.github/workflows/ci.yml` | CI GitHub Actions : lint et types, puis tests sur une base pgvector, sans les groupes `ml` et `ui` (modèles simulés). |
