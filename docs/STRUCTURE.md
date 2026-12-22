# Structure du code

> Description de chaque fichier de code **existant**, tenue à jour à chaque création ou suppression de fichier.

Dernière mise à jour : 22 décembre 2026 (historique des chargements : table `index_runs` et fichier `index_runs.json` à côté de `toc.json`, une entrée par `index`). Précédente, 20 décembre 2026 (simplification : ingestion en deux commandes `fetch` et `index` ; une seule table `articles`, sans migrations ni Alembic ; plus de `conversations` / `messages` ; dossiers à un seul fichier regroupés (`app/llm.py`, `app/db.py`, `app/retrieval.py`, `app/citations.py`, `app/chat.py`) ; `/health` dans `app/main.py` ; suppression de `app/cli.py` ; tests réduits aux nécessaires ; prompt système intégré à `app/pipeline.py`, dossier `app/prompts/` supprimé ; réponse Légifrance de test intégrée à `test_code_travail.py`, dossier `tests/fixtures/` supprimé).

## Vue d'ensemble

```
droitclair-rag-travail/
├── app/            API FastAPI (configuration, base de données, routes)
├── ingestion/      chaîne d'ingestion : API Légifrance -> data/ -> PostgreSQL
├── ui/             interface Chainlit, simple client de l'API
├── infra/          Docker (base de données, image de l'API)
├── tests/          tests unitaires et d'intégration
├── docs/           documentation (ce fichier, schéma et captures d'écran dans images/)
├── data/           instantanés téléchargés (non versionné)
└── .github/        intégration continue
```

## `app/` — API

| Fichier | Rôle |
|---|---|
| `app/__init__.py` | Marque le dossier comme package Python. |
| `app/main.py` | Crée l'application FastAPI (`create_app`) : route `POST /chat` et `GET /health` (200 si la base répond, 503 sinon) ; ferme le pool de connexions à l'arrêt. Point d'entrée : `uvicorn app.main:app`. |
| `app/chat.py` | `POST /chat` : répond à une question en flux SSE (événements `passages`, `token`, `sources`, `notice`, `done`, `error`). Rien n'est enregistré : chaque question est traitée indépendamment. Simple couche au-dessus de `app/pipeline.py` ; le modèle d'embedding est chargé à la première question. |
| `app/pipeline.py` | Orchestration d'une question : vectorise la question, cherche les passages les plus proches, construit les messages (prompt système `SYSTEM_PROMPT`, défini ici, puis les sources numérotées et la question), diffuse la réponse du LLM, vérifie les citations. Émet des événements (passages, morceaux de texte, résultat final) que `/chat` transmet en SSE. |
| `app/retrieval.py` | Recherche vectorielle pgvector : compare la question à tous les articles (similarité cosinus, sans index) et garde les plus proches, seulement parmi ceux vectorisés par le même modèle. |
| `app/citations.py` | Vérification des citations [n] (valides, inexistantes, réponse sans citation), retrait des citations inexistantes, texte d'avertissement. |
| `app/llm.py` | Interface `LLMClient` et ses types (message, morceau de réponse, tokens et coût, erreur) ; client générique pour toute API compatible OpenAI (OpenRouter par défaut, OpenAI, Mistral, Hugging Face…) : `/chat/completions` en flux SSE, tokens de chaque appel (et coût avec OpenRouter), erreurs nommant le fournisseur ; `create_llm_client` le construit à partir de `LLM_BASE_URL`, `LLM_API_KEY` et `LLM_MODEL`. |
| `app/embeddings.py` | Interface `Embedder` (texte -> vecteur) et son implémentation locale `SentenceTransformerEmbedder` (`bge-m3`, 1024 dimensions, GPU Apple détecté automatiquement). Partagée par l'ingestion (articles) et par l'API (questions). |
| `app/db.py` | Table `articles` (un article par ligne : numéro, titre, URL, date d'entrée en vigueur, texte indexé, vecteur et modèle qui l'a produit), recréée par `ingestion.cli index` ; table `index_runs` (une ligne par chargement : date, version du Code, nombre d'articles, modèle, appareil, dimension et précision des vecteurs (`float32`…), taille d'un vecteur, par article et totale en octets, durées), créée une fois puis conservée. C'est le schéma lui-même, sans migrations ; moteur et sessions PostgreSQL asynchrones, créés au premier usage. |
| `app/config.py` | Tous les réglages, lus depuis les variables d'environnement et `.env` (Pydantic Settings) : base de données, identifiants Légifrance, dossier `data/`, modèle d'embedding (nom, appareil, taille des lots), LLM, nombre de passages donnés au LLM. Seuls les réglages utilisés par le code y figurent. Une variable vide (`KEY=`) vaut « non définie ». |

## `ingestion/` — chaîne d'ingestion

Deux commandes : `fetch` (API Légifrance -> `data/`, seule étape réseau) puis `index` (`data/` -> vecteurs -> PostgreSQL, en reconstruisant tout l'index).

| Fichier | Rôle |
|---|---|
| `ingestion/__init__.py` | Package de l'ingestion. |
| `ingestion/cli.py` | Commandes `python -m ingestion.cli fetch` (télécharge les articles du périmètre) et `index` (reconstruit l'index avec `bge-m3`, environ une minute, et affiche le résumé du chargement). |
| `ingestion/html_text.py` | Conversion du HTML Légifrance en alinéas de texte brut (paragraphes, sauts de ligne, liens, tableau ligne par ligne). |
| `ingestion/index.py` | `rebuild_index` : vectorise tous les articles, supprime et recrée la table `articles` (`recreate_tables`), la remplit, puis enregistre le chargement dans `index_runs` (tailles mesurées par PostgreSQL), en une seule transaction ; l'API répond avec l'ancien index jusqu'à la fin. `append_to_history` ajoute ensuite le chargement validé à `index_runs.json`. |
| `ingestion/legifrance.py` | Client de l'API Légifrance (PISTE) : un jeton OAuth par session, quelques requêtes à la fois, relances automatiques (429, 5xx, réseau) ; routes `tableMatieres` (sommaire) et `getArticle`. |
| `ingestion/code_travail.py` | Spécifique au Code du travail : `Article` (un article lu dans l'instantané, avec son texte indexé : en-tête, alinéas, note), parcours du sommaire, filtre du périmètre (L, R, D 122x à 124x, en vigueur), lecture d'un article brut (`parse_article`), téléchargement de l'instantané (`fetch`) et lecture de l'instantané avec la version du Code (`index`). |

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
| `infra/Dockerfile.api` | Image de l'API : dépendances via `uv`, puis `uvicorn` (les tables sont créées au préalable par `ingestion.cli index`). |
| `infra/initdb/01-create-test-db.sql` | Crée la base `chatbot_test` au premier démarrage du conteneur. |

## `tests/`

| Fichier | Rôle |
|---|---|
| `tests/__init__.py`, `tests/unit/__init__.py`, `tests/integration/__init__.py` | Marqueurs de packages. |
| `tests/fakes.py` | Doublures de test partagées : `FakeEmbedder` (faux modèle d'embedding, sac de mots) et `FakeLLM` (réponse prédéfinie diffusée mot à mot), pour tester sans modèle ni API. |
| `tests/unit/test_html_text.py` | Conversion HTML -> alinéas : paragraphes, `<br/>`, espace manquant après un lien, tableau de L1235-3. |
| `tests/unit/test_code_travail.py` | Filtre du périmètre, parcours du sommaire, lecture d'un article réel, texte indexé, téléchargement puis lecture de l'instantané avec une fausse API, instantané incomplet refusé. |
| `tests/unit/test_citations.py` | Détection des citations ([2], [1, 3], hors limites, texte entre crochets ignoré) et retrait des citations inexistantes. |
| `tests/unit/test_prompts_and_messages.py` | Construction du message envoyé au LLM, avec les sources numérotées. |
| `tests/unit/test_llm_clients.py` | Client compatible OpenAI face à de faux serveurs : OpenRouter (tokens et coût) et autre fournisseur (option standard, pas de coût), erreur HTTP, erreur en cours de flux. |
| `tests/unit/test_legifrance_client.py` | Client API avec un faux serveur : jeton, relances, erreurs. |
| `tests/integration/conftest.py` | Base de test réelle (`TEST_DATABASE_URL`, nom en `_test` obligatoire) : schéma remis à zéro, puis table créée comme le fait `ingestion.cli index`. |
| `tests/integration/helpers.py` | Fabrique de petits articles de test. |
| `tests/integration/test_chat_api.py` | `POST /chat` de bout en bout (base réelle, faux modèles) : ordre des événements, passages, sources, texte final, erreur du LLM pendant la réponse. |
| `tests/integration/test_pipeline.py` | Chaîne complète sur une vraie base avec faux modèles : passages trouvés, réponse diffusée, sources citées, citation inexistante retirée, réponse sans citation signalée. |
| `tests/integration/test_index.py` | Reconstruction de l'index avec le faux modèle : chaque article enregistré avec son vecteur, remplacement complet de l'ancien index, chaque chargement enregistré dans `index_runs` sans effacer l'historique, et ajouté à `index_runs.json`, dimension incorrecte refusée. |

## Configuration du dépôt

| Fichier | Rôle |
|---|---|
| `pyproject.toml` | Dépendances (groupes `ml` : sentence-transformers et torch, `ui` : Chainlit ; installés en local, absents de la CI), version de Python, configuration de ruff, mypy et pytest. |
| `uv.lock` | Versions exactes de toutes les dépendances (généré par `uv`). |
| `.env.example` | Modèle du fichier `.env` : toutes les variables, sans secret. |
| `.gitignore` | Fichiers exclus de git : `.env`, `data/`, caches, `CLAUDE.md`, `.claude/`, fichiers générés par Chainlit (sauf `ui/.chainlit/config.toml` et la traduction française). |
| `.dockerignore` | Fichiers exclus de l'image Docker. |
| `.github/workflows/ci.yml` | CI GitHub Actions : lint et types, puis tests sur une base pgvector, sans les groupes `ml` et `ui` (modèles simulés). |
