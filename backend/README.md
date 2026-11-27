# LectureNotes — backend

API FastAPI qui transcrit un enregistrement de cours et génère des notes structurées avec Claude.
**Toutes les clés API vivent ici** (dans `backend/.env`), jamais dans l'extension.

## Installation (local)

Prérequis : Python 3.11+ et ffmpeg (`brew install ffmpeg` sur macOS, `sudo apt install ffmpeg` sur Linux,
`winget install ffmpeg` sur Windows).

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # puis remplis les clés
```

Variables indispensables dans `.env` : `EXTENSION_TOKEN`, `OPENAI_API_KEY` (ou `GROQ_API_KEY` avec
`TRANSCRIPTION_PROVIDER=groq`), `ANTHROPIC_API_KEY`. Les autres ont des valeurs par défaut (voir `.env.example`).

## Lancer

```bash
uvicorn app.main:app --reload --port 8000
```

Documentation interactive : http://127.0.0.1:8000/docs

## Tester sans l'extension

```bash
python scripts/try_file.py cours.m4a --subjects "Economics,Political science" --out notes.md
python scripts/try_file.py cours.m4a --server http://127.0.0.1:8000      # passe par l'API
```

Options : `--subject "Economics"` (au lieu de `auto`), `--language en` (langue parlée, accélère et fiabilise
Whisper), `--notes-language French`, `--save-transcript transcript.json`.

## Tests

```bash
python -m pytest -q
```

Les appels aux API (OpenAI/Groq, Anthropic) sont simulés : les tests ne coûtent rien.

## Routes

Toutes sauf `/health` exigent le header `X-Extension-Token`.

| Méthode | Route | Entrée | Sortie |
|---|---|---|---|
| GET | `/health` | — | `{"status": "ok"}` |
| POST | `/transcribe` | multipart : `file`, `language?` | `{"text", "segments": [{"start","end","text"}], "duration"}` |
| POST | `/notes` | JSON : `transcript` (texte ou liste de segments), `subjects`, `subject` (`"auto"` ou nom), `notes_language?` | `{"subject", "title", "notes_markdown"}` |
| POST | `/process` | multipart : `file`, `language?`, `subjects` (tableau JSON ou liste séparée par des virgules), `subject`, `notes_language?` | union des deux réponses |

En cas d'erreur : `{"error": {"code": "...", "message": "message lisible en français"}}`
(ex. `unauthorized`, `unsupported_format`, `transcription_quota`, `anthropic_quota`, `anthropic_unavailable`).

## Fonctionnement

1. **Découpage** (`transcription.py`) : ffmpeg découpe l'audio en segments de 10 min (chevauchement 5 s),
   ré-encodés en MP3 mono 32 kbit/s (~2,4 Mo / 10 min, bien sous la limite de 25 Mo des API).
2. **Transcription** : chaque segment est envoyé (3 en parallèle) à Whisper en `verbose_json` ; les horodatages
   sont recalés et les doublons de la zone de chevauchement supprimés.
3. **Notes** (`notes.py`) : la transcription horodatée `[mm:ss]` est envoyée à Claude (`ANTHROPIC_MODEL`,
   défaut `claude-sonnet-5-5`) qui répond en JSON validé par un schéma. Au-delà de `MAX_TRANSCRIPT_CHARS`
   (~10 h de cours), le texte est résumé par blocs puis fusionné.
