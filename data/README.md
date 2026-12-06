# Harbor dataset

`knowledge_base.json` is everything Harbor's chatbot is allowed to answer from
(apart from live National Weather Service alerts). If a fact is not in this
file, Harbor will not state it.

## Add or edit a document

1. Open `knowledge_base.json` and add an entry to `"documents"` (or edit one):

   ```json
   {
     "id": "power-safety",
     "title": "Generator safety during an outage",
     "body": "Run generators outdoors, at least 20 feet from windows and doors...",
     "keywords": ["generator", "carbon monoxide", "power outage safety"],
     "source": "Ready.gov",
     "url": "https://www.ready.gov/power-outages",
     "updated": "2026-11-13"
   }
   ```

   | Field | Required | Notes |
   |---|---|---|
   | `id` | yes | Unique. Lowercase letters, digits, `-` or `_`. Cannot start with `gap` or `nws`. |
   | `title` | yes | Shown to the user as the source title. |
   | `body` | yes | The text Harbor answers from. Up to 20,000 characters; split longer material. |
   | `keywords` | yes | Phrases a question might contain. Longer phrases score higher. |
   | `source` | no | Who the information comes from. Defaults to "Harbor curated guidance". |
   | `url` | no | Link shown with the source. Must start with `https://` or `http://`. |
   | `updated` | no | `YYYY-MM-DD`. Shown with the source so users can see how current it is. |
   | `broad` | no | `true` for the single catch-all overview used only when nothing else matches. |
   | `title_es`, `body_es`, `keywords_es` | no, but all three together | The Spanish version. Spanish questions are answered only from documents that have one. |

2. Check the file:

   ```
   python -m chat.knowledge check
   ```

   It lists every problem at once (duplicate ids, missing fields, bad dates, typos in field names).

3. Run the tests: `python -m pytest`

4. Commit and push. Render redeploys with the new dataset.

## Spanish (custom story 2)

Harbor detects a Spanish question (from `¿`, accents, or common Spanish words) and answers it from
`title_es` / `body_es`, matched with `keywords_es`. It does not machine-translate the English text:
the answer must come from Spanish source text so the grounding check (story 3) still applies.
Write Spanish keywords with or without accents; they are matched without them. When you edit a
`body`, update its `body_es` too. A document with no Spanish version is simply not used for
Spanish questions.

## Known questions (story 9)

`eval_questions.json` lists questions with what a correct answer looks like: the expected `source`
(a document id, or `gap` when Harbor should say it has no live source), the question type
(`intent`), the `language`, and phrases the answer must (`includes`) or must not (`excludes`)
contain. Every field but `question` is optional. Phrases ignore case, accents and punctuation.

```
python -m chat.evaluate             # pass/fail table and accuracy
python -m chat.evaluate --min 0.9   # exit 1 if accuracy is below 90%
```

Admins can run the same test from the **Accuracy test** card on the admin page. After changing the
dataset or retrieval, run it. When a fix makes more questions pass, raise `BASELINE_PASSED` in
`tests/test_evaluate.py` so the improvement is locked in.

## Cleaning (story 7)

Before validation, every document is cleaned by `chat/preprocess.py`: HTML tags and entities are
removed, Unicode and curly quotes are normalized, control characters and extra whitespace are
dropped, duplicate keywords are merged, and a document whose body repeats an earlier one is
removed. `python -m chat.knowledge check` lists anything cleaning changed. This applies to every
ingestion path, because they all load through `chat/knowledge.py`.

## How updates take effect

- **Locally:** Harbor notices the file changed and reloads it on the next question. No restart needed.
- **On Render:** the file ships with the code, so changes go live on the next deploy.
- **Bad file:** if the file fails validation, Harbor keeps the last good dataset and logs the problems. A typo cannot empty the chatbot.

To use a different file, set `HARBOR_KB_PATH`.

## For other stories

`chat/knowledge.py` exposes `knowledge_base.reload()`, `knowledge_base.replace(documents)` and
`knowledge_base.status()`. The admin clear/reload buttons (story 11) and ingestion pipelines
(stories 6 and 7) can call these instead of writing their own loader. `replace()` runs the same
validation as the file.

## Ingesting documents (story 6)

Instead of writing JSON by hand, you can ingest documents two ways. Both clean the
text (story 7), check it (story 5), save it into `knowledge_base.json`, and reload,
so the next question can use it.

**1. File upload** — `.txt`, `.md`, `.html` or `.json`:

```
python -m chat.ingest file examples/generator-safety.md
```

A markdown heading (or a short first line) becomes the title. A `.json` file can hold
one document, a list, or `{"documents": [...]}`.

**2. Web page scraping** — any public page:

```
python -m chat.ingest url https://www.ready.gov/power-outages
```

Harbor keeps the page's main text (skipping menus, headers, footers and scripts),
records the site as the source and links back to the page.

Both commands accept `--keywords "a, b"` to add search keywords and `--dry-run` to
preview without saving. Both methods are also on the admin page
(`/admin/knowledge-base`, needs `HARBOR_ADMIN_PASSWORD`).

Notes:

- Ingesting a document with an existing id replaces it, so re-importing an updated page updates it.
- Long text is split into parts of about 6,000 characters, each retrievable and cited on its own.
- On Render's free plan, files written by the running app are lost on redeploy. To keep
  ingested documents, run the command locally and commit `knowledge_base.json`.
