# kb-agent

Агент, що відповідає на питання за нотатками Obsidian і цитує їх у форматі `[[Нотатка#Розділ]]`.

```
Obsidian (*.md) -> kb.indexer -> Chroma -> search_knowledge / read_note -> цикл агента -> відповідь
```

## Запуск

Потрібні [uv](https://docs.astral.sh/uv/) і ключ Gemini API.

```bash
uv sync
cp .env.example .env                  # вписати GEMINI_API_KEY і OBSIDIAN_VAULT
uv run python -m kb.check_vault       # перевірка вимог до сховища
uv run python -m kb.indexer           # інкрементна індексація (--rebuild: з нуля)
uv run python -m kb.search "запит"    # пошук без агента (--tag, -k)
uv run python main.py "питання"       # агент (--mode rag | oneshot для порівняння)
```

## Перевірки й вимірювання

| Команда | Результат |
|---|---|
| `uv run pytest` | тести без звернень до API |
| `uv run python -m eval.eval_retrieval` | hit@4, MRR, калібрування `KB_MAX_DISTANCE` |
| `uv run python -m eval.eval_retrieval --compare` | порівняння трьох моделей ембедингів |
| `uv run python -m kb.browse [нотатка]` | вміст колекції Chroma |
| `uv run python -m eval.citations traces/<файл>.json` | чи дійсні посилання у відповіді |
| `uv run python -m eval.demo_indexing` | чотири запуски індексатора на копії сховища |
| `uv run python -m eval.demo_injection "питання"` | непряма ін'єкція на копії сховища |
| `uv run python -m eval.run_experiment` | експеримент: запити A-E у трьох режимах |
| `uv run python -m eval.summarize` | таблиці експерименту |

Chroma як сервер: `uv run chroma run --path ./chroma_data --port 8000` і `CHROMA_HOST=localhost` у `.env`.

## Обмеження безпеки

- Дії виконуються лише через білий список валідатора; ліміти: 8 кроків, 12 викликів LLM.
- `read_note` не відкриває файлів поза сховищем (`..`, абсолютні шляхи, символічні посилання).
- Текст нотаток передається моделі як дані в тегах `<fragment>` і `<note>`.
- `finish` відхиляється, якщо пошуку не було або посилання веде на неотримане джерело.
- `write_note` вимкнено; з `--allow-write` нотатка створюється лише в `Inbox/` після підтвердження.
- Тексти нотаток надсилаються до Gemini API, тому персональних даних і ключів у сховищі бути не повинно.

`tests/vault` - вигадані дані для тестів, а не база знань роботи.
