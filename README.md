# AI Detective — HackTrack

Учебный прототип для сравнения трёх способов подачи контекста одной языковой модели.

## Структура

- `data/` — цифровое досье: документы, атомарные утверждения, вопросы и эталонная проверка.
- `prompts/system_prompt.txt` — строгая инструкция модели.
- `src/retrieval.py` — BM25 retrieval.
- `src/padic.py` — p-adic разметка, кодирование и группировка.
- `src/context_builder.py` — построение контекста режимов A, B и C.
- `src/schemas.py` — Pydantic-схема ответа и проверка ссылок на evidence.
- `src/llm.py` — адаптер модели, OpenAI provider и offline MockProvider.
- `tests/` — автоматические тесты.
- `results/` — сюда будут сохраняться ответы и метрики экспериментов.

## Установка в PyCharm

Откройте корневую папку проекта в PyCharm. Создайте виртуальное окружение (Python 3.10+), затем откройте Terminal в PyCharm и выполните:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## Три режима контекста

- **A** — полный набор документов и claims (`build_mode_a_context`).
- **B** — BM25 top-15 claims плоским списком.
- **C** — те же самые BM25 top-15 claims, сгруппированные по p-adic путям.

B и C строятся одной операцией retrieval, поэтому набор `claim_id` в них совпадает.

## Проверка LLM без API-ключа

Для разработки и тестов используйте `MockProvider`. Он не обращается к сети:

```python
import json
from src.llm import MockProvider, run_llm
from src.context_builder import build_mode_a_context


def load_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


documents = load_jsonl("data/documents.jsonl")
claims = load_jsonl("data/claims.jsonl")
questions = load_jsonl("data/questions.jsonl")
context = build_mode_a_context(documents, claims)
answer = run_llm(questions[0]["question"], context, provider=MockProvider())
print(answer.model_dump())
```

MockProvider возвращает заранее заданный тестовый ответ. Это проверяет pipeline и валидацию, но не является экспериментальным ответом настоящей LLM.

## Подключение настоящей модели

1. Скопируйте `.env.example` в файл `.env` в корне проекта.
2. В `.env` укажите собственный `OPENAI_API_KEY` и при необходимости `OPENAI_MODEL`.
3. Не добавляйте `.env` в Git: он уже включён в `.gitignore`.
4. Вызовите `run_llm(question, context)` без параметра `provider` — будет использован OpenAIProvider.

API-ключ не следует отправлять в чат, коммитить в GitHub или помещать в отчёт.

## Валидация ответа

Ответ модели должен быть JSON-объектом с полями `answer`, `status`, `confidence`, `evidence_ids`, `counterevidence_ids`, `explanation`. Проверяются диапазон confidence, допустимый статус, обязательные доказательства для `both`, отсутствие категоричного ответа при `insufficient`, а также то, что все указанные claim_id присутствуют в контексте конкретного режима.

## Тесты

```bash
python -m pytest -q
```

Сейчас тесты покрывают BM25/p-adic основу, корректность схемы ответа, неизвестные evidence ID, некорректный JSON, статус both/insufficient и отсутствие API-ключа.
