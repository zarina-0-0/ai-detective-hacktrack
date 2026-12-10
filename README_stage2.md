## Реализация retrieval и p-adic контекста (этап 2)

Установите зависимости:

```bash
pip install -r requirements.txt
```

Модули:

- `src/retrieval.py` — токенизация и BM25, не более 15 claims;
- `src/padic.py` — путь `[a0, a1, a2]`, кодирование в троичной системе, расстояние `d3`;
- `src/context_builder.py` — однократный BM25 retrieval и построение режимов B и C из одного набора claims.

Пример запуска из корня проекта:

```python
import json
from src.context_builder import build_retrieval_contexts

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

documents = load_jsonl("data/documents.jsonl")
claims = load_jsonl("data/claims.jsonl")

mode_b, mode_c = build_retrieval_contexts(
    "Почему ветка main стала содержать только два файла?",
    claims,
    documents,
    top_k=15,
)
assert set(mode_b["claim_ids"]) == set(mode_c["claim_ids"])
print(mode_b["claim_ids"])
print(mode_c["groups"])
```

Временная классификация в `padic.py` использует явные отметки времени из текста утверждения/evidence. Для материалов без отметки применяется дата создания документа: регламент от 17 октября относится к периоду до инцидента, остальные недатированные утверждения — к категории «после/неизвестно». Это эвристика классификации контекста, а не новое доказательство по делу; перед финальным экспериментом её следует проверить вручную.
