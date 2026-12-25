# RAG и TableRAG на MultiHiertt

Когда числа разбросаны по нескольким таблицам, обычному RAG может не хватить найденных строк. TableRAG умеет искать повторно и выполнять SQL-запросы по полным таблицам. На 60 вопросах по финансовым отчётам проверяем, как это влияет на точность ответов и расход токенов.

## 1. Установите зависимости

Нужны Python 3.12 и [uv](https://docs.astral.sh/uv/). Выполняйте команды из папки с `pyproject.toml`.

```bash
uv sync --locked --extra tablerag
```

## 2. Проверьте сохранённые ответы

Для этого шага не нужны ключ API и сам датасет.

```bash
uv run --no-sync python multihiertt_experiment.py score \
  results/multihiertt-validation-2026-12-09.jsonl --protocol data/multihiertt/validation.json
```

В поле `correct` должно быть 33 у RAG (`B`) и 38 у TableRAG (`D`). Если хотите только проверить результаты, на этом можно остановиться.

## 3. Скачайте данные и соберите индекс

Первая команда скачает `train.json` и `dev.json` из [MultiHiertt](https://github.com/psunlpgroup/MultiHiertt#dataset). Вторая соберёт индекс в SQLite. При первом запуске загрузятся модели поиска.

```bash
uv run --no-sync python download_data.py
uv run --no-sync python multihiertt_data.py data/multihiertt/train.json \
  --protocol data/multihiertt/validation.json --database data/multihiertt/validation-index.sqlite
```

## 4. Укажите ключ AllTokens

Скопируйте шаблон `.env.example`. Если у вас уже есть `.env`, пропустите эту команду.

```bash
cp -n .env.example .env
```

Впишите ключ в `ALLTOKENS_API_KEY` и проверьте, что в `.env` указано `ALLTOKENS_MODEL=qwen/qwen3.7-flash`.

## 5. Запустите сравнение

Запросы к AllTokens платные. Модель получит вопросы и фрагменты отчётов. Скрипт проверяет порог в 18 ₽ перед каждым запросом. С учётом параллельных запросов сумма может оказаться выше.

```bash
uv run --no-sync python multihiertt_experiment.py run \
  --protocol data/multihiertt/validation.json --database data/multihiertt/validation-index.sqlite \
  --output results/reproduction.jsonl --budget-rub 18 --workers 4
```

Скрипт сохранит ответы в `results/reproduction.jsonl` и выведет метрики. Если запуск прервался, повторите команду с флагом `--resume`.
