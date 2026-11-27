# Источник данных (исходная заметка)

Файл `readme.md` в корне проекта содержал одну строку — ссылку на репозиторий:

```
https://github.com/radian-rises/artbench.git
```

Этот репозиторий — форк официального [liaopeiyuan/artbench](https://github.com/liaopeiyuan/artbench)
(ArtBench-10, статья [arXiv:2206.11404](https://arxiv.org/abs/2206.11404)).
Он склонирован в подпапку [`artbench/`](../artbench) (без `.git`, содержимое сохранено как есть).

Сам датасет в git **не лежит** — репозиторий содержит только код-обёртку и ссылки на файлы.
Как получить данные, описано в [основном README](../README.md) и в скрипте
[`scripts/download_artbench.py`](../scripts/download_artbench.py).

> Заметка перенесена сюда, чтобы освободить имя `README.md` для описания проекта:
> файловая система Windows не различает регистр, и `readme.md` / `README.md` — это один и тот же файл.
