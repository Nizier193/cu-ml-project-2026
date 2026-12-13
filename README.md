# Одна работа или разные

По двум фрагментам 96×96 решаем, вырезаны ли они из одной картины (`y = 1`) или из разных
(`y = 0`). Пары сравниваем внутри одного стиля, иначе стиль подсказывает ответ. Метрика ROC-AUC.

![Итог](presentation_figs/final_comparison.png)

## Результат

| Модель | ROC-AUC на тесте |
|---|---|
| LightGBM на 25 ручных признаках | 0,9428 |
| Сиамская CNN, pretrained ResNet18 | **0,9743** |

## Что внутри

- `notebooks/eda_artbench.ipynb` — разведочный анализ данных.
- `notebooks/model_selection.ipynb` — ручные признаки и выбор модели.
- `experiments/` — итерации CNN и TripletLoss, у каждой ноутбук и результаты.
- `experiments.md` — журнал всех итераций.
- `review.md` — ML-ревью и контекст для презентации.
- `presentation.md` и `presentation_figs/` — драфт презентации.

## Данные

ArtBench-10: 60 000 работ 256×256, 10 стилей. Скачивание и распаковка в `data/artbench10_256/`:

```bash
python scripts/download_artbench.py --workers 8
```

Нужны numpy, pandas, matplotlib, seaborn, scikit-learn, opencv, lightgbm, pyarrow, PIL. CNN и
TripletLoss считались на GPU в Colab, локально нужен torch.

![Что видит модель](presentation_figs/features_example.png)
