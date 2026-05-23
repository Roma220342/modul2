# Модуль 2 — Варіант 4: Аналіз ДТП (UK 2022)

**Студент:** (ваше ім'я)  
**Датасет:** DfT Road Casualty Statistics UK 2022  
**Джерело:** https://www.kaggle.com/datasets/juhibhojani/road-accidents-data-2022

## Структура проєкту

```
module2_dtp/
├── data/
│   ├── raw/          ← вихідний CSV (source.csv)
│   └── processed/    ← очищений clean.csv + clean_info.json
├── artifacts/
│   ├── figures/      ← 4 графіки (PNG)
│   └── reports/      ← report.md
├── src/
│   └── analysis.py   ← головний скрипт
└── README.md
```

## Встановлення залежностей

```bash
pip install pandas numpy matplotlib
```

## Запуск

```bash
# Всі етапи одразу (рекомендовано)
python src/analysis.py all

# Або поетапно:
python src/analysis.py collect   # перевірити датасет
python src/analysis.py clean     # очистити дані
python src/analysis.py viz       # побудувати графіки
python src/analysis.py report    # згенерувати звіт
```

## Результати

- `data/processed/clean.csv` — очищений датасет
- `artifacts/figures/fig1_age_distribution.png` — розподіл віку
- `artifacts/figures/fig2_age_vs_imd.png` — вік vs соціальний індекс
- `artifacts/figures/fig3_class_severity_bar.png` — клас × тяжкість
- `artifacts/figures/fig4_top10_vehicle_type.png` — топ-10 типів ТЗ
- `artifacts/reports/report.md` — повний звіт
