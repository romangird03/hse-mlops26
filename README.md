# HSE MLOps 2026

Проект предсказывает цену объявления (`price`). Данные читаются из
`s3://mlops26-course-bucket/prepared/listings.csv`. Март используется для
обучения, июнь - для валидации, сентябрь - для теста.

- `01_training.ipynb` - обучение и оценка модели.
- `02_pipeline.ipynb` - обучение, сохранение и загрузка sklearn Pipeline.
- `train.py` - обучение в Docker и сохранение `model.pkl` в общий volume.
- `app.py` - FastAPI с `POST /predict`.

## Запуск

В терминале задайте выданные `AWS_ACCESS_KEY_ID` и
`AWS_SECRET_ACCESS_KEY`, затем запустите Compose. Пример для zsh:

```zsh
read -rs 'AWS_ACCESS_KEY_ID?Введите ID ключа S3: '
printf '\n'
read -rs 'AWS_SECRET_ACCESS_KEY?Введите секретный ключ S3: '
printf '\n'
export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
docker compose up --build
```

После завершения `train` с кодом `0` и запуска API выполните в другом терминале:

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.51,
    "longitude": -0.13,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

API возвращает JSON с полем `predicted_price`.

## Запуск ноутбуков

Из корня репозитория установите зависимости командой
`python -m pip install -r requirements.txt jupyterlab`.

Задайте `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в терминале
и из него же запустите `python -m jupyterlab`.

Откройте `01_training.ipynb` или `02_pipeline.ipynb` и выполните
все ячейки сверху вниз.

## ДЗ 2

Установите зависимости из корня репозитория:

```bash
python -m pip install -r requirements.txt jupyterlab mlflow pytest httpx streamlit
```

- **MLflow.** Передайте ключи S3 через окружение, как описано выше.
  Из того же терминала запустите `python -m jupyterlab` и выполните
  `03_mlflow.ipynb` сверху вниз. Ноутбук сравнивает модели с 50 и 100
  деревьями по MAE на сентябрьской выборке.
- **Тесты и CI.** Локальный запуск — `python -m pytest -q`.
  GitHub Actions запускает тесты при push и открытии PR.
- **Streamlit.** Запустите `python -m streamlit run streamlit_app.py`.
  Загрузите `examples/baseline.csv` как базовую выборку и
  `examples/new.csv` как новую. На странице появятся статистика и два графика