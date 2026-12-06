# HSE MLOps 2026

`01_read_data.ipynb` читает `s3://mlops26-course-bucket/prepared/listings.csv` и при сбое использует локальную копию `data/train.csv`.

Для запуска положите рядом с ноутбуком `secretkeys.py` с выданными `KEY_ID` и `ACCESS_KEY`.

```bash
python -m pip install pandas boto3 jupyterlab
jupyter lab
```

Откройте ноутбук и выполните ячейки сверху вниз.
