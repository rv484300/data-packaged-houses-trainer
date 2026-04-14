# houses_trainer_package

Paquete de data science para el challenge *House Prices - Advanced Regression Techniques* (Kaggle), usando un ensemble de **Random Forest + Gradient Boosting**.

## Estructura

```
data-packaged-houses-trainer/
├── setup.py
├── requirements.txt
├── MANIFEST.in
├── Makefile
├── trainer/
│   ├── __init__.py
│   ├── data.py            # Carga de CSVs
│   ├── preprocessing.py   # Imputación + label encoding
│   ├── model.py           # RF, GB y EnsembleRegressor
│   ├── trainer.py         # Pipeline de entrenamiento y evaluación
│   └── main.py            # CLI: houses-train / houses-predict
└── artifacts/             # (generado) modelo + submission.csv
```

## Datos

Por defecto lee de `../data-houses-kaggle-competition/data/` (`train.csv`, `test.csv`).

## Instalación

```bash
make install        # pip install -e .
```

## Uso

```bash
# Entrenar + generar submission
houses-train

# Con carpeta de datos / salida custom
houses-train --data-dir /ruta/a/data --output-dir ./artifacts

# Predecir con un modelo ya entrenado
houses-predict --model artifacts/ensemble.joblib
```
