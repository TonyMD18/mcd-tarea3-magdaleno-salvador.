# Unit Testing para Ciencia de Datos: Tarea 3

**Autor:** Salvador Magdaleno

Pruebas unitarias para dos clases de utilidades: `MetricsUtils` (NumPy) y `FeatureEncoder` (pandas).

## Estructura

- `src/metrics_utils.py`: métricas de regresión y clasificación.
- `src/feature_encoder.py`: codificación de categorías y agrupación por intervalos.
- `src/mutants/metrics_utils_m1.py`: versión con un error introducido a propósito. No editar.
- `tests/test_metrics_utils.py`: 9 pruebas de métricas.
- `tests/test_feature_encoder.py`: 9 pruebas de codificación.

## Instalación en macOS

Desde la raíz del repositorio:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

## Ejecutar las pruebas

```bash
./.venv/bin/python -m unittest discover -v
```

En modo normal, las **18 pruebas pasan**.

## Prueba de mutación

```bash
MCD_MUTANT=1 ./.venv/bin/python -m unittest tests.test_metrics_utils -v
```

- **Prueba que falló:** `test_mae_basic_case`. Esperaba `1.0`, pero el mutante devolvió aproximadamente `0.333333`.
- **Error detectado:** `mae` usa `np.mean(a - b)` sin aplicar `np.abs` a cada diferencia antes de promediarla. Por eso las diferencias positivas y negativas se compensan.