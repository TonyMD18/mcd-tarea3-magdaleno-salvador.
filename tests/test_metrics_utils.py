import os
import unittest

import numpy as np
import numpy.testing as npt

# A3 (mutación): con la variable de entorno MCD_MUTANT=1 la suite corre contra
# la versión con bug plantado. Al menos uno de sus tests debe fallar en ese modo.
if os.environ.get("MCD_MUTANT") == "1":
    from src.mutants.metrics_utils_m1 import MetricsUtils
else:
    from src.metrics_utils import MetricsUtils


class TestMetricsUtils(unittest.TestCase):
    """Test suite for MetricsUtils class."""

    def test_example_rmse_with_assert_allclose(self):
        """Ejemplo de test usando numpy.testing para un valor de punto flotante.

        numpy.testing.assert_allclose() también sirve para escalares y evita
        problemas de redondeo como 0.1 + 0.2 != 0.3.
        """
        metrics = MetricsUtils()
        y_true = [3.0, -0.5, 2.0, 7.0]
        y_pred = [2.5, 0.0, 2.0, 8.0]

        result = metrics.rmse(y_true, y_pred)

        # errores: 0.5, -0.5, 0, -1  ->  cuadrados: 0.25, 0.25, 0, 1  -> media 0.375
        expected = np.sqrt(0.375)
        npt.assert_allclose(result, expected, rtol=1e-7)

    def test_example_confusion_matrix_with_assert_array_equal(self):
        """Ejemplo de test usando numpy.testing.assert_array_equal() para arrays enteros.

        Para matrices de conteos no hay error de punto flotante, por lo que se
        usa assert_array_equal (igualdad exacta) en vez de assert_allclose.
        """
        metrics = MetricsUtils()
        y_true = ["cat", "dog", "cat", "cat", "dog"]
        y_pred = ["cat", "dog", "dog", "cat", "cat"]

        result = metrics.confusion_matrix(y_true, y_pred, labels=["cat", "dog"])

        # filas = real, columnas = predicho
        expected = np.array([[2, 1],
                             [1, 1]])
        npt.assert_array_equal(result, expected)

    

    def test_rmse_raises_for_length_mismatch(self):
        """Verifica que RMSE rechaza listas de distinto tamaño."""
        metrics = MetricsUtils()
        y_true = [1, 2, 3]
        y_pred = [1, 2]

        with self.assertRaises(ValueError):
            metrics.rmse(y_true, y_pred)

    def test_mae_basic_case(self):
        """Verifica el error absoluto medio con errores de signos distintos."""
        metrics = MetricsUtils()
        y_true = [1, 2, 3]
        y_pred = [2, 2, 1]

        result = metrics.mae(y_true, y_pred)

        # Errores absolutos: 1, 0 y 2. Su promedio es 1.0.
        npt.assert_allclose(result, 1.0, rtol=1e-7)



    def test_mae_is_zero_for_identical_inputs(self):
        """Verifica que el MAE es cero cuando las predicciones son exactas."""
        metrics = MetricsUtils()
        values = [1, 2, 3]

        result = metrics.mae(values, values)

        self.assertAlmostEqual(result, 0.0)


    def test_accuracy_basic_case(self):
        """Verifica que accuracy devuelve la proporción de aciertos."""
        metrics = MetricsUtils()
        y_true = [0, 1, 1, 0]
        y_pred = [0, 1, 0, 0]

        result = metrics.accuracy(y_true, y_pred)

        self.assertAlmostEqual(result, 0.75)
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_accuracy_raises_for_empty_inputs(self):
        """Verifica que accuracy rechaza dos listas vacías."""
        metrics = MetricsUtils()

        with self.assertRaises(ValueError):
            metrics.accuracy([], [])

    def test_confusion_matrix_rows_are_true_labels(self):
        """Verifica que las filas representan los valores reales."""
        metrics = MetricsUtils()
        y_true = [0, 0, 1]
        y_pred = [1, 1, 1]

        result = metrics.confusion_matrix(y_true, y_pred, labels=[0, 1])
        expected = np.array([[0, 2], [0, 1]])

        npt.assert_array_equal(result, expected)
        self.assertEqual(result.sum(), len(y_true))

    def test_confusion_matrix_raises_for_unknown_label(self):
        """Verifica que la matriz rechaza una etiqueta desconocida."""
        metrics = MetricsUtils()
        y_true = ["a", "b"]
        y_pred = ["a", "c"]

        with self.assertRaises(ValueError):
            metrics.confusion_matrix(y_true, y_pred, labels=["a", "b"])


if __name__ == "__main__":
    unittest.main()
