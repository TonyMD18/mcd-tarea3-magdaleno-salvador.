import unittest

import pandas as pd
import pandas.testing as pdt

from src.feature_encoder import FeatureEncoder


def make_sample_df() -> pd.DataFrame:
    """Create a small DataFrame for testing.

    It contains a categorical column, a numeric column and a text column
    that must remain untouched by the encoders.
    """
    return pd.DataFrame(
        {
            "city": ["SCL", "LPZ", "SCL", "BOG"],
            "age": [17, 34, 70, 45],
            "name": ["Alice", "Bob", "Carol", "Dan"],
        }
    )


class TestFeatureEncoder(unittest.TestCase):
    """Test suite for FeatureEncoder class."""

    def test_example_one_hot_with_assert_frame_equal(self):
        """Ejemplo de test usando pandas.testing.assert_frame_equal().

        Compara el DataFrame completo: valores, índices, nombres y tipos de
        columna. Es la forma correcta de comparar salidas de pandas.
        """
        df = pd.DataFrame({"color": ["red", "blue", "red"], "n": [1, 2, 3]})
        encoder = FeatureEncoder()

        result = encoder.one_hot(df, "color")

        expected = pd.DataFrame(
            {
                "n": [1, 2, 3],
                "color_blue": [0, 1, 0],
                "color_red": [1, 0, 1],
            }
        )
        pdt.assert_frame_equal(result, expected)

    def test_example_label_encode_with_assert_series_equal(self):
        """Ejemplo de test usando pandas.testing.assert_series_equal().

        Verifica valores, índice, nombre y dtype de la Serie devuelta.
        """
        df = pd.DataFrame({"size": ["M", "S", "L", "M"]})
        encoder = FeatureEncoder()

        result = encoder.label_encode(df, "size", mapping={"S": 0, "M": 1, "L": 2})

        expected = pd.Series([1, 0, 2, 1], name="size_code", dtype="int64")
        pdt.assert_series_equal(result, expected)

    def test_one_hot_creates_one_column_per_category(self):
        """Verifica que one_hot reemplaza city por columnas indicadoras."""
        df = make_sample_df()
        encoder = FeatureEncoder()

        result = encoder.one_hot(df, "city")

        self.assertNotIn("city", result.columns)

        indicator_columns = ["city_BOG", "city_LPZ", "city_SCL"]
        for column in indicator_columns:
            self.assertIn(column, result.columns)

        row_totals = result[indicator_columns].sum(axis=1).tolist()
        self.assertEqual(row_totals, [1, 1, 1, 1])

    def test_one_hot_raises_keyerror_for_unknown_column(self):
        """Verifica que one_hot rechaza una columna inexistente."""
        df = make_sample_df()
        encoder = FeatureEncoder()

        with self.assertRaises(KeyError):
            encoder.one_hot(df, "country")


    def test_label_encode_assigns_codes_in_sorted_order(self):
        """Verifica que los códigos se asignan por orden alfabético."""
        df = make_sample_df()
        encoder = FeatureEncoder()

        result = encoder.label_encode(df, "city")
        expected = pd.Series([2, 1, 2, 0], name="city_code", dtype="int64")

        pdt.assert_series_equal(result, expected)

    def test_label_encode_raises_valueerror_for_unseen_category(self):
        """Verifica que label_encode rechaza un mapeo incompleto."""
        df = make_sample_df()
        encoder = FeatureEncoder()
        mapping = {"SCL": 0, "LPZ": 1}

        with self.assertRaises(ValueError):
            encoder.label_encode(df, "city", mapping=mapping)



    def test_bin_numeric_assigns_expected_labels(self):
        """Verifica las etiquetas de edad y conserva las columnas originales."""
        df = make_sample_df()
        encoder = FeatureEncoder()

        result = encoder.bin_numeric(
            df,
            col="age",
            edges=[0, 18, 65, 120],
            labels=["young", "adult", "senior"],
        )

        self.assertIn("age_bin", result.columns)
        self.assertEqual(
            list(result["age_bin"]),
            ["young", "adult", "senior", "adult"],
        )
        for column in df.columns:
            self.assertIn(column, result.columns)


    def test_bin_numeric_raises_typeerror_for_non_numeric_column(self):
        """Verifica que bin_numeric rechaza una columna de texto."""
        df = make_sample_df()
        encoder = FeatureEncoder()

        with self.assertRaises(TypeError):
            encoder.bin_numeric(df, col="name", edges=[0, 1], labels=["x"])


    def test_bin_numeric_does_not_modify_original_dataframe(self):
        """Verifica que bin_numeric no modifica el DataFrame original."""
        df = make_sample_df()
        original = df.copy()
        encoder = FeatureEncoder()

        encoder.bin_numeric(
            df,
            col="age",
            edges=[0, 18, 65, 120],
            labels=["young", "adult", "senior"],
        )

        pdt.assert_frame_equal(df, original)
        self.assertNotIn("age_bin", df.columns)

if __name__ == "__main__":
    unittest.main()
