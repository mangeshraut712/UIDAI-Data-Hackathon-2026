"""clean_column_names should copy the frame and keep cleaned names unique."""
import pandas as pd

from src.preprocessing.data_loader import clean_column_names


def test_clean_column_names_does_not_mutate_the_caller() -> None:
    original = pd.DataFrame({"User Name": [1], "Age": [20]})
    snapshot = list(original.columns)

    cleaned = clean_column_names(original)

    assert list(original.columns) == snapshot
    assert list(cleaned.columns) == ["user_name", "age"]
    assert cleaned.loc[0, "user_name"] == 1


def test_clean_column_names_suffixes_colliding_slugs() -> None:
    original = pd.DataFrame({"User Name": [1], "user_name": [2], "User-Name": [3], "!!!": [4]})
    cleaned = clean_column_names(original)
    assert list(cleaned.columns) == ["user_name", "user_name_2", "user_name_3", "column"]
    assert list(original.columns) == ["User Name", "user_name", "User-Name", "!!!"]
    assert cleaned.iloc[0].tolist() == [1, 2, 3, 4]


def test_clean_column_names_does_not_reuse_a_generated_suffix() -> None:
    cleaned = clean_column_names(pd.DataFrame({"a": [1], "A": [2], "a_2": [3]}))
    assert list(cleaned.columns) == ["a", "a_2", "a_2_2"]
    assert cleaned.columns.is_unique
    assert cleaned.iloc[0].tolist() == [1, 2, 3]


def test_clean_column_names_keeps_an_existing_suffix_unique_when_slugs_collide_later() -> None:
    cleaned = clean_column_names(pd.DataFrame({"a_2": [1], "a": [2], "A": [3]}))
    assert list(cleaned.columns) == ["a_2", "a", "a_3"]
    assert cleaned.columns.is_unique
    assert cleaned.iloc[0].tolist() == [1, 2, 3]
