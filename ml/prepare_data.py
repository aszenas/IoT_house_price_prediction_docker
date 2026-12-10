import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    TEST_SIZE,
    GROUP_COLUMN,
    FEATURES,
    TARGET
)


def load_data():
    """Load the original dataset."""
    df = pd.read_csv(RAW_DATA_PATH)

    print(f"Raw dataset shape: {df.shape}")

    return df


def clean_data(df):
    """Apply basic data cleaning rules."""
    df = df.copy()

    initial_count = len(df)

    # Remove fully duplicated records
    df = df.drop_duplicates()

    # Remove records with missing required values
    df = df.dropna(
        subset=FEATURES + [TARGET, GROUP_COLUMN, "date"]
    )

    # Keep supported property characteristics
    df = df[
        (df["price"] > 0) &
        (df["sqft_living"] > 0) &
        (df["bedrooms"] > 0) &
        (df["bedrooms"] <= 10) &
        (df["bathrooms"] > 0)
    ].copy()

    # Convert data types
    df["date"] = pd.to_datetime(
        df["date"],
        format="%Y%m%dT%H%M%S"
    )

    df["zipcode"] = df["zipcode"].astype(str)

    # Create a unique identifier for each dataset record
    df = df.reset_index(drop=True)
    df.insert(0, "sample_id", df.index + 1)

    print(f"Removed records: {initial_count - len(df)}")
    print(f"Cleaned dataset shape: {df.shape}")

    return df


def split_data(df):
    """Split data into train, validation, and test subsets."""

    # Training and temporary subsets
    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE
    )

    train_idx, temp_idx = next(
        splitter.split(df, groups=df[GROUP_COLUMN])
    )

    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    # Validation and test subsets
    validation_ratio = VALIDATION_SIZE / (
        VALIDATION_SIZE + TEST_SIZE
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=validation_ratio,
        random_state=RANDOM_STATE
    )

    val_idx, test_idx = next(
        splitter.split(
            temp_df,
            groups=temp_df[GROUP_COLUMN]
        )
    )

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    # Assign subset labels
    train_df["split_type"] = "train"
    val_df["split_type"] = "validation"
    test_df["split_type"] = "test"

    # Validate the split
    train_ids = set(train_df[GROUP_COLUMN])
    val_ids = set(val_df[GROUP_COLUMN])
    test_ids = set(test_df[GROUP_COLUMN])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    print("\nDataset split completed successfully.")
    print("No property ID overlap between subsets.")

    for name, subset in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Test", test_df)
    ]:
        percentage = len(subset) / len(df) * 100

        print(
            f"{name}: {len(subset)} records "
            f"({percentage:.2f}%)"
        )

    return train_df, val_df, test_df


def save_data(train_df, val_df, test_df):
    """Save processed datasets."""

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df.to_csv(
        PROCESSED_DATA_DIR / "train.csv",
        index=False
    )

    val_df.to_csv(
        PROCESSED_DATA_DIR / "validation.csv",
        index=False
    )

    test_df.to_csv(
        PROCESSED_DATA_DIR / "test.csv",
        index=False
    )

    print("\nProcessed datasets saved successfully.")


def main():
    df = load_data()
    df = clean_data(df)

    train_df, val_df, test_df = split_data(df)

    save_data(train_df, val_df, test_df)


if __name__ == "__main__":
    main()