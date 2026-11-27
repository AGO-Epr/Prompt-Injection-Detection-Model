
import pandas as pd
from datasets import load_dataset
from pathlib import Path

print("Downloading S-Labs dataset...")

# Download the dataset
dataset = load_dataset(
    "S-Labs/prompt-injection-dataset",
    split="train"
)

# Convert to DataFrame
external_df = dataset.to_pandas()

# Keep only the required columns
external_df = external_df[["text", "label"]]

# Clean the data
external_df = external_df.dropna()
external_df["text"] = external_df["text"].astype(str).str.strip()
external_df["label"] = external_df["label"].astype(int)

external_df = external_df[external_df["text"] != ""]

# Remove duplicate examples
external_df = external_df.drop_duplicates(subset=["text"])

# Load existing hard examples only if the file is valid
hard_file = Path("hard_examples.csv")

if hard_file.exists() and hard_file.stat().st_size > 0:
    try:
        existing_df = pd.read_csv(hard_file)

        if {"text", "label"}.issubset(existing_df.columns):
            existing_df = existing_df[["text", "label"]]
            print("Existing hard examples loaded:", len(existing_df))
        else:
            existing_df = pd.DataFrame(columns=["text", "label"])

    except pd.errors.EmptyDataError:
        existing_df = pd.DataFrame(columns=["text", "label"])
else:
    existing_df = pd.DataFrame(columns=["text", "label"])

# Combine datasets
combined_df = pd.concat(
    [existing_df, external_df],
    ignore_index=True
)

# Clean and deduplicate
combined_df = combined_df.dropna(subset=["text", "label"])
combined_df["text"] = combined_df["text"].astype(str).str.strip()
combined_df = combined_df[combined_df["text"] != ""]
combined_df = combined_df.drop_duplicates(subset=["text"])

# Save output
combined_df.to_csv("hard_examples_combined.csv", index=False)

print("\nDataset generated successfully!")
print("Total examples:", len(combined_df))
print("\nLabel distribution:")
print(combined_df["label"].value_counts())
print("\nSaved as hard_examples_combined.csv")
