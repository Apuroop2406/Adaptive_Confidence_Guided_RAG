"""Download every RAGBench configuration and split for local inspection."""

from pathlib import Path

from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset


DATASET_NAME = "rungalileo/ragbench"
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "ragbench"


def main() -> None:
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
	configs = get_dataset_config_names(DATASET_NAME)
	print(f"Dataset: {DATASET_NAME}")
	print(f"Configurations: {len(configs)}")

	for config in configs:
		splits = get_dataset_split_names(DATASET_NAME, config)
		for split in splits:
			print(f"Loading {config}/{split}...", flush=True)
			dataset = load_dataset(DATASET_NAME, name=config, split=split)
			output_path = OUTPUT_DIR / config / split
			dataset.save_to_disk(str(output_path))
			print(f"Saved {config}/{split}: {len(dataset)} rows -> {output_path}")

	print(f"Completed. Local dataset root: {OUTPUT_DIR}")


if __name__ == "__main__":
	main()