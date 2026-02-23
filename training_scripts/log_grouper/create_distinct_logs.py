import pandas as pd
from pathlib import Path

def extract_unique_content(input_file: Path, output_file: Path, chunksize: int = 100_000):
    seen = set()
    header_written = False

    with output_file.open("w", encoding="utf-8", newline="") as out_f:
        for chunk in pd.read_csv(input_file, chunksize=chunksize):
            if "Content" not in chunk.columns:
                raise ValueError(f"'Content' column not found in {input_file.name}")

            chunk = chunk.drop_duplicates(subset=["Content"])
            chunk = chunk[~chunk["Content"].isin(seen)]

            if chunk.empty:
                continue

            seen.update(chunk["Content"])

            chunk.to_csv(out_f, index=False, header=not header_written)
            header_written = True

    print(f"[DONE] Wrote: {output_file}")


def main():
    data_root = Path("TODO\\master\\datasets\\full")  # Change this to your actual root folder
    pattern = "**/*_full.log_structured.csv"

    for input_file in data_root.glob(pattern):
        output_file = input_file.with_name(input_file.stem + "_distinct.csv")

        try:
            extract_unique_content(input_file, output_file)
        except Exception as e:
            print(f"[ERROR] Skipping {input_file}: {e}")


if __name__ == "__main__":
    main()
