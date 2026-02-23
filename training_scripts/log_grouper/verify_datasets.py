import pickle
from pathlib import Path

path = Path("preprocessed_grid_full.pkl")
with open(path, "rb") as f:
    data = pickle.load(f)

datasets = sorted(list(set(d["Dataset"] for d in data)))
print(f"Total Datasets in file: {len(datasets)}")
print(f"Datasets: {datasets}")
