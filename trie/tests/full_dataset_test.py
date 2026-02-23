import os
import pandas as pd
import time
from glob import glob
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from LogTemplateMatcher import LogTemplateMatcher

def get_dataset_paths(root_folder):
    """
    Returns list of (dataset_name, log_file_path, template_csv_path).
    """
    paths = []
    for log_path in glob(os.path.join(root_folder, '*', '*.log_structured.csv')):
        name = os.path.basename(log_path).replace('.log_structured.csv', '')
        tmpl = os.path.join(os.path.dirname(log_path), f'{name}.log_templates.csv')
        if os.path.isfile(tmpl):
            paths.append((name, log_path, tmpl))
        else:
            print(f"Warning: Missing template for {name}")
    return paths


def _init_row_worker(template_list, template_map):
    global matcher, tmpl_map
    matcher = LogTemplateMatcher(template_list)
    tmpl_map = template_map


def _process_row(args):
    content, eid = args
    found = matcher.match(content)
    expected = tmpl_map.get(eid)
    return (expected, found, content) if expected != found else None


def process_single_dataset(name, log_file, template_file, chunksize, row_workers):
    """
    Process one dataset: times per-dataset, per-chunk, returns summary.
    """
    dataset_start = time.perf_counter()
    # load templates
    tmpl_df = pd.read_csv(template_file)
    tmpl_map = dict(zip(tmpl_df['EventId'], tmpl_df['EventTemplate']))
    tmpl_list = tmpl_df['EventTemplate'].tolist()

    total_rows = 0
    total_mismatches = 0

    print(f"Dataset {name} | Rows workers: {row_workers}")
    with ProcessPoolExecutor(
        max_workers=row_workers,
        initializer=_init_row_worker,
        initargs=(tmpl_list, tmpl_map)
    ) as pool:
        for chunk in pd.read_csv(log_file, chunksize=chunksize):
            chunk_start = time.perf_counter()
            total_rows += len(chunk)

            args = zip(chunk['Content'], chunk['EventId'])
            results = pool.map(_process_row, args, chunksize=chunksize)
            mismatches = [r for r in results if r]
            total_mismatches += len(mismatches)

            chunk_time = time.perf_counter() - chunk_start
            print(f"  Chunk: {len(chunk)} rows in {chunk_time:.3f}s, mismatches={len(mismatches)}")

            if mismatches:
                for exp, found, ex in mismatches[:3]:
                    print(f"    ex: {ex}\n      exp: {exp}\n      act: {found}")

    dataset_time = time.perf_counter() - dataset_start
    print(f"Dataset {name} done: {total_rows} rows, {total_mismatches} mismatches in {dataset_time:.3f}s")
    return (name, total_rows, total_mismatches, dataset_time)


def main(root_folder, chunksize=10_000, row_workers=None, dataset_workers=None):
    paths = get_dataset_paths(root_folder)
    dataset_workers = dataset_workers or min(len(paths), (os.cpu_count() or 4))

    overall_start = time.perf_counter()
    results = []

    with ThreadPoolExecutor(max_workers=dataset_workers) as ds_pool:
        futures = {
            ds_pool.submit(process_single_dataset, name, log, tmpl, chunksize, row_workers or row_workers): name
            for name, log, tmpl in paths
        }
        for fut in as_completed(futures):
            results.append(fut.result())

    overall_time = time.perf_counter() - overall_start
    print("\nAll datasets processed:")
    for name, rows, mismatches, dt in results:
        print(f"  {name}: rows={rows}, mismatches={mismatches}, time={dt:.3f}s")
    print(f"Total elapsed: {overall_time:.3f}s")


if __name__ == '__main__':
    root = 'TODO/master/test_code/master/datasets'
    main(root_folder=root, chunksize=10_000, row_workers=50, dataset_workers=None)
