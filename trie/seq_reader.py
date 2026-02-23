import os
import pandas as pd
import time
from glob import glob
from threading import Thread
from queue import Queue

from LogTemplateMatcher import LogTemplateMatcher

def get_dataset_paths(root_folder):
    paths = []
    for log_path in glob(os.path.join(root_folder, '*', '*.log_structured.csv')):
        name = os.path.basename(log_path).replace('.log_structured.csv', '')
        tmpl = os.path.join(os.path.dirname(log_path), f'{name}.log_templates.csv')
        if os.path.isfile(tmpl):
            paths.append((name, log_path, tmpl))
        else:
            print(f"Warning: Missing template for {name}")
    return paths

def _chunk_producer(log_file, chunksize, queue, max_queue_size):
    """
    Reads the CSV in chunks and puts them into the queue.
    Blocks automatically when queue is full.
    """
    for chunk in pd.read_csv(log_file, chunksize=chunksize):
        queue.put(chunk)
    # one sentinel to tell the consumer we're done
    queue.put(None)

def process_single_dataset(
    name,
    log_file,
    template_file,
    *,
    chunksize=10_000,
    producer_workers=1,
    max_queue_size=10
):
    """
    For each dataset:
      - start `producer_workers` threads that each read chunks (they
        will in practice share the same iterator, so usually you leave
        this at 1 unless you implement manual row‐range slicing)
      - push each chunk into a bounded Queue(max_queue_size)
      - have a single consumer thread that pulls chunks and does
        all of your matching sequentially.
    """
    # load templates once
    tmpl_df = pd.read_csv(template_file)
    tmpl_map = dict(zip(tmpl_df['EventId'], tmpl_df['EventTemplate']))
    tmpl_list = tmpl_df['EventTemplate'].tolist()
    matcher = LogTemplateMatcher(tmpl_list)

    q = Queue(maxsize=max_queue_size)

    # start producer(s)
    producers = []
    for _ in range(producer_workers):
        t = Thread(
            target=_chunk_producer,
            args=(log_file, chunksize, q, max_queue_size),
            daemon=True
        )
        t.start()
        producers.append(t)

    total_rows = 0
    total_mismatches = 0

    start = time.perf_counter()
    # consumer loop in this (main) thread
    while True:
        chunk = q.get()
        if chunk is None:
            # every producer pushes exactly one sentinel.
            # once we see one, we assume no more real data.
            break

        chunk_rows = len(chunk)
        total_rows += chunk_rows

        mismatches = []
        for content, eid in zip(chunk['Content'], chunk['EventId']):
            found = matcher.match(content)
            expected = tmpl_map[eid]
            if found != expected:
                mismatches.append((content, expected, found))

        total_mismatches += len(mismatches)

        # print a summary of this chunk
        print(f"[{name}] chunk {chunk_rows} rows -> {len(mismatches)} mismatches")

        # optionally: show first few mismatches
        for content, exp, got in mismatches[:3]:
            print(f"   ex: {content}\n    exp: {exp}\n    got: {got}")

        q.task_done()

    elapsed = time.perf_counter() - start
    print(f"[{name}] done: {total_rows} rows, {total_mismatches} mismatches in {elapsed:.2f}s")
    return name, total_rows, total_mismatches, elapsed

def main(root_folder,
         chunksize=10_000,
         producer_workers=1,
         max_queue_size=10,
         dataset_workers=None):
    paths = get_dataset_paths(root_folder)
    dataset_workers = dataset_workers or min(len(paths), os.cpu_count() or 4)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    overall_start = time.perf_counter()
    results = []

    with ThreadPoolExecutor(max_workers=dataset_workers) as ds_pool:
        futures = {
            ds_pool.submit(
                process_single_dataset,
                name, log, tmpl,
                chunksize=chunksize,
                producer_workers=producer_workers,
                max_queue_size=max_queue_size
            ): name
            for name, log, tmpl in paths
        }
        for fut in as_completed(futures):
            results.append(fut.result())

    total = time.perf_counter() - overall_start
    print("\nAll datasets:")
    for name, rows, mismatches, t in results:
        print(f"  {name}: rows={rows}, mismatches={mismatches}, time={t:.2f}s")
    print(f"Total elapsed: {total:.2f}s")

if __name__ == '__main__':
    main(
        root_folder='TODO/master/test_code/master/datasets',
        chunksize=5_000,
        producer_workers=1,
        max_queue_size=5
    )
