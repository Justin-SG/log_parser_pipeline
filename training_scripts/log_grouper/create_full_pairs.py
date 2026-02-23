"""
Fast pair generator using pre-sampled A/B sets and (optionally) precomputed cross-event negative pool.

Strategy:
- Compute a per-dataset per-side cap = min(100, median(event sizes for events with > 2 logs)).
- For each event, sample logs_comparison_a and logs_comparison_b once (preferring disjoint sets) up to that cap.
- Positives: Cartesian product A x B (skip identical lineids).
- Negatives: compute pool size of all cross-event pairs A_ev x B_oev (oev != ev).
        * If pool size small enough, materialize all pairs, shuffle and pick N.
        * Else, use streaming round-robin across event-pair generators (memory-light,
            still diverse because of local shuffles + round-robin).
"""
from pathlib import Path
import csv
import random
import time
from typing import Dict, List, Tuple, Iterator
import pandas as pd
import logging
from statistics import median

# Tunables
DEFAULT_MAX_PER_EVENT_WITHIN = 100  # hard upper bound; dynamic cap is min(this, median(event sizes > 2))
MATERIALIZE_LIMIT = 100_000_000  # max number of cross-event pairs to allocate in memory
NEG_BATCH_SIZE = 1_000_000        # write negatives in batches to disk

# Logging configured once
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _read_logs_by_event(input_file: Path) -> Dict[str, List[Tuple[int, str]]]:
    df = pd.read_csv(input_file, usecols=["LineId", "EventId", "Content"])
    out: Dict[str, List[Tuple[int, str]]] = {}
    for event_id, g in df.groupby("EventId"):
        out[str(event_id)] = [(int(r.LineId), str(r.Content)) for r in g.itertuples(index=False)]
    return out


def _sample_with_preference_disjoint(
    rows: List[Tuple[int, str]], rng: random.Random, cap: int
) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
    """Return (A, B) up to cap each, prefer disjoint sets; reuse A to fill B if needed."""
    rows_copy = rows.copy()
    rng.shuffle(rows_copy)
    size_a = min(cap, len(rows_copy))
    size_b = min(cap, len(rows_copy))

    if len(rows_copy) >= size_a + size_b:
        a = rows_copy[:size_a]
        b = rows_copy[size_a:size_a + size_b]
        return a, b

    # Not enough for full disjoint: pick A, then B from remaining, then fill from A if needed.
    a = rows_copy[:size_a]
    remaining = [r for r in rows_copy if r not in a]
    b = remaining[:size_b]
    if len(b) < size_b:
        b.extend(a[: (size_b - len(b)) ])
    return a, b


def _event_pair_generator(a_list: List[Tuple[int, str]], b_list: List[Tuple[int, str]], rng: random.Random) -> Iterator[Tuple[int, str, int, str]]:
    """
    Yield pairs (la, ca, lb, cb) in a random but non-repeating order without materializing the full product.
    Implementation: shuffle indices for A and B, then iterate nested (i_A, i_B).
    This yields |A|*|B| elements. We produce them in the nested order (which has randomness due to shuffles).
    """
    if not a_list or not b_list:
        return
    a_idx = list(range(len(a_list)))
    b_idx = list(range(len(b_list)))
    rng.shuffle(a_idx)
    rng.shuffle(b_idx)
    # simple nested iteration (A outer, B inner)
    for i in a_idx:
        la, ca = a_list[i]
        for j in b_idx:
            lb, cb = b_list[j]
            if la == lb:  # skip identical lines (shouldn't happen across events)
                continue
            yield la, ca, lb, cb


def generate_pairs_sampled(
    input_file: Path, output_file: Path, seed: int = 42, materialize_limit: int = MATERIALIZE_LIMIT
) -> None:
    rng = random.Random(seed)
    start_time = time.time()

    try:
        logs_by_event = _read_logs_by_event(input_file)
    except Exception as e:
        logger.error("Skipping %s: %s", input_file, e)
        return

    if not logs_by_event:
        logger.warning("No events found.")
        return

    # Compute dynamic per-side cap for this dataset: min(100, median(event sizes for events with > 2 logs))
    event_sizes = [len(rows) for rows in logs_by_event.values() if len(rows) > 2]
    if event_sizes:
        dynamic_cap = int(median(event_sizes))
    else:
        dynamic_cap = DEFAULT_MAX_PER_EVENT_WITHIN
    per_side_cap = min(DEFAULT_MAX_PER_EVENT_WITHIN, dynamic_cap)
    logger.info("Per-side cap for this dataset: %d (default=%d, median>2=%d)", per_side_cap, DEFAULT_MAX_PER_EVENT_WITHIN, dynamic_cap)

    # 1) Sample A and B once per event
    sampled_A: Dict[str, List[Tuple[int, str]]] = {}
    sampled_B: Dict[str, List[Tuple[int, str]]] = {}
    used_within_count: Dict[str, int] = {}
    for ev, rows in logs_by_event.items():
        a, b = _sample_with_preference_disjoint(rows, rng, per_side_cap)
        sampled_A[ev] = a
        sampled_B[ev] = b
        used_within_count[ev] = len(a) + len(b)

    # 2) Create positives (cartesian per event)
    header = ["LineId_a", "EventId_a", "Content_a", "LineId_b", "EventId_b", "Content_b", "Label"]

    total_positives = 0
    with output_file.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.writer(fout)
        writer.writerow(header)

        # write positives per event in batches
        for ev in sampled_A:
            a_list = sampled_A[ev]
            b_list = sampled_B[ev]
            batch = []
            for (la, ca) in a_list:
                for (lb, cb) in b_list:
                    if la == lb:
                        continue
                    batch.append([la, ev, ca, lb, ev, cb, 1])
            if batch:
                writer.writerows(batch)
                total_positives += len(batch)
            logger.info("Event %s: %d positive pairs (A=%d, B=%d)", ev, len(batch), len(a_list), len(b_list))

        logger.info("Total positives: %d", total_positives)

        # 3) Prepare for negatives
        # compute total possible cross-event negatives (A_ev x B_oev for oev != ev)
        total_cross_pool = 0
        per_pair_pool_sizes: Dict[Tuple[str, str], int] = {}
        events = list(sampled_A.keys())
        for ev in events:
            a_sz = len(sampled_A[ev])
            for oev in events:
                if oev == ev:
                    continue
                b_sz = len(sampled_B[oev])
                pair_count = a_sz * b_sz
                per_pair_pool_sizes[(ev, oev)] = pair_count
                total_cross_pool += pair_count

        logger.info("Total cross-event negative pool size: %d", total_cross_pool)
        needed_negatives = total_positives
        if needed_negatives == 0:
            logger.info("No positives -> no negatives needed.")
            return

        # If pool is small enough, materialize all cross-event pairs, shuffle & sample
        if total_cross_pool <= materialize_limit:
            logger.info("Materializing all cross-event pairs (limit=%d).", materialize_limit)
            all_neg_pairs = []
            for ev in events:
                a_list = sampled_A[ev]
                for oev in events:
                    if oev == ev:
                        continue
                    b_list = sampled_B[oev]
                    # build product
                    for (la, ca) in a_list:
                        for (lb, cb) in b_list:
                            if la == lb:
                                continue
                            all_neg_pairs.append((la, ev, ca, lb, oev, cb))
            logger.info("Shuffling %d cross-event negative candidates...", len(all_neg_pairs))
            rng.shuffle(all_neg_pairs)

            # pick first needed_negatives or as many as available
            to_take = min(needed_negatives, len(all_neg_pairs))
            logger.info("Selecting %d negatives from materialized pool.", to_take)
            # write in batch
            out_rows = ([la, ev, ca, lb, oev, cb, 0] for (la, ev, ca, lb, oev, cb) in all_neg_pairs[:to_take])
            writer.writerows(out_rows)
            total_negatives = to_take
            if total_negatives < needed_negatives:
                logger.warning("Could not obtain required negatives: needed=%d available=%d", needed_negatives, total_negatives)

        else:
            # Streaming round-robin across event-pair generators (memory-light).
            logger.info("Pool too large (%d > %d). Using streaming round-robin sampler.", total_cross_pool, materialize_limit)

            # Build generator per event-pair
            pair_gens: List[Tuple[Tuple[str, str], Iterator[Tuple[int, str, int, str]]]] = []
            for ev in events:
                a_list = sampled_A[ev]
                if not a_list:
                    continue
                for oev in events:
                    if oev == ev:
                        continue
                    b_list = sampled_B[oev]
                    if not b_list:
                        continue
                    # Create a generator that yields pairs for this (ev, oev)
                    gen = _event_pair_generator(a_list, b_list, random.Random(rng.randint(0, 2**31 - 1)))
                    pair_gens.append(((ev, oev), gen))

            # Round-robin across generators, collecting negatives
            total_negatives = 0
            buffer_rows = []
            exhausted = [False] * len(pair_gens)
            # We'll loop until we have enough negatives or all generators are exhausted
            while total_negatives < needed_negatives and not all(exhausted):
                progress = False
                for idx, ((ev, oev), gen) in enumerate(pair_gens):
                    if exhausted[idx]:
                        continue
                    try:
                        la, ca, lb, cb = next(gen)
                        buffer_rows.append([la, ev, ca, lb, oev, cb, 0])
                        total_negatives += 1
                        progress = True
                        # flush in batches to save memory & IO
                        if len(buffer_rows) >= NEG_BATCH_SIZE:
                            writer.writerows(buffer_rows)
                            buffer_rows = []
                        if total_negatives >= needed_negatives:
                            break
                    except StopIteration:
                        exhausted[idx] = True
                        continue
                if not progress:
                    # no progress made in a full round: all gens exhausted or blocked
                    break
            # write remaining buffer
            if buffer_rows:
                writer.writerows(buffer_rows)

            if total_negatives < needed_negatives:
                logger.warning("Streaming sampler exhausted before filling negatives: needed=%d produced=%d", needed_negatives, total_negatives)
            else:
                logger.info("Produced %d negatives via streaming sampler.", total_negatives)

        elapsed = time.time() - start_time
        logger.info("Done. positives=%d negatives=%d time=%.1fs", total_positives, min(needed_negatives, total_cross_pool), elapsed)


def main() -> None:
    data_root = Path("TODO\\master\\datasets\\full")
    pattern = "**/*_distinct.csv"
    for input_file in data_root.glob(pattern):
        logger.info("Processing dataset: %s", input_file.name)
        output_file = input_file.with_name(input_file.stem + "_balanced_pairs_sampled.csv")
        generate_pairs_sampled(input_file, output_file, seed=42)


if __name__ == "__main__":
    main()
