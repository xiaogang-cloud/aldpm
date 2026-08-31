"""Bounded, ordered CPU prefetch; batching never shuffles or drops images."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor


def ordered_batches(items, load, batch_size=1, workers=0):
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers nonnegative")
    iterator = iter(items)
    if workers == 0:
        batch = []
        for item in iterator:
            batch.append(load(item))
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for _ in range(2 * batch_size):
            try:
                pending.append(pool.submit(load, next(iterator)))
            except StopIteration:
                break
        while pending:
            batch = []
            for _ in range(min(batch_size, len(pending))):
                batch.append(pending.popleft().result())
                try:
                    pending.append(pool.submit(load, next(iterator)))
                except StopIteration:
                    pass
            yield batch
