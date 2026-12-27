"""A process pool that falls back to a plain loop."""


def pmap(fn, tasks, workers=4, chunksize=4):
    """map fn over tasks in worker processes ('spawn': safe next to CUDA and threads);
    falls back to one process if that fails"""
    tasks = list(tasks)
    if workers > 1 and len(tasks) > 8:
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as ex:
                return list(ex.map(fn, tasks, chunksize=chunksize))
        except Exception as e:
            print('   parallel map failed, running in one process:', str(e)[:200])
    return [fn(t) for t in tasks]
