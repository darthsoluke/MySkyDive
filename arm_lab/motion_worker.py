"""Background geometry and short-horizon pen search on detached inputs."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy


class MotionWorker:
    def __init__(self):
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="motion")
        self.generation = 0
        self.search = None

    def invalidate(self):
        self.generation += 1
        if self.search:
            self.search.cancel()
            self.search = None

    def solve(self, fn, *args):
        generation = self.generation
        future = self.pool.submit(fn, *args)
        try:
            while not future.done():
                yield None
            if generation != self.generation:
                raise ValueError("路线已过期")
            return future.result()
        finally:
            future.cancel()

    def pen(self, pen, search):
        if self.search and self.search.done():
            gen, gait = self.search.result()
            if gen == self.generation and gait != pen.gait:
                pen.gait = gait
                pen.corrections += 1
            self.search = None
        if search and not self.search:
            trial = copy(pen)
            trial.d = copy(pen.d)
            trial.J = pen.J.copy()
            trial.phase = pen.phase.copy()
            trial.q = pen.q.copy()
            self.search = self.pool.submit(self._adapt, trial, self.generation)

    @staticmethod
    def _adapt(trial, generation):
        trial.adapt()
        return generation, trial.gait

    def close(self):
        self.invalidate()
        self.pool.shutdown(wait=True, cancel_futures=True)
