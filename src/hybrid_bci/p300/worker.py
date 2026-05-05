import queue
import threading
from .analyzer import analyze_p300


class P300Thread(threading.Thread):
    def __init__(self, job_q, result_q):
        super().__init__(daemon=True)
        self.job_q = job_q
        self.result_q = result_q
        self.running = True

    def run(self):
        while self.running:
            try:
                job = self.job_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if not isinstance(job, dict):
                continue
            try:
                result = analyze_p300(**job)
            except Exception:
                result = None
            if result is None:
                continue
            try:
                while self.result_q.qsize() > 1:
                    self.result_q.get_nowait()
            except Exception:
                pass
            try:
                self.result_q.put_nowait(result)
            except queue.Full:
                pass

    def stop(self):
        self.running = False
