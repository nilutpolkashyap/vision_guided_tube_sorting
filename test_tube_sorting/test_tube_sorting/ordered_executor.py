"""Stop the spin thread before Jazzy destroys executor guard conditions."""
import threading
import time

from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor, ShutdownException, SingleThreadedExecutor


class OrderedShutdown:
    def __init__(self, *args, **kwargs):
        self._spin_stop = threading.Event()
        self._spin_finished = threading.Event()
        self._spin_finished.set()
        self._spin_owner = None
        super().__init__(*args, **kwargs)

    def spin(self):
        self._spin_owner = threading.get_ident()
        self._spin_finished.clear()
        try:
            while not self._spin_stop.is_set() and self.context.ok():
                self.spin_once(timeout_sec=.10)
        except (ShutdownException, ExternalShutdownException):
            pass
        finally:
            self._spin_finished.set()

    def shutdown(self, timeout_sec=None):
        started = time.monotonic()
        self._spin_stop.set()
        if not self._spin_finished.is_set():
            self.wake()
            if threading.get_ident() != self._spin_owner:
                if not self._spin_finished.wait(timeout_sec):
                    return False
        # The installed Jazzy base shutdown destroys its guard before waiting
        # for worker completion. Drain workers first to prevent InvalidHandle.
        pool = getattr(self, '_executor', None)
        if pool is not None:
            pool.shutdown(wait=True)
        remaining = None if timeout_sec is None else max(0., timeout_sec - (time.monotonic() - started))
        if not self._work_tracker.wait(remaining):
            return False
        return super().shutdown(timeout_sec=remaining)


class OrderedSingleThreadedExecutor(OrderedShutdown, SingleThreadedExecutor):
    pass


class OrderedMultiThreadedExecutor(OrderedShutdown, MultiThreadedExecutor):
    pass
