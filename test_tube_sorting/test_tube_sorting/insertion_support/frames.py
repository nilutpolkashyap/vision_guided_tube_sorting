"""Camera subscription/executor support copied from the working insertion."""
import threading
import time
import numpy as np
import rclpy
from ..ordered_executor import OrderedSingleThreadedExecutor as SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from . import image_geometry as hf

FRAMES = 5
IMAGE_QOS = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)

class Frames:
    def __init__(self, node, depth=True, settings=None):
        self.settings = settings or {}
        self.lock = threading.Lock()
        self.K = None
        self.depth = None
        self.frames = []                                    # [(arrival time, colour msg, depth)]
        # own node + executor thread: the 1280x720 stream (~25 MB/s) must not starve the caller's
        # executor (TF, MoveIt services); images are converted only when asked for
        node = rclpy.create_node(f'{node.get_name()}_frames')
        self.node = node
        self.restarts = 0
        self.created = time.monotonic()
        node.create_subscription(CameraInfo, self.settings.get("camera_info_topic", hf.INFO_TOPIC), self.on_info, qos_profile_sensor_data)
        self.need_depth = depth                  # False: colour only (depth slot None)
        if depth:
            node.create_subscription(Image, self.settings.get("depth_topic", hf.DEPTH_TOPIC), self.on_depth, IMAGE_QOS)
        # reliable: best-effort delivery of 1280x720 images loses fragments (Bot 3, 2026-11-23: 2 Hz
        # best effort vs 23 Hz reliable)
        node.create_subscription(Image, self.settings.get("image_topic", hf.COLOR_TOPIC), self.on_color, IMAGE_QOS)
        # spin only once the subscriptions exist (entities added to a spinning executor are not always
        # picked up: no frames until something woke it); later additions call wake()
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def wake(self):
        """Call after adding a timer / client / publisher to ``self.node``."""
        self._executor.wake()

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def on_depth(self, msg):
        with self.lock:
            self.depth = hf.image_to_numpy(msg)

    def on_color(self, msg):
        with self.lock:
            if self.need_depth and self.depth is None:
                return
            self.frames.append((time.monotonic(), msg, self.depth))
            self.frames = self.frames[-2 * FRAMES:]
