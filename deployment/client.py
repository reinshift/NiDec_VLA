"""Use the FluxVLA ZMQ wire format from the Isaac Sim environment."""

from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO

import numpy as np
import zmq

from .config import ACTION_DIM, CAMERA_NAMES, ROOT


def serializers():
    """Load FluxVLA's msgpack serializers without importing its torch stack."""
    path = ROOT / "thirdparty/FluxVLA/fluxvla/engines/runners/serving/serializers.py"
    spec = spec_from_file_location("fluxvla_serializers", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PolicyClient:
    """Synchronous client for FluxVLA's native predict_action endpoint."""

    def __init__(self, host, port, timeout_s, compress):
        """Connect to a running policy server.

        Args:
            host: Server hostname or address.
            port: Server ZMQ port.
            timeout_s: Maximum request or response wait in seconds.
            compress: Enable the upstream JPEG observation compression.
        """
        self.codec = serializers()
        self.compress = compress
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDTIMEO, round(timeout_s * 1000))
        self.socket.setsockopt(zmq.RCVTIMEO, round(timeout_s * 1000))
        self.socket.connect(f"tcp://{host}:{port}")

    def __enter__(self):
        """Return the client for use in a context manager."""
        return self

    def __exit__(self, *exception):
        """Close the socket and release the ZMQ context."""
        self.socket.close()
        self.context.term()

    def _request(self, payload):
        """Handle a single request and propagate transport failures."""
        try:
            self.socket.send(payload)
            return self.socket.recv()
        except zmq.Again as error:
            raise TimeoutError("FluxVLA policy server did not respond before the timeout") from error

    def endpoint(self, name):
        """Call one of the native health or reset endpoints."""
        response = self.codec.MsgSerializer.from_bytes(
            self._request(self.codec.MsgSerializer.to_bytes({"endpoint": name})))
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def predict(self, qpos, images, instruction):
        """Request a denormalized absolute joint and gripper action chunk.

        Args:
            qpos: 16-dimensional state in the NiDec training channel order.
            images: Three RGB camera arrays in the training camera layout.
            instruction: Natural-language task instruction.

        Returns:
            Action array of shape (horizon, 16) and model inference time.
        """
        qpos = np.asarray(qpos, dtype=np.float32)
        if qpos.shape != (ACTION_DIM,) or not np.isfinite(qpos).all():
            raise ValueError(f"Expected finite {ACTION_DIM}-dimensional policy state")
        for name in CAMERA_NAMES:
            image = images[name]
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{name} must contain an RGB uint8 image")
        obs = {"qpos": qpos, "task_description": instruction,
               **{name: images[name] for name in CAMERA_NAMES}}
        request = self.codec.encode_predict_request(obs, "private", compress=self.compress)
        response = self.codec.decode_predict_response(self._request(request))
        if "error" in response:
            raise RuntimeError(f"FluxVLA: {response['error']}")
        actions = np.load(BytesIO(response["action_data"]), allow_pickle=False)
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        if (actions.ndim != 2 or actions.shape[1] != ACTION_DIM or len(actions) == 0
                or not np.isfinite(actions).all()):
            raise ValueError(f"Expected a finite action chunk with {ACTION_DIM} channels, got {actions.shape}")
        return actions, float(response["infer_time"])
