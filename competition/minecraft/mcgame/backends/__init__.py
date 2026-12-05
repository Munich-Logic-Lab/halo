"""Built-in backends. A backend module registers itself through `register_builtin_backends`."""

from mcgame.backend import register_backend
from mcgame.backends.fake import FakeBackend
from mcgame.backends.mineflayer import MineflayerBackend

_registered = False


def register_builtin_backends() -> None:
    """Register every built-in backend once; later calls do nothing."""
    global _registered
    if _registered:
        return
    register_backend("fake", FakeBackend)
    register_backend("mineflayer", MineflayerBackend)
    _registered = True
