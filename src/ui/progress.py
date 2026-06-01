"""Module-level progress tracker. Patches tqdm at the class level so ALL
import paths (tqdm.auto, tqdm.autonotebook, tqdm.std, sentence_transformers
internals) publish progress to a shared state dict."""
from __future__ import annotations

import threading

_lock = threading.Lock()
_state: dict = {"current": 0, "total": 0, "stage": "Initializing", "started": False}


def snapshot() -> dict:
    with _lock:
        return dict(_state)


def _set(**kwargs) -> None:
    with _lock:
        _state.update(kwargs)


def install_tqdm_hook() -> None:
    try:
        from tqdm import std as tqdm_std
    except ImportError:
        return

    BaseTqdm = tqdm_std.tqdm

    if getattr(BaseTqdm, "_f1_patched", False):
        return

    original_init = BaseTqdm.__init__
    original_update = BaseTqdm.update

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        try:
            desc = kwargs.get("desc") or getattr(self, "desc", None) or ""
            desc = (desc or "").strip() or "Working"
            total = int(getattr(self, "total", 0) or 0)
            _set(current=0, total=total, stage=desc, started=True)
        except Exception:
            pass

    def patched_update(self, n=1):
        result = original_update(self, n)
        try:
            n_now = int(getattr(self, "n", 0) or 0)
            total = int(getattr(self, "total", 0) or 0)
            desc = (getattr(self, "desc", None) or "").strip() or "Working"
            _set(current=n_now, total=total, stage=desc, started=True)
        except Exception:
            pass
        return result

    BaseTqdm.__init__ = patched_init
    BaseTqdm.update = patched_update
    BaseTqdm._f1_patched = True
