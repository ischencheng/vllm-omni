"""Probe for the parked-terminal race of #10520 (measurement only).

S6K_DELAY: seconds to hold the terminal (resumable=False) update back after the closing block was forwarded.
S6K_FIX=0: make the scheduler miss the closing-block key, i.e. the behaviour before a4c4f4069.
Every terminal update that reaches a live stage-1 session is logged with the session's status.
"""

import importlib.abc
import importlib.util
import os
import sys


def _orchestrator(module):
    import asyncio

    delay = float(os.environ.get("S6K_DELAY", "0"))
    cls = module.OrchestratorBase
    inner = cls._forward_to_next_stage

    async def forward(self, req_id, stage_id, *args, **kwargs):
        if delay and kwargs.get("is_final_update") and stage_id == 0:
            await asyncio.sleep(delay)
        return await inner(self, req_id, stage_id, *args, **kwargs)

    cls._forward_to_next_stage = forward


def _mixin(module):
    if os.environ.get("S6K_FIX", "1") == "0":
        module.TURN_CHUNK_CLOSE_KEY = "_s6k_disabled"
    cls = module.OmniSchedulerMixin
    inner = cls.add_request

    def add_request(self, request):
        live = self.requests.get(request.request_id)
        if live is not None and not request.resumable:
            before = live.status.name
            inner(self, request)
            print(f"[s6k] terminal update req={request.request_id} session={before} after={live.status.name}", flush=True)
            return
        inner(self, request)

    cls.add_request = add_request


_PATCHES = {
    "vllm_omni.engine.orchestrator": _orchestrator,
    "vllm_omni.core.sched.omni_scheduler_mixin": _mixin,
}
_busy = set()


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name not in _PATCHES or name in _busy:
            return None
        _busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            _busy.discard(name)
        if spec is not None and spec.loader is not None:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _PATCHES[name](module)

            spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Finder())
