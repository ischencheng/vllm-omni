"""Probe for s14_disconnect1228.py (measurement only): log the status each aborted request had in its scheduler, and each scheduler's request count and
KV use when the count changes. S14_THINKER_SLEEP: seconds slept before every stage-0 step, so the Talker runs out of blocks and parks between them."""
import importlib.abc, importlib.util, os, sys, time


def _stage(self):
    return getattr(self.vllm_config.model_config, "stage_id", "?")


def _count(self):
    if len(self.requests) != getattr(self, "_s14_n", 0):
        self._s14_n = len(self.requests)
        print(f"[s14] count stage={_stage(self)} left={self._s14_n} kv={self.kv_cache_manager.usage:.4f}", flush=True)


def _scheduler(name):
    def patch(module):
        cls = getattr(module, name)
        schedule, update, pause = cls.schedule, cls.update_from_output, float(os.environ.get("S14_THINKER_SLEEP", "0"))

        def schedule_(self, *a, **k):
            if pause and _stage(self) == 0:
                time.sleep(pause)
            _count(self)
            return schedule(self, *a, **k)

        def update_(self, *a, **k):
            out = update(self, *a, **k)
            _count(self)
            return out

        cls.schedule, cls.update_from_output = schedule_, update_

    return patch


def _mixin(module):
    cls = module.OmniSchedulerMixin
    inner = cls.finish_requests

    def finish_requests(self, request_ids, finished_status):
        ids = [request_ids] if isinstance(request_ids, str) else list(request_ids or ())
        before = {i: self.requests[i].status.name for i in ids if i in self.requests}
        out = inner(self, ids if request_ids is not None else None, finished_status)
        stage = _stage(self)
        for i, status in before.items():
            print(f"[s14] stage={stage} req={i} before={status} end={finished_status.name} left={len(self.requests)} running={len(self.running)} "
                  f"kv={self.kv_cache_manager.usage:.4f}", flush=True)
        _count(self)
        return out

    cls.finish_requests = finish_requests


_PATCHES, _busy = {"vllm_omni.core.sched.omni_scheduler_mixin": _mixin, "vllm_omni.core.sched.omni_ar_scheduler": _scheduler("OmniARScheduler"),
                    "vllm_omni.core.sched.omni_generation_scheduler": _scheduler("OmniGenerationScheduler")}, set()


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
