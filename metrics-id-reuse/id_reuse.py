"""2026-12-24 (CPU): does OmniBase's id(msg) de-dup drop metrics of a new message that reuses a freed message's address?
Feeds one request N metric-bearing non-final OutputMessages through OmniBase._handle_output_message, one alive at a time
(as a consumer that drops each message after handling it) and then all kept alive, and counts how many were recorded."""
import inspect, os, re, sys
from types import SimpleNamespace

root = "/opt/vllm-omni"
sys.path.insert(0, root); os.chdir(root)
from tests.entrypoints import test_async_omni as T  # noqa: E402
from vllm_omni.engine.messages import OutputMessage  # noqa: E402
from vllm_omni.entrypoints.client_request_state import ClientRequestState  # noqa: E402

src = inspect.getsource(T.test_abort_drops_consumed_metric_message_ids_with_state)
ctor = src[src.index("msg = OutputMessage("):src.index("handled, out_rid")]
print(ctor)


def run(n, keep):
    seen = []
    omni = T.get_async_omni_instance()
    omni.engine.get_stage_metadata = lambda stage_id: SimpleNamespace(stage_type="llm", final_output=True, final_output_type="text")
    state = ClientRequestState(request_id="r", external_request_id="r")
    state.metrics = SimpleNamespace(on_stage_metrics=lambda *a, **k: seen.append(a), stage_first_ts=[None], stage_last_ts=[None])
    omni.request_states["r"] = state
    held = []
    for i in range(n):
        msg = OutputMessage(request_id="r", stage_id=0, engine_outputs=SimpleNamespace(finished=False, final_output_type="text"),
                            metrics=SimpleNamespace(i=i), finished=False)
        omni._handle_output_message(msg)
        if keep:
            held.append(msg)
        del msg
    return len(seen)


for n in (2, 5, 20, 200):
    print(f"messages {n}: recorded {run(n, False)} when each is freed after handling, {run(n, True)} when all stay alive", flush=True)
