"""Runs test_stats_ttfp_is_withheld_when_the_ledger_evicted_the_speak_open_chunk (ffffd8c94) against the function of
dcd85db29 (no eviction rule), 054d5d5c6 (first version) and the checkout, with stub modules instead of an installed
vllm_omni.  python3 evicted_case.py <git checkout of the branch>"""
import importlib.util, sys, types
import os
W=os.path.join(sys.argv[1],"")
class Stub(types.ModuleType):
    __path__=[]
    def __getattr__(self,n):
        if n.startswith("__"): raise AttributeError(n)
        return f"stub_{n}"
for n in ("vllm_omni","vllm_omni.metrics","vllm_omni.metrics.definitions","vllm_omni.core","vllm_omni.core.sched","vllm_omni.core.sched.duplex_stage_work"): sys.modules[n]=Stub(n)
sys.modules["vllm_omni.metrics.definitions"].compute_audio_rtf=lambda g,d:g/d
def load(p,t):
    sp=importlib.util.spec_from_file_location(t,p); m=importlib.util.module_from_spec(sp); sys.modules[t]=m; sp.loader.exec_module(m); return m
led=load(W+"vllm_omni/engine/duplex/session/perf_ledger.py","pl")
new=load(W+"vllm_omni/benchmarks/duplex_session_metrics.py","new")
import subprocess,tempfile,re
def at(rev):
    f=tempfile.NamedTemporaryFile("w",suffix=".py",delete=False); f.write(subprocess.run(["git","-C",W,"show",rev+":vllm_omni/benchmarks/duplex_session_metrics.py"],capture_output=True,text=True).stdout); f.close(); return load(f.name,"r_"+rev)
src=open(W+"tests/benchmarks/test_duplex_session_metrics.py").read()
a=src.index("def test_stats_ttfp_is_withheld_when_the_ledger_evicted"); b=src.index("\ndef test_",a+5)
body=src[a:b].replace("    assert [row[\"stats_ttfp_ms\"] for row in rows] ==","    print('   values',[row[\"stats_ttfp_ms\"] for row in rows]); assert [row[\"stats_ttfp_ms\"] for row in rows] ==")
for name,m in (("dcd85db29",at("dcd85db29")),("054d5d5c6",at("054d5d5c6")),("new",new)):
    for tb in (1,2):
        ns={"_MS":1_000_000,"SessionPerfLedger":led.SessionPerfLedger,"apply_session_stats_to_request_metrics":m.apply_session_stats_to_request_metrics}
        exec(body,ns)
        try: ns["test_stats_ttfp_is_withheld_when_the_ledger_evicted_the_speak_open_chunk"](tb); print(name,tb,"pass")
        except AssertionError as e:
            import traceback; print(name,tb,"FAIL",traceback.extract_tb(e.__traceback__)[-1].lineno)
