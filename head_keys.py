"""The duplex_chunk_* keys the branch computes from the saved session rows of both runs: python3 head_keys.py <vllm-omni checkout> (needs prettytable)."""
import json,glob,sys,types,importlib.machinery,os
root=sys.argv[1]; sys.path.insert(0,root)
for n in ("vllm_omni","vllm_omni.benchmarks","vllm_omni.clients","vllm_omni.metrics"):
    m=types.ModuleType(n); m.__path__=[os.path.join(root,*n.split("."))]; m.__spec__=importlib.machinery.ModuleSpec(n,None,is_package=True); sys.modules[n]=m
from vllm_omni.benchmarks.duplex_session_metrics import duplex_chunk_metrics
O=os.path.dirname(os.path.abspath(__file__))+"/"
for d in ("s21-serving-47a95e1f7","s20-serving-2b69dd640"):
    for l in ("c1","c8"):
        r=json.load(open(glob.glob(f"{O}{d}/{l}/openai-*.json")[0])); h=duplex_chunk_metrics(r["duplex_session_metrics"]); saved={k:v for k,v in r.items() if "duplex_chunk" in k}
        print(d,l,"equal to saved" if h==saved else "differs",{k:h[k] for k in h if "in_engine" in k or "queue" in k or "num" in k})
