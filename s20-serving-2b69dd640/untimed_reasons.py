import json,glob,collections
import sys; K=sys.argv[1].rstrip("/")+"/"
for l in ("c8-warmup","c1","c8"):
    c=collections.Counter(); sess=collections.Counter()
    for f in glob.glob(K+l+"/stats/*.json"):
        st=json.load(open(f)); need={s["stage_id"] for s in st["stages"]}
        for i,t in enumerate(st["turns"]):
            seen={w["stage_id"] for x in t["chunks"] for w in x["stage_work"] if w["spans"]}
            for x in t["chunks"]:
                sp=any(w["spans"] for w in x["stage_work"])
                if not t["final"]: c["turn not final: "+t["status"]+(" (last turn)" if i==len(st["turns"])-1 else "")]+=1
                elif t["audio"] and need-seen: c["final, missing stage "+str(sorted(need-seen))]+=1
                elif not sp: c["final, no span"]+=1
                else: c["timed"]+=1
    print(l,dict(c))
