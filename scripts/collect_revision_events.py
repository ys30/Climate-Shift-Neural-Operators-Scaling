import json
from pathlib import Path
import numpy as np
rows=[]
for p in sorted(Path("inputs").rglob("revision_events.json")):
    gcm=p.parent.name
    r=json.loads(p.read_text())
    for scenario,sc in r["revision_events"].items():
        for scope,ss in sc.items():
            for threshold,tt in ss.items():
                for duration,models in tt["durations"].items():
                    for arm in ("S1-D2","S2-D2","persistence","linear_anomaly_D2"):
                        names=[f"{arm}-seed{s}" for s in (11,22,33)] if arm.startswith("S") else [arm]
                        metrics={}
                        for m in ("event_day_recall","event_day_precision","p99_bias_K","event_day_fraction_target","event_day_fraction_prediction"):
                            v=[models[n][m] for n in names]
                            metrics[m]=float(np.mean(v)) if all(x is not None for x in v) else None
                        rows.append(dict(gcm=gcm,scenario=scenario,scope=scope,threshold=threshold,duration=int(duration),arm=arm,**metrics))
assert len(rows)==3*2*4*2*2*4
Path("revision_event_summary.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
for r in rows:
    if r["scope"]=="pooled" and r["duration"]==3:print(json.dumps(r))
