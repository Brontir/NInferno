import hashlib, json, concurrent.futures, sys, time, urllib.request as ur
from pathlib import Path
INDEX=json.loads(Path("manifest.json").read_text())
URL=INDEX["url"]

def fetch(t):
    name,start,size,digest=t
    for attempt in range(3):
        try:
            url=URL+"?download=true&off="+str(start)+"&n="+str(size)
            request=ur.Request(url,headers={"Range":"bytes=%d-%d"%(start,start+size-1),"User-Agent":"NInferno-cuda-validation/1.0"})
            with ur.urlopen(request,timeout=22) as fd:
                assert fd.status==206
                data=fd.read(size+1)
                if len(data)!=size or hashlib.sha256(data).hexdigest()!=digest:
                    raise ValueError("unexpected data")
            return data
        except Exception as e:
            print("failed",name,type(e).__name__,getattr(e,"code",""),flush=True)
            time.sleep(attempt+1)
    raise RuntimeError("model ranges unavailable")

with concurrent.futures.ThreadPoolExecutor(5) as pool:
    chunks=list(pool.map(fetch,[v for group in INDEX["data"] for v in group]))
for index,(name,sha) in enumerate(INDEX["files"]):
    data=b"".join(chunks[index::3])
    if hashlib.sha256(data).hexdigest()!=sha:
        raise ValueError(name)
    Path(name).write_bytes(data)
    print("verified",name,len(data),sha,flush=True)
