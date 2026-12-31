"""Read only two raw IQ3_S tensors from the first split at a pinned public revision."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import tempfile
import time
import urllib.request as ur

URL=("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"
     "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ3_XXS/"
     "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")
SHARD_BYTES=17301864544
TENSOR_BYTES=2048*512*256//256*110
CHUNK_BYTES=TENSOR_BYTES//16
TENSORS=(("gate.bin","blk.8.ffn_gate_exps.weight",3388146784),
         ("up.bin","blk.8.ffn_up_exps.weight",3503490144))

def digest(data):
    return sha256(data).hexdigest()

def fetch(start,expected):
    end=start+CHUNK_BYTES-1
    url=URL+f"?download=true&off={start}&n={CHUNK_BYTES}"
    headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity",
             "User-Agent":"NInferno-cuda-validation/1.0"}
    for attempt in range(4):
        try:
            request=ur.Request(url,headers=headers)
            with ur.urlopen(request,timeout=40) as fd:
                if fd.status!=206 or fd.headers.get("Content-Range")!=f"bytes {start}-{end}/{SHARD_BYTES}":
                    raise ValueError("server did not honor the exact range")
                if fd.headers.get("Content-Encoding","identity")!="identity":
                    raise ValueError("unexpected content encoding")
                data=fd.read(CHUNK_BYTES+1)
            if len(data)!=CHUNK_BYTES:
                raise ValueError("wrong chunk length")
            if expected is not None and digest(data)!=expected:
                raise ValueError("chunk digest mismatch")
            return data
        except Exception as exc:
            print("range retry",start,type(exc).__name__,getattr(exc,"code",""),flush=True)
            if attempt<3:
                time.sleep(2**attempt)
    raise RuntimeError(f"could not validate range at {start}")

def main():
    manifest=json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
    if manifest["url"]!=URL or manifest["shard_bytes"]!=SHARD_BYTES:
        raise ValueError("unexpected shard")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for filename,tensor,offset in TENSORS:
            spec=manifest["files"][filename]
            if (spec["tensor"]!=tensor or spec["offset"]!=offset or spec["type"]!=21 or
                spec["dims"]!=[2048,512,256] or spec["bytes"]!=TENSOR_BYTES or
                spec["chunk_bytes"]!=CHUNK_BYTES or len(spec["chunks_sha256"])!=16):
                raise ValueError("unexpected tensor description")
            dest=Path(filename)
            if dest.exists():
                if dest.stat().st_size!=TENSOR_BYTES or digest(dest.read_bytes())!=spec["sha256"]:
                    raise ValueError(f"{filename} already exists with different contents")
            else:
                starts=range(offset,offset+TENSOR_BYTES,CHUNK_BYTES)
                with tempfile.TemporaryDirectory(dir=".") as root:
                    tmp=Path(root)/filename
                    full=sha256()
                    with tmp.open("wb") as fd:
                        for chunk in pool.map(fetch,starts,spec["chunks_sha256"]):
                            fd.write(chunk)
                            full.update(chunk)
                    if tmp.stat().st_size!=TENSOR_BYTES or full.hexdigest()!=spec["sha256"]:
                        raise ValueError("whole tensor digest mismatch")
                    tmp.replace(dest)
            print("verified",filename,TENSOR_BYTES,spec["sha256"],flush=True)

if __name__=="__main__":
    main()
