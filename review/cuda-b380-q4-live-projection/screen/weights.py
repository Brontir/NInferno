import pathlib,urllib.request,hashlib
revision='e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda'
for quant in ['UD-Q4_K_M','UD-IQ3_XXS']:
    name = f'{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf'
    url = f'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{revision}/{name}'
    start, size = 81241952, 2097152
    req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{start+size-1}'})
    with urllib.request.urlopen(req, timeout=60) as response:
        if response.status != 206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{start+size-1}/'):
            raise RuntimeError('range read unavailable')
        data = response.read(size+1)
    if len(data)!=size:raise ValueError(len(data))
    if hashlib.sha256(data).hexdigest()!='b35c1264bc81d843e56bb00c9013c34aa46938f12b478efd02531158c9b5dece':raise RuntimeError('wrong weight digest')
    pathlib.Path('q.bin').write_bytes(data)
