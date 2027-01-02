import hashlib
import pathlib
import urllib.request

revision = 'e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda'
for quant in ['UD-IQ3_XXS', 'UD-Q4_K_M']:
    name = f'{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf'
    url = f'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{revision}/{name}'
    start, size = 355370080, 4489216
    req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{start+size-1}'})
    with urllib.request.urlopen(req, timeout=60) as response:
        if response.status != 206:
            raise RuntimeError('range read unavailable')
        data = response.read(size+1)
    if hashlib.sha256(data).hexdigest() != '35498d1a1d80f3d1c39343ced7da1ac674966c8f31b63ccfcf680c865a6cf6ae':
        raise ValueError(quant)
pathlib.Path('head.bin').write_bytes(data)
