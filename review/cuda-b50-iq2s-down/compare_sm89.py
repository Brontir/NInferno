#!/usr/bin/env python3
"""Compare SM89 instruction words for the IQ3_XXS fragment translation unit."""
import hashlib
import re
import subprocess
import sys


def kernel_hashes(obj):
    text = subprocess.check_output(['cuobjdump', '--dump-sass', obj], text=True)
    kernels = re.split(r'Function : (\S+)', text)[1:]
    result = {}
    for symbol, body in zip(kernels[::2], kernels[1::2]):
        # The two IQ3_XXS prompt kernels gain an explicit decoder type and
        # lose the codec name when the common loop moves to its own header.
        # nvcc salts the internal-linkage prefix of these two functions.
        if '_INTERNAL_' in symbol and ('moe_soft_cap' in symbol or 'moe_situ' in symbol):
            symbol = symbol[symbol.index('ninferno3ops'):]
        if 'prompt_down' in symbol:
            match = re.search(r'Li([12])EEE', symbol)
            if not match or 'GgmlIq3XxsFragDecoder' not in symbol:
                raise ValueError('unexpected prompt kernel ' + symbol)
            symbol = 'prompt_down_parts_' + match.group(1)
        words = re.findall(r'/\* (0x[0-9A-Fa-f]+) \*/', body)
        if not words or symbol in result:
            raise ValueError('missing or duplicate function ' + symbol)
        result[symbol] = hashlib.sha256(''.join(words).encode('ascii')).hexdigest()
    if not result or not all('prompt_down_parts_' + p in result for p in '12'):
        raise ValueError('missing IQ3_XXS prompt kernels')
    return result


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: compare_sm89.py before.o after.o')
    left, right = map(kernel_hashes, sys.argv[1:])
    if left != right:
        for name in sorted(left.keys() | right.keys()):
            if left.get(name) != right.get(name):
                print(name, left.get(name), right.get(name))
        sys.exit('instruction words differ')
    print(len(left), 'functions, identical SASS instruction words')
    for key in sorted(left):
        if key.startswith('prompt_down_parts_'):
            print(key, left[key])
