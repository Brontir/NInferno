from pathlib import Path
import re,struct
def test(path):
    s=Path(path).read_text()
    s=s[s.index('kIq2xxsGrid[512]'):].split('};',1)[0]
    table=[int(v,16) for v in re.findall('0x[0-9a-fA-F]+',s)]
    assert len(table)==512
    data=b''.join(x.to_bytes(4,'little')for x in table)
    assert set(data)=={8,25,43}
    def prmt(sel):
        return bytes(b'\x00\xc8\x2c\x00\x41\x42\xc1\xc2'[(sel>>(4*p))&7]for p in range(8))
    checked=0
    for ix,w in enumerate(table):
        unsigned=0x40404040|((w>>4)&0x03030303)|((w&0x20202020)>>1)
        for mask in range(128):
            signed=mask|((mask.bit_count()&1)<<7)
            signs=(signed>>(4*(ix&1)))&15
            sel=unsigned|(((signs*0x00204081)&0x01010101)<<5)
            out=prmt(sel)
            ref=b''.join(struct.pack('<f',float(a)*(-1 if signs&(1<<i) else 1))[2:]for i,a in enumerate(w.to_bytes(4,'little')))
            assert out==ref
            checked+=1
    print('All',checked,'grid halves and mask combinations match BF16 encodings.')
if __name__=='__main__':test('first/src/ops/generic/ggml_iq_tables.cuh')
