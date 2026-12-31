from read_words import read
import csv,sys
def verify(arch,layout,a,b):
    # Compare against an object built using the same flags and compiler.
    assert len(a)==len(b)
    missing=a.keys()-b.keys()
    if layout=='xs' or arch=='75':
        assert not missing
    else:
        assert len(missing)==2
        for k in missing:
            assert '9Iq2SPairs' in k and 'E2ELb' in k and 'ELi8E' in k,k
            assert k.replace('9Iq2SPairs','8Iq2Signs') in b
    for k in sorted(a):
        u=k if k not in missing else k.replace('9Iq2SPairs','8Iq2Signs')
        if k==u:
            assert a[k]==b[u],(k,arch)
        yield (arch,layout,k,u,a[k][0],b[u][0],a[k][1],b[u][1],int(k==u))
if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('arch layout first final before_bytes after_bytes before_sha256 after_sha256 same'.split())
    out.writerows(verify(sys.argv[1],sys.argv[2],read(sys.argv[3]),read(sys.argv[4])))
