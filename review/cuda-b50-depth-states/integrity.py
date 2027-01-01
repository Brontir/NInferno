from pathlib import Path
import csv,tarfile,hashlib,json
root=Path(__file__).resolve().parent
def check():
    stock='stock/src/ops/inkling2/inkling2.cu'
    h='H/src/ops/inkling2/inkling2.cu'
    with tarfile.open(root/'audit/sources.tgz')as a:
        s=a.extractfile(stock).read()
        b=a.extractfile(h).read()
        assert b!=s and b'launch.operator()<2>()' in b
        assert hashlib.sha256(s).hexdigest()=='452a89913182077fd8a1f68d5685c8c6ca7bded5be4dd42ffbc9580f8f0cdbe7'
    hashes={'first':'1bb861b8231aa5c98c8105582e476a819881fd87692fcc9065722318999f6612',
            'live':'1203cf045f00a6b8b49bc6f6f13bd1ed786b9e47f580d48d3d628071f6e0d3fd',
            'rep':'9b8e1b4f698bbfee82c9a6d1d04ba062a699887f2a56d8f0f4283f87da5123ae'}
    units={}
    for name,digest in hashes.items():
        path=root/'kits'/(name+'.tgz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        with tarfile.open(path)as a:
            assert s==a.extractfile('inkling2.cu').read()
            units[name]=a.extractfile('unit.cuh').read()
            m=json.loads(a.extractfile('manifest.json').read())
            assert m['revision']=='8078d149286eec7193795413b9e0643da6d11fa1'
            assert len(m['ranges'])==3 and sum(q['bytes']for q in m['ranges'])==73728
            assert all(q['name'].startswith('blk.17.'if name=='rep'else 'blk.11.')for q in m['ranges'])
    assert units['live']==units['rep']
    for sm,diff in ((86,49536),(89,49536),(120,60544)):
        for probe in ('live','rep'):
            rows=list(csv.DictReader((root/'audit'/f'audit{sm}H-{probe}.csv').open()))
            assert len(rows)==14 and len({r['kernel']for r in rows})==14
            assert sum(int(r['new_bytes'])-int(r['previous_bytes']or 0)for r in rows)==diff
            assert sum(bool(r['previous_bytes'])for r in rows)==7
            for r in rows:
                assert r['new_sha256']==(r['measured_sha256']if r['probe'] else r['previous_sha256'])
                assert r['previous_sha256']in ('',r['new_sha256'])
check()
