"""Tabulate ptxas register counts, stack and spills for the added and existing CTAs."""
from pathlib import Path
import re,csv,sys
report=csv.writer(sys.stdout,lineterminator='\n')
report.writerow('phase gpu heads kvheads query_owners stack_B spill_stores_B spill_loads_B registers'.split())
for phase in ('twin','joint','twin0','joint0'):
    for path in sorted((Path(__file__).parent/'samples'/phase).glob('*/test.log')):
        text=path.read_text('utf8')
        for fn in text.split('Function properties for ')[1:]:
            m=re.match(r'\w*17CausalPromptShapeINS1_15K8v4PromptCodecELi([24])ELi1ELb1EEENS1_14CausalGeometryILi256ELi(\d+)ELi(\d+)',fn)
            if not m:continue
            warps,q,k=m.groups()
            frame=re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',fn)
            reg=re.search(r'Used (\d+) registers',fn)
            if not frame or not reg:raise RuntimeError(path.parent.name)
            report.writerow([phase,path.parent.name,q,k,warps,*frame.groups(),reg.group(1)])
