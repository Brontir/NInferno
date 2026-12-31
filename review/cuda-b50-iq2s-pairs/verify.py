import io, contextlib, runpy, sys
from pathlib import Path
with contextlib.redirect_stdout(sys.stderr):
    runpy.run_path(str(Path(__file__).with_name('recompute.py')),run_name='__main__')
sys.stdout.buffer.write(Path(__file__).with_name('cells.csv').read_bytes())
