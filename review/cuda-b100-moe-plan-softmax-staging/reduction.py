"""Recompile the isolated helpers with and without the dead shuffle reduction."""
from pathlib import Path
import words

for kit in ("adapt", "nostep"):
    unit = words.compile_unit(Path.cwd(), "120a", "proof", kit=kit)
    for count in (1, 2, 4, 8):
        entry = "select_plan_wide_kernel_8-0-" + str(count)
        print(kit, entry, len(unit[entry]))
