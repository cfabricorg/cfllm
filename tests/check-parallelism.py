"""Flag new kernel entry points missing from the inference audit."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
src = root / "src"
doc = (root / "doc/parallelism.md").read_text()
makefile = (root / "Makefile").read_text().replace("\\\n", " ")
ptx = re.search(r"^PTX\s*:=.*$", makefile, re.M)
if not ptx:
    raise SystemExit("Cannot find the PTX build list")
# Include appended grids and optional native variants as well as the base list.
grids = re.findall(r"^(?:\w+_)?PTX\s*[:+]=.*$", makefile, re.M)
names = set(re.findall(r"(\w+)\.ptx", " ".join(grids)))
for path in src.rglob("*.chpl"):
    names.update(re.findall(r"\bexport\s+proc\s+(\w+)", path.read_text()))
for path in src.rglob("*.metal"):
    names.update(re.findall(r"\bkernel\s+void\s+(\w+)", path.read_text()))
missing = sorted(name for name in names if f"`{name}`" not in doc)
if missing:
    raise SystemExit("Update doc/parallelism.md for " + ", ".join(missing))
print(f"Found all {len(names)} distinct Metal, PTX and exported Chapel names in the audit.")
