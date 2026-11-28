"""Remove duplicate LC_RPATH entries from the compiled python-fsps extension (macOS).

Recent macOS versions refuse to load a library that lists the same rpath more
than once, which the conda-forge Fortran toolchain can produce. This keeps one
copy of each rpath and re-signs the library. Does nothing on other platforms.
"""

import subprocess
import sys
from pathlib import Path


def main():
    if sys.platform != "darwin":
        return
    import importlib.util
    spec = importlib.util.find_spec("fsps")
    if spec is None or spec.submodule_search_locations is None:
        print("python-fsps is not installed; nothing to fix")
        return
    for lib in Path(list(spec.submodule_search_locations)[0]).glob("_fsps*.so"):
        out = subprocess.run(["otool", "-l", str(lib)], capture_output=True, text=True, check=True).stdout
        lines = out.splitlines()
        rpaths = [lines[i + 2].split()[1] for i, ln in enumerate(lines) if "LC_RPATH" in ln]
        dups = {p for p in rpaths if rpaths.count(p) > 1}
        if not dups:
            print(f"{lib.name}: rpaths OK")
            continue
        for p in dups:
            for _ in range(rpaths.count(p) - 1):
                subprocess.run(["install_name_tool", "-delete_rpath", p, str(lib)], check=True)
        subprocess.run(["codesign", "--force", "--sign", "-", str(lib)], check=True)
        print(f"{lib.name}: removed duplicate rpaths {sorted(dups)}")


if __name__ == "__main__":
    main()
