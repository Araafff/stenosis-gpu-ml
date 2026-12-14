"""Remove known preflight exports/caches only; preserve numerical raw results."""
import shutil
from common import ROOT,dump


def cleanup():
    removed=[]
    for path in (ROOT/'logs/geometry_checks').glob('*/openlb'):
        shutil.rmtree(path);removed.append(str(path.relative_to(ROOT)))
    for path in (ROOT/'tmp',ROOT/'build/tmp'):
        if path.exists() and not any(p.is_file() for p in path.rglob('*')):
            shutil.rmtree(path);removed.append(str(path.relative_to(ROOT)))
    for path in (ROOT/'scripts').rglob('__pycache__'):
        shutil.rmtree(path);removed.append(str(path.relative_to(ROOT)))
    dump(ROOT/'logs/cleanup.json',{'removed_task_scratch':removed,'preserved':'source, configs, required builds, wall-link audit CSVs, raw results, numerical checkpoints, useful logs and final figures'})
    return removed


if __name__=='__main__':print(cleanup())
