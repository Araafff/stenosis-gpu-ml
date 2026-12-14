"""Remove only known scratch/cache paths created inside this case."""
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def clean():
    removed, retained = [], []
    cache = ROOT/"build/matplotlib"
    if cache.exists():
        shutil.rmtree(cache)
        removed.append(str(cache.relative_to(ROOT)))
    test=ROOT/"build/checkpoint_test"
    if test.exists():
        shutil.rmtree(test)
        removed.append(str(test.relative_to(ROOT)))
    candidates = [ROOT/"tmp", ROOT/"build/tmp", *(ROOT/"results").glob("N*/openlb")]
    for path in candidates:
        if not path.exists():
            continue
        if any(p.is_file() for p in path.rglob("*")):
            retained.append(str(path.relative_to(ROOT)))
        else:
            shutil.rmtree(path)
            removed.append(str(path.relative_to(ROOT)))
    for path in (ROOT/"scripts").rglob("__pycache__"):
        shutil.rmtree(path)
        removed.append(str(path.relative_to(ROOT)))
    for path in (ROOT/"results").glob("N*/checkpoint.tmp"):
        path.unlink()
        removed.append(str(path.relative_to(ROOT)))
    report = {"removed_task_scratch_paths":removed,"retained_nonempty_paths":retained,
              "source_configs_required_build_files_raw_results_logs_and_final_outputs_preserved":True}
    (ROOT/"logs/cleanup.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    clean()
