"""Prepare exactly cases 051--060 using the completed through50 workflow."""

import csv
import json
import math
from pathlib import Path
import re
import shutil


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PREVIOUS = ROOT / 'scripts/through50'
ALLOWED = tuple(f'case_{i:03d}' for i in range(51, 61))


def write_new(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as output:
        output.write(text)


def main():
    prior = json.loads((ROOT/'config/through50/status.json').read_text())
    if prior['status'] not in ('COMPLETED', 'COMPLETED_WITH_PENDING_REVIEW') or prior['pipeline_exit_code'] != 0:
        raise ValueError('Previous batch must be terminal and successful before preparation')
    with (ROOT/'dataset.csv').open(newline='') as handle:
        accepted = tuple(row['case_id'] for row in csv.DictReader(handle))
    with (ROOT/'pending_review.csv').open(newline='') as handle:
        pending = tuple(row['case_id'] for row in csv.DictReader(handle))
    if len(accepted) != len(set(accepted)) or len(pending) != len(set(pending)):
        raise ValueError('Duplicate accepted/pending records')
    if set(accepted) & set(pending) or set(accepted) | set(pending) != {f'case_{i:03d}' for i in range(1, 51)}:
        raise ValueError('Existing accepted/pending cases do not account for exactly cases 001--050')
    for cid in ALLOWED:
        case = ROOT/'cases'/cid
        if any((case/name).exists() for name in ('execution_config.json','metrics.json','geometry.png')):
            raise ValueError(f'Existing prepared/output files must be reviewed: {cid}')
        if any(any((case/model).iterdir()) for model in ('newtonian','carreau_yasuda')):
            raise ValueError(f'Existing model outputs preserved: {cid}')

    names = ('common.py','checks.py','postprocess.py','wall_stress.py','review_policy.py',
             'pending_index.py','pair_checks.py','run_through50.py','record_submission.py',
             'tmux_entry.sh','build_solver.sh')
    for name in names:
        text = (PREVIOUS/name).read_text().replace('through50', 'final10')
        text = text.replace('range(21,51)', 'range(51,61)')
        for old, new in (('021--050','051--060'),('021--case_050','051--case_060'),
                         ('021 through case_050','051 through case_060'),('021--case_050','051--case_060'),
                         ('case_021','case_051'),('case_050','case_060'),('All 30 cases','All 10 cases'),
                         ('30 pairs/60 simulations','10 pairs/20 simulations'),('/30 accepted=','/10 accepted=')):
            text = text.replace(old,new)
        if name == 'common.py':
            text = re.sub(r'^PRESERVED=.*$', 'PRESERVED='+repr(accepted), text, flags=re.M)
            text = re.sub(r'^EXCLUDED=.*$', 'EXCLUDED='+repr(pending), text, flags=re.M)
        if name == 'checks.py':
            old = "{'next20' if int(case_id[-3:])<=32 else 'through40' if int(case_id[-3:])<=40 else 'final10'}"
            if old not in text:
                raise ValueError('Production binary-selector pattern changed')
            text = text.replace(old,'final10')
        destination = 'run_final10.py' if name == 'run_through50.py' else name
        write_new(HERE/destination, text)

    submit = (ROOT/'submit_through50.sh').read_text().replace('through50','final10')
    submit = submit.replace('021_050','051_060').replace('case_021','case_051').replace('case_050','case_060')
    write_new(ROOT/'submit_final10.sh', submit)

    solver = HERE/'solver'
    solver.mkdir()
    for source in (PREVIOUS/'solver').glob('*.h'):
        if source.name != 'authorized_cases.h':
            shutil.copy2(source, solver/source.name)
    text = (PREVIOUS/'solver/through50.cpp').read_text().replace('through50','final10')
    text = text.replace('caseNumber<41||caseNumber>50','caseNumber<51||caseNumber>60')
    text = text.replace('caseNumber-41','caseNumber-51').replace('041 through 050','051 through 060')
    text = text.replace('041--050','051--060')
    write_new(solver/'final10.cpp',text)

    # Reuse the production configuration/geometry generator with the reuse branch
    # excluded for this entirely unstarted range.
    text = (PREVIOUS/'prepare_cases.py').read_text().replace('through50','final10')
    text = text.replace('case_021','case_051').replace('case_050','case_060').replace('021--050','051--060')
    text = text.replace('30 sequential','10 sequential').replace('Prepared exactly 30 cases','Prepared exactly 10 cases')
    text = text.replace("'reused_prepared_cases':[f'case_{i:03d}' for i in range(21,41)]", "'reused_prepared_cases':[]")
    text = text.replace('range(41,51)','range(51,61)')
    start = text.index('        if int(cid[-3:])<=40:')
    end = text.index("        S=f['S_height_reduction']", start)
    text = text[:start] + text[end:]
    write_new(HERE/'prepare_cases.py',text)

    with (ROOT/'case_plan.csv').open(newline='') as handle:
        plan = {row['case_id']:row for row in csv.DictReader(handle)}
    rows = []
    for cid in ALLOWED:
        row = plan[cid]
        reduction, length, velocity = (float(row[key]) for key in
                                     ('S_height_reduction','full_stenosis_length_m','Umean_m_per_s'))
        scale = 1
        while (2*velocity/(1-reduction))*(2e-6/scale)/3e-5*math.sqrt(3) > 0.03:
            scale *= 2
        if scale not in (1,2,4):
            raise ValueError(f'No supported production timestep for {cid}')
        rows.append(f'  {{{int(cid[-3:])}, {reduction:.17g}, {length:.17g}, {velocity:.17g}, {scale}}}')
    header = ('#pragma once\n// Exact authorized cases 051--060 from the existing case plan.\n'
              'namespace final10 {\nstruct CaseInput {int number;double reduction,length,meanVelocity;int scale;};\n'
              'inline constexpr CaseInput cases[]{\n'+',\n'.join(rows)+'\n};\n}\n')
    write_new(solver/'authorized_cases.h',header)
    for folder in ('config/final10/cases','logs/final10','scripts/.build/final10'):
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    print(f'Prepared isolated workflow for exactly {len(ALLOWED)} cases; preserving {len(accepted)} accepted and {len(pending)} pending cases')


if __name__ == '__main__':
    main()
