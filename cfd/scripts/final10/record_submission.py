"""Write the batch destination before detached submission; no process inspection."""
import datetime
import sys
from pathlib import Path
from common import ROOT,dump,sha
from checks import ALLOWED

if len(sys.argv)!=3:raise SystemExit('Expected tmux session and master-log path')
log=Path(sys.argv[2]);status=ROOT/'logs/final10'/(log.name.removesuffix('.master.log')+'.status.json')
dump(ROOT/'config/final10/submission.json',{'session_name':sys.argv[1],'master_log':str(log),'status_log':str(status),
    'authorized_cases':list(ALLOWED),'submitted_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'preparation_sha256':sha(ROOT/'config/final10/preparation.json'),'monitoring_requested':False})
