"""Record the submission destination before tmux starts; no process inspection."""
import datetime
import sys
from common import ROOT,dump,sha

if len(sys.argv)!=3:raise SystemExit('Expected session and log path')
dump(ROOT/'config/submission.json',{'case_id':'case_001','session_name':sys.argv[1],'console_log':sys.argv[2],
     'submitted_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'preparation_sha256':sha(ROOT/'config/preparation.json'),
     'models':['newtonian','carreau_yasuda'],'other_cases_authorized':False,'monitoring_requested':False})
