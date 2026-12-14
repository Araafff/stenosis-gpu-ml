"""User-launched, matched N50 update-input trace. Never a steady verification."""
from pathlib import Path
import collections
import csv
import datetime
import json
import os
import selectors
import signal
import subprocess
import time
import traceback
import numpy as np
from cy_steady_postprocess import sha

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/"build/cy_update_probe"
STATE=["rho_lattice","ux_m_s","uy_m_s","snapshot_stress_gamma_s_1","mu_Pa_s","omega","raw_rho_lattice","raw_ux_m_s","raw_uy_m_s",
       "raw_Pi_xx_lattice","raw_Pi_xy_lattice","raw_Pi_yy_lattice","raw_Pi_norm_squared"]+[f"population_{i}" for i in range(9)]
C=["rho_input","ux_input_lattice","uy_input_lattice","omega_old","momenta_Pi_xx","momenta_Pi_xy","momenta_Pi_yy","raw_Pi_norm_squared",
   "gamma_input_recomputed_lattice","nu0_lattice","nuinf_lattice","lambda_lattice","a","n","omega_parameter_before_update","omega_output","nu_output_lattice","record_valid"]+[f"population_input_{i}" for i in range(9)]+["raw_rho_input","raw_ux_input_lattice","raw_uy_input_lattice","momenta_Pi_norm_squared","reserved31"]
B=["rho_input","ux_input_lattice","uy_input_lattice","omega_before","dx_ux","dx_uy","dy_ux","dy_uy","gamma_input_lattice","nu0_lattice","nuinf_lattice","lambda_lattice","a","n","omega_output","reconstructed_Pi_xx","reconstructed_Pi_xy","reconstructed_Pi_yy","kind","record_valid"]+[f"population_input_{i}" for i in range(9)]+["reserved29","normal0","normal1"]
NAMES=STATE+["collision_"+name for name in C]+["boundary_"+name for name in B]
assert len(NAMES)==86


def safe(value):
    if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if isinstance(value,np.generic):return safe(value.item())
    if isinstance(value,float) and not np.isfinite(value):return "NaN" if np.isnan(value) else "+Inf" if value>0 else "-Inf"
    return value


class Peer:
    def __init__(self,folder,backend,control=False):
        self.folder=folder;folder.mkdir(parents=True)
        self.command=["timeout","--signal=TERM","--kill-after=5s","120",str(BUILD/("probe_"+backend))]+(["--control"] if control else [])
        self.log=(folder/"execution.log").open("wb")
        env=dict(os.environ,OMP_NUM_THREADS="8",OMP_DYNAMIC="FALSE",OMP_MAX_ACTIVE_LEVELS="1")
        self.process=subprocess.Popen(self.command,cwd=folder,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=0,start_new_session=True)
        self.selector=selectors.DefaultSelector();self.selector.register(self.process.stdout,selectors.EVENT_READ)
        self.buffer=b"";self.deadline=time.monotonic()+125

    def command_ready(self,command=None):
        if command is not None:
            self.process.stdin.write((command+"\n").encode());self.process.stdin.flush()
        while time.monotonic()<self.deadline:
            while b"\n" in self.buffer:
                line,self.buffer=self.buffer.split(b"\n",1)
                if line.startswith(b"@TRACE_READY "):
                    _,step,phase=line.decode().split()
                    return int(step),phase
            if self.selector.select(timeout=1):
                block=os.read(self.process.stdout.fileno(),65536)
                if not block:raise RuntimeError(f"Trace executable stopped before readiness: {self.folder}; exit={self.process.poll()}")
                self.log.write(block);self.log.flush();self.buffer+=block
        raise TimeoutError("Trace readiness timed out: "+str(self.folder))

    def snapshot(self):
        data=np.fromfile(self.folder/"snapshot.bin",dtype="<f8")
        if data.size!=501*51*86:raise ValueError("Snapshot shape/precision mismatch")
        return data.reshape(501*51,86)

    def finish(self):
        if self.process.poll() is None:
            try:self.process.stdin.write(b"quit\n");self.process.stdin.flush();self.process.wait(timeout=5)
            except (BrokenPipeError,TimeoutError,subprocess.TimeoutExpired):
                try:os.killpg(self.process.pid,signal.SIGTERM);self.process.wait(timeout=5)
                except (ProcessLookupError,subprocess.TimeoutExpired):
                    if self.process.poll() is None:os.killpg(self.process.pid,signal.SIGKILL);self.process.wait()
        self.selector.close();self.log.close()
        return self.process.returncode


def main():
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out=ROOT/"output"/("cy_update_run_"+stamp);out.mkdir(exist_ok=False)
    result={"status":"RUNNING","steady_verification_passed":False,"tolerances_changed":False,"double_precision":True,
            "stages":[],"first_numerical_state_difference":None,"first_update_input_difference":None,
            "first_original_limit_exceedance":None,"limitations":[
                "First divergence means the first unequal finite numeric value, ignoring signed-zero bit differences, in the observed initialization and every traced stage. This is stricter than agreement tolerances and is not itself failure of those tolerances.",
                "Within a parallel phase the reported representative is the first cell/field in lexicographic array order, not a claim about temporal execution order within that phase; the total unequal-cell count is recorded.",
                "Collision gamma is recomputed read-only from the exact captured incoming cell inputs using the installed operation sequence; the unchanged official collision performs the actual update once.",
                "Boundary gradients are the exact arrays passed to the original reconstruction; all traced tensor components are labelled lattice nonequilibrium stresses, not analytic WSS.",
                "The first short-window arithmetic difference does not by itself prove the cause of every long-time steady discrepancy.",
                "Instrumentation and phase synchronization can change execution ordering. Matched uninstrumented collideAndStream controls are checked; additional diagnostic fields still alter memory layout relative to the original steady executable."]}
    peers=[];recent=collections.deque(maxlen=3);context=[];geometry=None;first_context_written=False
    history=(out/"stage_differences.csv").open("w",newline="");writer=csv.DictWriter(history,fieldnames=["step","phase","field","max_absolute_difference","ix","iy","material"]);writer.writeheader()
    def save(): (out/"result.json").write_text(json.dumps(safe(result),indent=2,allow_nan=False)+"\n")
    def event(a,b,indices,step,phase,allowed=None):
        difference=a[:,indices]!=b[:,indices]
        if allowed is not None:difference&=allowed[:,None]
        difference&=np.isfinite(a[:,indices])&np.isfinite(b[:,indices])
        ids=np.argwhere(difference)
        if not len(ids):return None
        j,k=(int(v) for v in ids[0]);col=indices[k];x,y=divmod(j,51)
        return {"step":step,"phase":phase,"ix":x,"iy":y,"x_m":x*.003/50,"y_m":y*.003/50,
                "material":int(geometry[j]),"field":NAMES[col],"CPU":float(a[j,col]),"GPU":float(b[j,col]),
                "unequal_cells_in_phase":int(np.unique(ids[:,0]).size),"unequal_values_in_phase":int(len(ids)),
                "absolute_difference":float(abs(a[j,col]-b[j,col]))}
    def dump_context(name,items,where):
        with (out/name).open("w",newline="") as stream:
            w=csv.writer(stream);w.writerow(["backend","step","phase","ix","iy","material"]+NAMES)
            for step,phase,aa,bb in items:
                for label,frame in (("cpu",aa),("gpu",bb)):
                    for x in range(max(0,where["ix"]-1),min(501,where["ix"]+2)):
                        for y in range(max(0,where["iy"]-1),min(51,where["iy"]+2)):
                            j=x*51+y;w.writerow([label,step,phase,x,y,int(geometry[j])]+frame[j].tolist())
    try:
        prep=json.loads((BUILD/"preparation.json").read_text());criteria=json.loads((BUILD/"criteria.json").read_text())
        for path,digest in prep["executable_source_hashes"].items():
            if not Path(path).is_file() or sha(path)!=digest:raise ValueError("Prepared artifact changed: "+path)
        for name in ("preparation.json","criteria.json","saved_evidence.json"):(out/name).write_bytes((BUILD/name).read_bytes())
        (out/"schema.json").write_text(json.dumps({"columns":NAMES,"C_RECORD":C,"B_RECORD":B,"units":"State velocities m/s, shear s^-1, viscosity Pa s. All input-record velocities/gradients/shear/stress are lattice quantities; physical gamma=input_gamma/dt. Pi tensors are nonequilibrium momentum flux, not a substituted analytical WSS."},indent=2)+"\n")
        for backend in ("cpu","gpu"):
            peer=Peer(out/"trace"/backend,backend);peers.append(peer)
            result["stages"].append({"backend":backend,"mode":"recorded","command":peer.command})
            if peer.command_ready()!=(0,"after_initialize"):raise ValueError("Unexpected initialization stage")
            text=(peer.folder/"execution.log").read_text()
            expected="CPU_BLOCK_CONFIRMED threads=8" if backend=="cpu" else "GPU_BLOCK_ALLOCATION_CONFIRMED bytes="
            if expected not in text or (backend=="gpu" and "NON_VMM_BRANCHING_COMPILED" not in text):raise RuntimeError("Actual CPU/GPU backend/allocation not confirmed; fallback refused")
        cpu,gpu=peers
        maps=[np.loadtxt(p.folder/"geometry.csv",delimiter=",",skiprows=1,dtype=int) for p in peers]
        np.testing.assert_array_equal(maps[0],maps[1]);geometry=maps[0][:,2]
        configs=[json.loads((p.folder/"run_configuration.json").read_text()) for p in peers]
        if {k:v for k,v in configs[0].items() if k!="backend"}!={k:v for k,v in configs[1].items() if k!="backend"}:raise ValueError("Matched trace configurations differ")
        result["matched_configuration"]=configs[0]
        def inspect(step,phase):
            nonlocal context
            a,b=cpu.snapshot(),gpu.snapshot()
            recent.append((step,phase,a,b))
            for col in (0,3,4,5,9,10,11,12):
                delta=abs(a[:,col]-b[:,col]);finite=np.isfinite(delta)
                if not finite.any():continue
                j=int(np.argmax(np.where(finite,delta,-1)))
                writer.writerow({"step":step,"phase":phase,"field":NAMES[col],"max_absolute_difference":delta[j],"ix":j//51,"iy":j%51,"material":geometry[j]})
            history.flush()
            if result["first_numerical_state_difference"] is None:
                e=event(a,b,list(range(22)),step,phase)
                if e:result["first_numerical_state_difference"]=e;dump_context("first_state_context.csv",list(recent),e)
            input_indices=None;allowed=None
            if phase=="after_collision":input_indices=[22+j for j in list(range(15))+list(range(18,31))];allowed=(a[:,39]==1)&(b[:,39]==1)
            if phase=="after_boundary_processors":input_indices=[54+j for j in list(range(14))+list(range(20,29))+[30,31]];allowed=(a[:,73]==1)&(b[:,73]==1)
            if input_indices is not None and result["first_update_input_difference"] is None:
                e=event(a,b,input_indices,step,phase,allowed)
                if e:
                    result["first_update_input_difference"]=e;dump_context("first_update_input_context.csv",list(recent),e)
                    print("FIRST UPDATE INPUT DIFFERENCE:",e,flush=True)
                    context=[(step,phase,a,b)]
            elif context:context.append((step,phase,a,b))
            # Unlike final-state closure, these inputs and outputs belong to
            # the same recorded local update. Never substitute these values
            # for a solver field. They diagnose input-versus-update mismatch.
            if phase in ("after_collision","after_boundary_processors"):
                offset,output_index,valid_index=(22,15,17) if phase=="after_collision" else (54,14,19)
                closure={}
                for label,frame in (("cpu",a),("gpu",b)):
                    r=frame[frame[:,offset+valid_index]==1,offset:offset+32]
                    if not len(r):raise ValueError("No valid same-phase update records: "+phase)
                    gamma,mu0,muinf,lam,aa,nn=(r[:,j] for j in (8,9,10,11,12,13))
                    predicted_nu=muinf+(mu0-muinf)*(1+(lam*gamma)**aa)**((nn-1)/aa)
                    predicted_omega=1/(.5+3*predicted_nu)
                    closure[label]=float(abs(predicted_omega-r[:,output_index]).max())
                result.setdefault("same_update_OMEGA_closure_history",[]).append({"step":step,"phase":phase,**closure})
            if result["first_original_limit_exceedance"] is None and phase in ("after_initialize","after_completed"):
                for col,key in ((0,"density_max_absolute_lattice"),(3,"shear_rate_max_absolute_s_1"),(4,"viscosity_max_absolute_Pa_s"),(5,"omega_max_absolute")):
                    ids=np.flatnonzero(abs(a[:,col]-b[:,col])>criteria["original_agreement_limits"][key])
                    if len(ids):
                        j=int(ids[0]);result["first_original_limit_exceedance"]={"step":step,"phase":phase,"ix":j//51,"iy":j%51,"material":int(geometry[j]),"field":NAMES[col],"difference":float(abs(a[j,col]-b[j,col])),"unchanged_limit":criteria["original_agreement_limits"][key]};break
            save();return a,b
        last=inspect(0,"after_initialize")
        completed=0
        for step in range(1,criteria["maximum_steps"]+1):
            for command,phase in (("begin","before_collision"),("collide","after_collision"),("stream","after_stream_before_boundaries"),("boundary","after_boundary_processors"),("complete","after_completed")):
                for peer in peers:
                    if peer.command_ready(command)!=(step,phase):raise ValueError("CPU/GPU trace stage mismatch")
                last=inspect(step,phase)
            completed=step
            first=result["first_update_input_difference"]
            if first and completed>=first["step"]+1:break
        result["completed_steps"]=completed;result["physical_time_s"]=completed*.001/50
        if context:dump_context("first_input_following_stages.csv",context,result["first_update_input_difference"])
        for peer in peers:
            if peer.finish()!=0:raise RuntimeError("Recorded child exited unsuccessfully")
        result["control_comparison"]={}
        for index,backend in enumerate(("cpu","gpu")):
            control=Peer(out/"control"/backend,backend,control=True);peers.append(control)
            result["stages"].append({"backend":backend,"mode":"uninstrumented_control","command":control.command})
            if control.command_ready()!=(0,"after_initialize") or control.command_ready("run "+str(completed))!=(completed,"after_completed"):raise ValueError("Control stage mismatch")
            data=control.snapshot();delta=abs(data[:,:22]-last[index][:,:22])
            values={key:float(delta[:,col].max()) for col,key in ((0,"density_max_absolute_lattice"),(3,"shear_rate_max_absolute_s_1"),(4,"viscosity_max_absolute_Pa_s"),(5,"omega_max_absolute"))}
            values["velocity_max_absolute_m_s"]=float(delta[:,1:3].max())
            result["control_comparison"][backend]={"differences":values,
                "additional_diagnostics_without_invented_tolerances":{"raw_Pi_tensor_max_absolute_lattice":float(delta[:,9:12].max()),"population_max_absolute":float(delta[:,13:22].max())},
                "passed":all(v<=criteria["original_agreement_limits"][k] for k,v in values.items())}
            if control.finish()!=0:raise RuntimeError("Control child failed")
        passed=all(v["passed"] for v in result["control_comparison"].values())
        result["status"]="INSTRUMENTATION_SENSITIVE" if not passed else "FIRST_UPDATE_INPUT_DIFFERENCE_CAPTURED" if result["first_update_input_difference"] else "NO_UPDATE_INPUT_DIFFERENCE_WITHIN_SHORT_WINDOW"
        result["interpretation"]="Inspect the first recorded input field and its prior state/stage context. Exact nonzero differences can be normal arithmetic roundoff; no steady PASS follows from this trace. If no input divergence is observed, this bounded early window cannot identify the long-time cause."
    except Exception as error:
        result.update(status="ERROR",reason=f"{type(error).__name__}: {error}");(out/"error.log").write_text(traceback.format_exc())
    finally:
        for peer in peers:
            try:
                if not peer.log.closed:peer.finish()
            except Exception:pass
            (peer.folder/"snapshot.bin").unlink(missing_ok=True)
        history.close()
        protected=json.loads((BUILD/"protected_before.json").read_text())
        changed=[p for p,h in protected.items() if not Path(p).is_file() or sha(p)!=h]
        result["protected_original_files_unchanged"]=not changed
        if changed:result.update(status="FAIL_PRESERVATION",changed_paths=changed)
        save();print("Result:",result["status"],"\nOutput:",out,flush=True)
    return 0 if result["status"]=="FIRST_UPDATE_INPUT_DIFFERENCE_CAPTURED" else 2


if __name__=="__main__":raise SystemExit(main())
