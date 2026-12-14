"""Inspect source and prepare isolated copies; never execute a test binary."""
from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1];OLB=Path('/home/exouser/software/olb-1.9r0');PILOT=ROOT.parent/'stenosis_pilot'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[p for p in (OLB/'src').rglob('*') if p.is_file()]+[OLB/'config.mk']
for directory in ('newtonian_flow_check','carreau_yasuda_flow_check','stenosis_pilot'):
    paths += [p for p in (ROOT.parent/directory).rglob('*') if p.is_file()]
before={str(p):sha(p) for p in paths}
for name in ('pilot_dynamics.h','local_end_boundaries.h'):(ROOT/'src'/name).write_bytes((PILOT/'src'/name).read_bytes())
example=OLB/'examples/laminar/poiseuille2d'
(ROOT/'src/case.h').write_bytes((example/'case.h').read_bytes())
s=(example/'poiseuille2d.cpp').read_text().replace('set<RESOLUTION>(50)','set<RESOLUTION>(8)').replace('set<MAX_PHYS_T>(30.)','set<MAX_PHYS_T>(0.1)').replace('set<VTK_ENABLED>(true)','set<VTK_ENABLED>(false)').replace('set<GNUPLOT_ENABLED>(true)','set<GNUPLOT_ENABLED>(false)')
s=s.replace('MyCase myCase(myCaseParameters, mesh);','''MyCase myCase(myCaseParameters, mesh);
  if (myCase.getLattice(NavierStokes{}).getBlock(0).getPlatform()!=Platform::GPU_CUDA)
    throw std::runtime_error("CPU fallback refused");
  std::cout << "GPU_BLOCK_ALLOCATION_CONFIRMED official example" << std::endl;''')
(ROOT/'src/official_poiseuille2d.cpp').write_text(s)
column=OLB/'src/core/platform/gpu/cuda/column.hh';text=column.read_text()
hits=[]
for p in (OLB/'src').rglob('*'):
    if p.is_file():
        try:
            if 'FEATURE_GPU_CYCLIC_BRANCHING' in p.read_text():hits.append(str(p))
        except UnicodeError:pass
inspection={'OpenLB_version':'1.9r0','source':str(OLB),'cyclic_allocator':str(column),'VMM_call_lines':{name:[i for i,line in enumerate(text.splitlines(),1) if name+'(' in line] for name in ('cuMemAddressReserve','cuMemCreate','cuMemMap','cuMemSetAccess')},'FEATURE_GPU_CYCLIC_BRANCHING_source_hits':hits,'non_VMM_configuration_supported_locally':False,'conclusion':'The installed CyclicColumn::Data allocator uses VMM unconditionally. No locally supported branching switch found; defining an absent feature is not a workaround.','remaining_requirement':'GPU/vGPU/driver configuration that exposes functional CUDA VMM, OR a separately authorized OpenLB version/backport with an inspected supported non-VMM population allocator. No installation/driver changes authorized or performed.','pilot_custom_components':'Exact source copies compiled separately; compilation and runtime results required, never inferred from stock example success.'}
(ROOT/'build/source_inspection.json').write_text(json.dumps(inspection,indent=2)+'\n')
criteria={'purpose':'Small transient GPU compatibility and regression check, not complete solver verification or performance benchmark','precision':'double','channel':{'N':12,'L_m':.012,'H_m':.003,'rho_kg_m3':1060,'mu0_Pa_s':.16,'muinf_Pa_s':.0035,'lambda_s':8.2,'a':.64,'n':.2128,'dt_s':.04/144,'steps':200,'inlet_gauge_pressure_Pa':.1,'outlet_gauge_pressure_Pa':0,'initial_velocity':0},'CPU_GPU_criteria':{'velocity_relative_L2':1e-8,'velocity_max_absolute_m_s':1e-10,'density_max_absolute_lattice':1e-10,'viscosity_max_absolute_Pa_s':1e-9,'all_fields_finite':True,'coordinate_and_row_match':True},'bounds':{'per_compile_or_build_seconds':900,'per_execution_seconds':60,'maximum_GPU_memory_MiB':512},'runtime':'Synchronized collide/stream loop only, 200 steps; warmup and full steady convergence not assessed; report measured timings without promising speedup.','stock_channel_boundary_limit':'Built-in interpolated boundaries are tested only for execution compatibility; the known variable-viscosity boundary-consistency issue is not solved by CPU/GPU agreement. Pilot boundaries are tested separately.','figures':'No figures required. PNG only if added later.'}
(ROOT/'build/accuracy_criteria.json').write_text(json.dumps(criteria,indent=2)+'\n')
(ROOT/'build/protected_before.json').write_text(json.dumps(before,indent=2)+'\n')
for path,digest in before.items():assert sha(Path(path))==digest
print('PREPARED source inspection and isolated case copies; no test binaries executed.')
