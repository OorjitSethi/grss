"""Check geometric observation derivatives and the fit/prediction split."""
import json
import numpy as np
import pandas as pd
import fit as f

g=f.raw.native_grss()
base,ades=f.load_fitter(g)
Fitter=f.geometric_fitter_class(base,g)
jd,earth=f.p.horizons('399','Earth')
sim=g.PropSimulation('validation_frame',float(jd[4]-2400000.5),440,str(f.raw.KERNELS)+'/')
sim.map_ephemeris()
sun=np.asarray([sim.get_spiceBody_state(float(t-2400000.5),'Sun') for t in jd])
sim.unmap_ephemeris()
checks=[]
for command,name in f.p.OBJECTS:
    _,reference=f.p.horizons(command,name)
    obs=f.observations(ades,jd,reference,earth)
    altered=reference.copy()
    altered[f.FIT_LAST+1:,:3]+=100. # Later truth states must not affect fit inputs.
    pd.testing.assert_frame_equal(obs,f.observations(ades,jd,altered,earth))
    initial=json.loads((f.raw.OUT/f'{name.lower()}_initial_state.json').read_text())
    guess=dict(t=initial['epoch_mjd_tdb'],**dict(zip(
        ['x','y','z','vx','vy','vz'],initial['input_grss_barycentric_au_day'])))
    fit=Fitter(guess,obs,cov_init=np.eye(6),de_kernel=440)
    fit.target_name=name; fit.integration_tolerance=1e-13
    fit.observer_barycentric=earth[:31]+sun[:31]
    fit.reject_outliers=False
    fit.analytic_partials=True
    _,analytic=fit.compute_residuals_and_partials()
    fit.analytic_partials=False
    _,numeric=fit.compute_residuals_and_partials()
    relative=np.linalg.norm(analytic-numeric,axis=0)/np.linalg.norm(analytic,axis=0)
    assert relative.max()<1e-5,(name,relative)
    checks.append(dict(object=name,held_out_truth_mutation_leaves_fit_inputs_identical=True,
        analytic_vs_finite_difference_relative_errors=relative.tolist(),
        actual_filter_lsq_inherited=Fitter.filter_lsq is base.filter_lsq))
    print(name,relative.max())
(f.OUT/'validation').mkdir(parents=True,exist_ok=True)
(f.OUT/'validation/derivatives_and_split.json').write_text(json.dumps(checks,indent=2)+'\n')
