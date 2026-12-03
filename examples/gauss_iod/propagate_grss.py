"""Native GRSS propagation controls and Gauss candidate selection."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig
import numpy as np
import reference as p

REPO = p.HERE.parents[1]
OUT = p.HERE/'results/propagation'
KERNELS = Path(os.environ.get('GRSS_KERNEL_PATH', REPO/'grss/kernels')).expanduser().resolve()


def native_grss():
    """Load the actual compiled extension without automatic package downloads."""
    suffix=sysconfig.get_config_var('EXT_SUFFIX')
    explicit=os.environ.get('GRSS_NATIVE_PATH')
    candidates=[Path(explicit).expanduser()] if explicit else []
    candidates += [REPO/'grss'/('libgrss'+suffix), REPO/'build'/('libgrss'+suffix)]
    for path in candidates:
        if path.is_file():
            if 'libgrss' in sys.modules:
                return sys.modules['libgrss']
            spec=importlib.util.spec_from_file_location('libgrss',path)
            native=importlib.util.module_from_spec(spec)
            sys.modules['libgrss']=native
            spec.loader.exec_module(native)
            return native
    raise RuntimeError('Build GRSS for this Python, or set GRSS_NATIVE_PATH to its compiled libgrss extension. See examples/gauss_iod/README.md.')


def angular_error(predicted, observed):
    predicted = predicted/np.linalg.norm(predicted)
    return float(np.arctan2(np.linalg.norm(np.cross(predicted, observed)), predicted@observed))


def compare(g, iod, command, name, jd, earth, tolerance=1e-11):
    OUT.mkdir(parents=True, exist_ok=True)
    ref_jd, ref = p.horizons(command, name)
    np.testing.assert_array_equal(jd, ref_jd)
    mjd = jd-2400000.5
    t0 = float(mjd[p.OBS[1]])
    los = ref[:,:3]-earth[:,:3]
    los /= np.linalg.norm(los,axis=1)[:,None]
    ra = np.arctan2(los[:,1],los[:,0])
    dec = np.arctan2(los[:,2],np.hypot(los[:,0],los[:,1]))
    candidates = iod.gauss_iod(mjd[p.OBS],ra[p.OBS],dec[p.OBS],earth[p.OBS,:3],p.MU)
    zoom_jd, zoom_ref = p.horizons(command,name,zoom=True)
    # Integrate from Gauss's middle epoch; evaluate daily states and the close-up.
    eval_jd = np.unique(np.r_[jd[p.OBS[1]:],zoom_jd])
    eval_mjd = eval_jd-2400000.5
    sim = g.PropSimulation(name+'_Gauss_GRSS',t0,440,str(KERNELS)+'/')
    # Do not attract a Ceres/Pallas/Vesta clone toward its own kernel trajectory.
    removed_self = name in {body.name for body in sim.spiceBodies}
    if removed_self:
        sim.remove_body(name)
    perturbers = [body.name for body in sim.spiceBodies]
    sim.map_ephemeris()
    sun = np.array([sim.get_spiceBody_state(float(t),'Sun') for t in eval_mjd])
    sim.unmap_ephemeris()
    sun0 = sun[np.searchsorted(eval_jd,jd[p.OBS[1]])]
    initial_states = [s.state for s in candidates]+[ref[p.OBS[1]]]
    for index,helio in enumerate(initial_states):
        state = helio+sun0  # Position AND velocity, heliocentric -> barycentric.
        body=g.IntegBody(f'{name}_{index}',t0,0.,0.,
                         state[:3].tolist(),state[3:].tolist(),g.NongravParameters())
        # These are alternative massless trajectories, not bodies whose mutual
        # close approaches should be logged. This does not change force terms.
        body.logCA=False
        sim.add_integ_body(body)
    sim.set_integration_parameters(float(eval_mjd[-1]),eval_mjd.tolist(),
                                   False,False,False,tolInteg=tolerance)
    sim.integrate()
    np.testing.assert_allclose(np.array(sim.tEval),eval_mjd,rtol=0,atol=1e-10)
    states = np.array(sim.xIntegEval).reshape(len(eval_mjd),len(initial_states),6)
    states = states-sun[:,None,:]  # Barycentric -> heliocentric for the comparison.
    if not np.isfinite(states).all():
        raise ValueError(name+': non-finite integrated state')
    np.testing.assert_allclose(states[0],initial_states,rtol=0,atol=1e-12)
    daily_indices = np.searchsorted(eval_jd,jd[p.OBS[1]:])
    np.testing.assert_array_equal(eval_jd[daily_indices],jd[p.OBS[1]:])
    validation_idx = np.searchsorted(eval_jd,jd[p.VALIDATION])
    scores = [angular_error(states[validation_idx,k,:3]-earth[p.VALIDATION,:3],los[p.VALIDATION])
              for k in range(len(candidates))]
    chosen = int(np.argmin(scores))
    selected = candidates[chosen]
    recovered = np.full_like(ref,np.nan)
    recovered[p.OBS[1]:] = states[daily_indices,chosen]
    control = np.full_like(ref,np.nan)
    control[p.OBS[1]:] = states[daily_indices,-1]
    two_body = np.array([iod.propagate_two_body(selected.state,float(t-t0),p.MU) for t in mjd])
    error = np.linalg.norm(recovered[:,:3]-ref[:,:3],axis=1)*p.AU_KM
    control_error = np.linalg.norm(control[:,:3]-ref[:,:3],axis=1)*p.AU_KM
    old_error = np.linalg.norm(two_body-ref[:,:3],axis=1)*p.AU_KM
    held = np.arange(len(jd))>p.VALIDATION
    metrics = dict(object=name,candidates=len(candidates),chosen_candidate=chosen,
        validation_errors_arcsec=(np.array(scores)*206264.806247).tolist(),
        initial_position_error_km=float(np.linalg.norm(selected.state[:3]-ref[p.OBS[1],:3])*p.AU_KM),
        mean_error_km=float(error[held].mean()),max_error_km=float(error[held].max()),
        day_180_error_km=float(error[-1]),samples=int(held.sum()),
        same_candidate_two_body_day_180_error_km=float(old_error[-1]),
        exact_start_grss_day_180_error_km=float(control_error[-1]),
        exact_start_grss_max_error_km=float(np.nanmax(control_error)),
        removed_self_perturber=removed_self,perturbers=perturbers,
        integration_tolerance=tolerance)
    # A 10-km control gate catches origin, epoch, units, and dynamics mistakes.
    if metrics['exact_start_grss_max_error_km']>10:
        raise ValueError(f'{name}: exact-start GRSS control exceeds 10 km; inspect setup before using results.')
    output=np.column_stack([jd,recovered[:,:3],ref[:,:3],error,old_error,control_error])
    np.savetxt(OUT/f'{name.lower()}_comparison.csv',output[p.OBS[1]:],delimiter=',',
        header='jd_tdb,grss_x_au,grss_y_au,grss_z_au,jpl_x_au,jpl_y_au,jpl_z_au,gauss_grss_error_km,same_gauss_two_body_error_km,exact_start_grss_control_error_km',comments='')
    (OUT/f'{name.lower()}_initial_state.json').write_text(json.dumps(dict(
        epoch_mjd_tdb=t0,gauss_heliocentric_au_day=selected.state.tolist(),
        sun_barycentric_au_day=sun0.tolist(),
        input_grss_barycentric_au_day=(selected.state+sun0).tolist()),indent=2)+'\n')
    print(f"{name}: Gauss + GRSS {error[-1]:,.1f} km; same Gauss + two-body {old_error[-1]:,.1f} km; "
          f"exact-start GRSS control {control_error[-1]*1000:,.2f} m",flush=True)
    return dict(name=name,jd=jd,reference=ref,recovered=recovered[:,:3],
        error=error,old_error=old_error,control_error=control_error,held_out=held,metrics=metrics,
        zoom_reference=zoom_ref,zoom_recovered=states[np.searchsorted(eval_jd,zoom_jd),chosen,:3])
