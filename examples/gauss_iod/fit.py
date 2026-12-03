"""Our Gauss guess -> GRSS FitSimulation.filter_lsq -> held-out JPL states.

Uses noise-free geometric directions from the existing cached Horizons vectors.
An observation-model adapter keeps geometric directions geometric (no light
time or aberration). The integrator, least-squares loop, state transition matrices,
weighting, and state correction are the actual repository GRSS implementation.
"""
import argparse
from datetime import date,timedelta
import hashlib
import importlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import reference as p
import propagate_grss as raw

os.environ['OMP_NUM_THREADS']='1'

OUT=p.HERE/'results/fit_31'
REPO=p.HERE.parents[1]
FIT_LAST=30  # Jan 31. Only subsequent dates enter the prediction score.
DE_KERNEL=440
AS_PER_RAD=180/np.pi*3600


def fit_dates():
    start=date(2026,1,1)
    return start+timedelta(days=FIT_LAST),start+timedelta(days=FIT_LAST+1)


def load_fitter(g):
    """Load real GRSS fitting modules without package-level bulk downloads.

    The only station in this experiment is Earth's center. Its metadata is
    explicit, rather than downloading unrelated observatory catalogs/debias maps.
    No solver or fitter functions are replaced by this import setup.
    """
    metadata=OUT/'geocenter_metadata'
    (metadata/'fit').mkdir(parents=True,exist_ok=True)
    (metadata/'fit/codes.json').write_text(json.dumps({'500':[0.,0.,0.]}))
    (metadata/'fit/special_codes.json').write_text(json.dumps(
        dict(gaia=[],occultation=[],spacecraft=[],roving=[])))
    root=types.ModuleType('grss'); root.__path__=[str(REPO/'grss')]
    root.libgrss=g
    sys.modules['grss']=root; sys.modules['grss.libgrss']=g
    fit_package=types.ModuleType('grss.fit'); fit_package.__path__=[str(REPO/'grss/fit')]
    sys.modules['grss.fit']=fit_package
    utils=importlib.import_module('grss.utils')
    utils.grss_path=str(metadata)
    module=importlib.import_module('grss.fit.fit_simulation')
    return module.FitSimulation,importlib.import_module('grss.fit.fit_ades')


def geometric_fitter_class(base,g):
    class GeometricFit(base):
        """Configure FitSimulation for this synthetic geometric-angle experiment."""
        def check_convergence(self,delta_x):
            super().check_convergence(delta_x)
            # Uniform nominal 1-arcsec weights can stop this noise-free test
            # after two updates. Allow four updates before the usual check.
            if self.n_iter<4:
                self.converged=False

        def get_prop_sims(self):
            sims=[]
            for indices,backward in [(self.past_obs_idx,True),(self.future_obs_idx,False)]:
                if len(indices)==0:
                    sims.append(None); continue
                times=self.obs.loc[indices,'obsTimeMJDTDB'].to_numpy()
                if backward:
                    times=times[::-1]
                sim=g.PropSimulation(self.name+('_past' if backward else '_future'),
                                     self.t_sol,DE_KERNEL,str(raw.KERNELS)+'/')
                if self.target_name in {b.name for b in sim.spiceBodies}:
                    sim.remove_body(self.target_name)
                # Geometric directions and TDB times match the cached vector data.
                sim.set_integration_parameters(float(times[-1]),times.tolist(),
                    False,False,False,tolInteg=self.integration_tolerance)
                sims.append(sim)
            return tuple(sims)

        def check_and_add_events(self,past,future,body,events):
            result=super().check_and_add_events(past,future,body,events)
            # Alternative finite-difference clones must not log mutual encounters.
            for sim in result:
                if sim is not None:
                    bodies=sim.integBodies
                    for b in bodies:
                        b.logCA=False
                    sim.integBodies=bodies
            return result

        def get_computed_obs(self,past,future,integ_body_idx):
            arrays=[np.asarray(sim.xIntegEval) for sim in (past,future) if sim is not None]
            states=np.concatenate(arrays,axis=0)[:,6*integ_body_idx:6*(integ_body_idx+1)]
            times=np.concatenate([np.asarray(sim.tEval) for sim in (past,future) if sim is not None])
            np.testing.assert_allclose(times,self.obs.obsTimeMJDTDB,rtol=0,atol=1e-10)
            relative=states-self.observer_barycentric
            x,y,z=relative[:,:3].T; vx,vy,vz=relative[:,3:].T
            rho=np.hypot(x,y); r2=x*x+y*y+z*z
            ra=np.degrees(np.arctan2(y,x))%360
            observed=self.obs.ra.to_numpy()
            ra=observed+(ra-observed+180)%360-180
            dec=np.degrees(np.arctan2(z,rho))
            computed=np.column_stack([ra*self.obs.cosDec.to_numpy(),dec])*3600
            rates=np.column_stack([(x*vy-y*vx)/(rho*rho)*self.obs.cosDec.to_numpy(),
                (vz*rho-z*(x*vx+y*vy)/rho)/r2])*AS_PER_RAD
            return computed,rates

        def get_analytic_partials(self,past,future):
            """Geometric RA/Dec derivatives times GRSS's propagated native STM."""
            states=np.concatenate([np.asarray(sim.xIntegEval) for sim in (past,future) if sim is not None])
            partials=np.empty((self.n_obs,6))
            relative=states[:,:6]-self.observer_barycentric
            for index,state in enumerate(states):
                x,y,z=relative[index,:3]
                rho2=x*x+y*y; rho=np.sqrt(rho2); r2=rho2+z*z
                h=np.zeros((2,6))
                h[0,:3]=[-y/rho2,x/rho2,0]
                h[0]*=self.obs.cosDec.iloc[index]
                h[1,:3]=[-x*z/(r2*rho),-y*z/(r2*rho),rho/r2]
                stm=np.asarray(g.reconstruct_stm(state[6:]))[:6,:6]
                partials[2*index:2*index+2]=AS_PER_RAD*h@stm
            return partials
    return GeometricFit


def observations(ades,jd,reference,earth):
    n=FIT_LAST+1
    data={name:([None]*n if dtype=='str' else np.full(n,np.nan))
          for name,dtype in ades.ades_column_types.items()}
    obs=pd.DataFrame(data)
    los=reference[:n,:3]-earth[:n,:3]
    obs['permID']='benchmark'; obs['provID']=''; obs['mode']='CCD'; obs['stn']='500'
    obs['selAst']='A'; obs['ra']=np.degrees(np.arctan2(los[:,1],los[:,0]))%360
    obs['dec']=np.degrees(np.arctan2(los[:,2],np.hypot(los[:,0],los[:,1])))
    obs['cosDec']=np.cos(np.radians(obs.dec))
    # get_prop_sims explicitly interprets both fields as TDB for this adapter.
    obs['obsTimeMJD']=jd[:n]-2400000.5; obs['obsTimeMJDTDB']=jd[:n]-2400000.5
    for field in ['sigRA','sigDec']:
        obs[field]=1.  # Uniform weights, not claimed measurement uncertainties.
    for field in ['sigCorr','sigTime','biasRA','biasDec']:
        obs[field]=0.
    return obs


def propagate(g,name,initials,t0,jd):
    sim=g.PropSimulation(name+'_fit_evaluation',t0,DE_KERNEL,str(raw.KERNELS)+'/')
    if name in {b.name for b in sim.spiceBodies}:
        sim.remove_body(name)
    times=jd-2400000.5
    sim.map_ephemeris()
    sun=np.array([sim.get_spiceBody_state(float(t),'Sun') for t in times])
    sim.unmap_ephemeris()
    for index,state in enumerate(initials):
        state=np.asarray(state,dtype=float)
        body=g.IntegBody(f'{name}_{index}',t0,0.,0.,state[:3].tolist(),state[3:].tolist(),g.NongravParameters())
        body.logCA=False
        sim.add_integ_body(body)
    sim.set_integration_parameters(float(times[-1]),times.tolist(),False,False,False,tolInteg=1e-13)
    sim.integrate()
    np.testing.assert_allclose(sim.tEval,times,rtol=0,atol=1e-10)
    states=np.asarray(sim.xIntegEval).reshape(len(times),len(initials),6)
    np.testing.assert_allclose(states[0],initials,rtol=0,atol=1e-12)
    if not np.isfinite(states).all():
        raise ValueError('Non-finite GRSS fit prediction')
    return states-sun[:,None,:]


def run_case(g,Fitter,ades,iod,command,name,jd,earth,tolerance):
    # Recompute our actual Gauss guess and select by a direction, never truth state.
    original=raw.compare(g,iod,command,name,jd,earth)
    initial=json.loads((raw.OUT/f'{name.lower()}_initial_state.json').read_text())
    t0=initial['epoch_mjd_tdb']
    reference=original['reference']
    obs=observations(ades,jd,reference,earth)
    assert len(obs)==FIT_LAST+1 and obs.obsTimeMJDTDB.max()==jd[FIT_LAST]-2400000.5
    assert jd[FIT_LAST+1]>jd[FIT_LAST]
    obs['permID']=command.rstrip(';')
    initial_barycentric=np.asarray(initial['gauss_heliocentric_au_day'])+SUN[p.OBS[1]]
    guess=dict(t=t0,**dict(zip(['x','y','z','vx','vy','vz'],initial_barycentric.tolist())))
    fit=Fitter(guess,obs,cov_init=np.eye(6),n_iter_max=15,de_kernel=DE_KERNEL)
    fit.target_name=name; fit.integration_tolerance=tolerance
    fit.reject_outliers=False
    fit.analytic_partials=True
    fit.observer_barycentric=earth[:FIT_LAST+1]+SUN[:FIT_LAST+1]
    fit.filter_lsq(verbose=True)  # Actual GRSS orbit-fitting loop and state corrections.
    if not fit.converged:
        raise RuntimeError(name+': GRSS fit failed to converge')
    fitted=np.asarray(fit.solution_to_state(fit.x_nom))
    if not np.isfinite(fitted).all() or not np.isfinite(fit.iters[-1].unweighted_rms):
        raise ValueError(name+': non-finite fitted state or residuals')
    if fit.iters[-1].unweighted_rms >= fit.iters[1].unweighted_rms:
        raise ValueError(name+': fitting did not reduce observation residuals')
    zoom_jd,zoom_ref=p.horizons(command,name,zoom=True)
    eval_jd=np.unique(np.r_[jd[p.OBS[1]:],zoom_jd])
    control_state=reference[p.OBS[1]]+SUN[p.OBS[1]]
    result=propagate(g,name,[initial_barycentric,fitted,control_state],t0,eval_jd)
    daily=np.searchsorted(eval_jd,jd[p.OBS[1]:])
    post=np.full_like(reference,np.nan); post[p.OBS[1]:]=result[daily,1]
    before=np.full_like(reference,np.nan); before[p.OBS[1]:]=result[daily,0]
    err=np.linalg.norm(post[:,:3]-reference[:,:3],axis=1)*p.AU_KM
    before_err=np.linalg.norm(before[:,:3]-reference[:,:3],axis=1)*p.AU_KM
    control=np.linalg.norm(result[daily,2,:3]-reference[p.OBS[1]:,:3],axis=1)*p.AU_KM
    held=np.arange(len(jd))>FIT_LAST
    history=[dict(iteration=x.iter_number,rms_arcsec=x.unweighted_rms,state=x.x_nom)
             for x in fit.iters if hasattr(x,'iter_number')]
    metrics=dict(object=name,converged=bool(fit.converged),iterations=fit.n_iter,
        fit_directions=len(obs),fit_angular_rms_arcsec=float(fit.iters[-1].unweighted_rms),
        initial_fit_angular_rms_arcsec=float(fit.iters[1].unweighted_rms),
        before_day_180_error_km=float(before_err[-1]),day_180_error_km=float(err[-1]),
        mean_held_out_error_km=float(err[held].mean()),max_held_out_error_km=float(err[held].max()),
        held_out_samples=int(held.sum()),exact_start_control_day_180_error_km=float(control[-1]))
    np.savetxt(OUT/f'{name.lower()}_comparison.csv',np.column_stack([
        jd,reference[:,:3],before[:,:3],post[:,:3],before_err,err,held.astype(int)])[p.OBS[1]:],delimiter=',',
        header='jd_tdb,jpl_x_au,jpl_y_au,jpl_z_au,before_x_au,before_y_au,before_z_au,fit_x_au,fit_y_au,fit_z_au,before_error_km,fit_error_km,held_out',comments='')
    obs.to_csv(OUT/f'{name.lower()}_fit_observations.csv',index=False)
    (OUT/f'{name.lower()}_fit.json').write_text(json.dumps(dict(initial_guess=guess,
        fitted_barycentric_state=dict(t=t0,**fit.x_nom),metrics=metrics,iteration_history=history),indent=2)+'\n')
    print(name,json.dumps(metrics),flush=True)
    return dict(name=name,jd=jd,reference=reference,recovered=post[:,:3],before=before[:,:3],
        before_error=before_err,error=err,held_out=held,metrics=metrics,
        zoom_reference=zoom_ref,zoom_recovered=result[np.searchsorted(eval_jd,zoom_jd),1,:3])


def plot_errors(cases,plt):
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    fig.suptitle('GRSS orbit fitting: before and after, compared with JPL',fontsize=14)
    for ax,case in zip(axes.flat,cases):
        valid=np.isfinite(case['error']); days=case['jd']-case['jd'][p.OBS[-1]]
        valid &= days>=0
        ax.semilogy(days[valid],case['before_error'][valid],'--',color='0.5',lw=1.5,label='Before fit (Gauss + GRSS)')
        ax.semilogy(days[valid],case['error'][valid],color='C0',lw=1.8,label='After GRSS fit')
        ax.axvspan(0,FIT_LAST-p.OBS[-1],color='C0',alpha=.08,label='Fit interval (visible part)')
        ax.axvline(FIT_LAST-p.OBS[-1],color='0.4',lw=.8)
        ax.set(xlim=(0,180),title=case['name'],ylabel='3D position error (km, log scale)')
        ax.grid(alpha=.25,which='major')
        ax.legend(fontsize=8,loc='upper left')
        m=case['metrics']
        ax.text(.97,.46,f"Day 180 before: {m['before_day_180_error_km']:,.0f} km\nAfter fit: {m['day_180_error_km']*1000:,.1f} m",
                transform=ax.transAxes,ha='right',fontsize=10,
                bbox=dict(facecolor='white',edgecolor='0.8',alpha=.9))
    for ax in axes[-1]: ax.set_xlabel('Days after last Gauss input observation (Jan 10, 2026)')
    end,start=fit_dates()
    fig.text(.5,.035,f'Fit: {FIT_LAST+1} daily directions, Jan 1–{end:%b %d}. Held-out: {start:%b %d}–Jul 9. No JPL position/velocity fitted.',ha='center',fontsize=9)
    fig.text(.5,.012,'Ideal geometric angles derived from JPL vectors; no added noise. GRSS FitSimulation least squares and native propagation.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.065,1,.95])
    return fig


def plot_fitted_errors(cases,plt):
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    fig.suptitle('After GRSS orbit fitting: position error relative to JPL',fontsize=14)
    for ax,case in zip(axes.flat,cases):
        days=case['jd']-case['jd'][p.OBS[-1]]
        mask=np.isfinite(case['error']) & (days>=0)
        ax.plot(days[mask],case['error'][mask]*1000,color='C0',lw=1.8)
        ax.axvspan(0,FIT_LAST-p.OBS[-1],color='C0',alpha=.08)
        ax.axvline(FIT_LAST-p.OBS[-1],color='0.4',lw=.8)
        ax.set(title=case['name'],xlim=(0,180),ylim=(0,None),ylabel='3D position error (metres)')
        ax.grid(alpha=.25)
        ax.text(.04,.95,f"Day 180: {case['error'][-1]*1000:.1f} m",transform=ax.transAxes,va='top',fontsize=10,
                bbox=dict(facecolor='white',edgecolor='0.8'))
    for ax in axes[-1]: ax.set_xlabel('Days after last Gauss input observation (Jan 10, 2026)')
    end,_=fit_dates()
    fig.text(.5,.035,f'Shaded portion is inside the fit interval. Predictions after {end:%b %d} are held out. Panels use different vertical scales.',ha='center',fontsize=9)
    fig.text(.5,.012,'Controlled benchmark: ideal geometric angles from JPL, with no added measurement noise.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.065,1,.95])
    return fig


def main():
    global OUT,FIT_LAST
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save-only',action='store_true')
    parser.add_argument('--objects',nargs='+',choices=[name for _,name in p.OBJECTS])
    parser.add_argument('--tol',type=float,default=1e-13)
    parser.add_argument('--output',type=Path,help='Output directory; default: results/fit_<days>')
    parser.add_argument('--fit-days',type=int,default=31,help='Number of daily fitting observations (default: 31)')
    args=parser.parse_args()
    OUT=(args.output or p.HERE/'results'/f'fit_{args.fit_days}').resolve()
    if not 16<=args.fit_days<=150:
        parser.error('--fit-days must be between 16 and 150 to leave held-out data')
    if not np.isfinite(args.tol) or args.tol<=0:
        parser.error('--tol must be positive and finite')
    FIT_LAST=args.fit_days-1
    if args.save_only: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('default')
    OUT.mkdir(parents=True,exist_ok=True)
    g=raw.native_grss(); base,ades=load_fitter(g); Fitter=geometric_fitter_class(base,g)
    assert Fitter.filter_lsq is base.filter_lsq
    assert Fitter.solve_state_correction is base.solve_state_correction
    assert Fitter.get_numeric_partials is base.get_numeric_partials
    iod=p.load_iod(); jd,earth=p.horizons('399','Earth')
    sim=g.PropSimulation('observer_frame',float(jd[4]-2400000.5),DE_KERNEL,str(raw.KERNELS)+'/')
    sim.map_ephemeris()
    global SUN
    SUN=np.array([sim.get_spiceBody_state(float(t-2400000.5),'Sun') for t in jd])
    sim.unmap_ephemeris()
    np.savetxt(OUT/'observer_states.csv',np.column_stack([jd,earth[:,:3]]),delimiter=',',
               header='jd_tdb,earth_x,earth_y,earth_z',comments='')
    objects=[(c,n) for c,n in p.OBJECTS if args.objects is None or n in args.objects]
    cases=[run_case(g,Fitter,ades,iod,c,n,jd,earth,args.tol) for c,n in objects]
    if len(cases)==4:
        figures=[('position_errors',plot_errors(cases,plt)),('fitted_position_errors',plot_fitted_errors(cases,plt)),
                 ('orbit_six_months',p.plot_six_months(cases,plt)),('orbit_zoom',p.plot_zoom(cases,plt))]
        for name,fig in figures:
            if name not in {'position_errors','fitted_position_errors'}:
                fig.suptitle(fig._suptitle.get_text().replace('Gauss and JPL','GRSS-fitted orbit and JPL'))
                for ax,case in zip(fig.axes,cases):
                    ax.set_title(f"{case['name']} — day 180 error: {case['error'][-1]*1000:.1f} m",fontsize=11)
                    handles,labels=ax.get_legend_handles_labels()
                    ax.legend(handles,[s.replace('Gauss','After GRSS fit') for s in labels],fontsize=8)
                if name=='orbit_zoom' and not any('Markers' in text.get_text() for text in fig.texts):
                    fig.text(.5,.035,'Markers are 15 minutes apart. Both trajectories use the same origin and scale; the metre-level separation is not visible.',ha='center',fontsize=9)
                    end,_=fit_dates()
                    fig.text(.5,.012,f'Geometric directions fitted through {end:%b %d}; this July close-up is held out. Errors use all three dimensions.',ha='center',fontsize=9)
            for ext in ['png','pdf']: fig.savefig(OUT/f'{name}.{ext}',dpi=180)
    summary=dict(pipeline='Our Gauss IOD -> real GRSS FitSimulation.filter_lsq -> native GRSS prediction -> held-out JPL',
        integration=dict(adaptive_tolerance=args.tol,predictor_corrector_tolerance=1e-16),
        de_kernel=DE_KERNEL,
        fit_dates=['2026-01-01',fit_dates()[0].isoformat()],held_out_dates=[fit_dates()[1].isoformat(),'2026-07-09'],
        observation_model='Noise-free geometric Earth-center angles from cached JPL vectors; geometric adapter; no light-time/apparent corrections',
        derivative_model='Analytic geometric-angle derivatives composed with native GRSS state transition matrices',
        convergence='Minimum four corrections, then the GRSS convergence test; uniform nominal weights',
        numerical_caution='At sub-km precision, Eros final errors changed by about 25 m in the tighter fit-tolerance check; do not interpret decimal metres as significant',
        weights='Uniform 1 arcsec weights; not a claim of actual observational uncertainty',
        no_truth_state_in_fit=True,fitter_source='grss/fit/fit_simulation.py',
        fitter_source_sha256=hashlib.sha256((REPO/'grss/fit/fit_simulation.py').read_bytes()).hexdigest(),
        metrics=[case['metrics'] for case in cases])
    (OUT/'accuracy.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not args.save_only: plt.show()


if __name__=='__main__': main()
