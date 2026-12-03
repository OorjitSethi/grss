"""Plot the 31-day and 61-day GRSS fits on their common held-out dates."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/comparison'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save-only',action='store_true')
    parser.add_argument('--results-root',type=Path,default=HERE/'sample_results')
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    source=args.results_root.resolve()
    if args.save_only: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('default')
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    fig.suptitle('GRSS prediction errors: 31-day fit versus 61-day fit',fontsize=14)
    rows=[]
    for ax,name in zip(axes.flat,['Eros','Ceres','Pallas','Vesta']):
        short=np.genfromtxt(source/'fit_31'/f'{name.lower()}_comparison.csv',delimiter=',',names=True)
        long=np.genfromtxt(source/'fit_61'/f'{name.lower()}_comparison.csv',delimiter=',',names=True)
        np.testing.assert_array_equal(short['jd_tdb'],long['jd_tdb'])
        mask=long['held_out'].astype(bool)
        assert np.all(short['held_out'][mask]==1)
        days=long['jd_tdb'][mask]-(2461041.5+60)
        a,b=short['fit_error_km'][mask]*1000,long['fit_error_km'][mask]*1000
        ax.plot(days,a,'--',color='0.5',lw=1.6,label='31 daily observations')
        ax.plot(days,b,color='C0',lw=1.8,label='61 daily observations')
        ax.set(title=name,xlim=(1,129),ylim=(0,None),ylabel='3D position error (metres)')
        ax.grid(alpha=.25)
        ax.legend(fontsize=9,loc='upper left')
        ax.text(.97,.06,f'July 9: {a[-1]:.0f} m -> {b[-1]:.0f} m',transform=ax.transAxes,ha='right',fontsize=10,
                bbox=dict(facecolor='white',edgecolor='0.8'))
        rows.append(dict(object=name,common_held_out_samples=int(mask.sum()),
            original_endpoint_error_m=float(a[-1]),longer_arc_endpoint_error_m=float(b[-1]),
            original_mean_error_m=float(a.mean()),longer_arc_mean_error_m=float(b.mean())))
    for ax in axes[-1]: ax.set_xlabel('Days after final observation in the 61-day fit (Mar 2, 2026)')
    fig.text(.5,.035,'Fit intervals: Jan 1–31 versus Jan 1–Mar 2. Both evaluated only on Mar 3–Jul 9, outside both fits.',ha='center',fontsize=9)
    fig.text(.5,.012,'Ideal geometric angles from JPL. This tests additional data, not a change to Gauss. Panels have different vertical scales.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.065,1,.95])
    for ext in ['png','pdf']:fig.savefig(output/f'longer_arc_comparison.{ext}',dpi=180)
    (output/'longer_arc_comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
    if not args.save_only: plt.show()


if __name__=='__main__': main()
