"""Cached JPL reference vectors and Matplotlib orbit comparison helpers."""
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import urlopen
import numpy as np

HERE = Path(__file__).resolve().parent
IOD_FILE = HERE.parents[1]/'grss/fit/fit_iod.py'
AU_KM = 149597870.7
MU = 0.01720209895**2
OBJECTS = [('433;', 'Eros'), ('1;', 'Ceres'), ('2;', 'Pallas'), ('4;', 'Vesta')]
OBS = np.array([0, 4, 9])
VALIDATION = 14
LAST_DAY = 189

def load_iod():
    spec = importlib.util.spec_from_file_location('fit_iod', IOD_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def horizons(command, name, zoom=False):
    suffix = '_zoom' if zoom else ''
    cache = HERE / 'data' / f'{name.lower()}{suffix}_horizons.json'
    if not cache.exists():
        settings = dict(COMMAND=command, OBJ_DATA='YES', MAKE_EPHEM='YES',
            EPHEM_TYPE='VECTORS', CENTER='500@10', START_TIME='2026-01-01',
            STOP_TIME='2026-07-09', STEP_SIZE='1 d', REF_PLANE='FRAME',
            REF_SYSTEM='ICRF', OUT_UNITS='AU-D', VEC_TABLE='2',
            VEC_CORR='NONE', CSV_FORMAT='YES', TIME_TYPE='TDB')
        if zoom:
            settings.update(START_TIME='2026-07-08 22:00', STOP_TIME='2026-07-09 00:00', STEP_SIZE='15 m')
        query = dict(format='json', **{k: f"'{v}'" for k, v in settings.items()})
        url = 'https://ssd.jpl.nasa.gov/api/horizons.api?' + urlencode(query)
        print(f'Downloading {name} from Horizons...', flush=True)
        with urlopen(url, timeout=60) as response:
            data = json.load(response)
        if '$$SOE' not in data.get('result', ''):
            raise RuntimeError(f'{name}: {data}')
        cache.write_text(json.dumps(dict(request_url=url, **data), indent=2))
    text = json.loads(cache.read_text())['result']
    table = text.split('$$SOE')[1].split('$$EOE')[0]
    rows = [r for r in csv.reader(io.StringIO(table)) if r][:LAST_DAY+1]
    jd = np.array([float(r[0]) for r in rows])
    states = np.array([[float(x) for x in r[2:8]] for r in rows])
    expected_count, expected_step = (9, 15/1440) if zoom else (LAST_DAY+1, 1)
    if len(jd) != expected_count or not np.allclose(np.diff(jd), expected_step):
        raise ValueError(f'{name}: unexpected reference sampling')
    if not np.isfinite(states).all():
        raise ValueError(f'{name}: non-finite reference state')
    return jd, states


def plot_zoom(cases, plt):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.suptitle('Gauss and JPL trajectories: July 8, 22:00 – July 9, 00:00 TDB', fontsize=14)
    for ax, case in zip(axes.flat, cases):
        reference, recovered = case['reference'], case['recovered']
        r, velocity = reference[OBS[1], :3], reference[OBS[1], 3:]
        radial = r/np.linalg.norm(r)
        normal = np.cross(r, velocity); normal /= np.linalg.norm(normal)
        basis = np.column_stack([radial, np.cross(normal, radial)])
        # Subtract one common origin; do not align or rescale the recovered orbit.
        origin = reference[-1, :3]
        xy = (case['zoom_reference'][:, :3]-origin) @ basis * AU_KM
        fit = (case['zoom_recovered']-origin) @ basis * AU_KM
        ax.plot(xy[:, 0], xy[:, 1], '-o', color='C0', ms=4, label='JPL reference')
        ax.plot(fit[:, 0], fit[:, 1], '--s', color='C1', ms=4, label='Gauss')
        ax.plot([xy[-1, 0], fit[-1, 0]], [xy[-1, 1], fit[-1, 1]], ':', color='0.35', lw=1)
        ax.scatter([xy[-1, 0],fit[-1, 0]], [xy[-1, 1],fit[-1, 1]],
                   s=65, facecolors='none', edgecolors=['C0','C1'], zorder=4)
        ax.set_title(f"{case['name']} — day 180 error: {case['error'][-1]:,.0f} km", fontsize=11)
        ax.set_xlabel('Orbital-plane x offset (km)')
        ax.set_ylabel('Orbital-plane y offset (km)')
        ax.set_aspect('equal', adjustable='datalim')
        ax.ticklabel_format(style='sci', axis='both', scilimits=(0, 0), useMathText=True)
        ax.grid(alpha=.25)
        ax.margins(.18)
        ax.legend(fontsize=9, loc='best')
    fig.tight_layout(rect=[0, .065, 1, .95])
    return fig


def plot_six_months(cases, plt):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.suptitle('Gauss and JPL trajectories: Jan 10 – Jul 9, 2026 (180 days)', fontsize=14)
    for ax, case in zip(axes.flat, cases):
        reference = case['reference']
        r, velocity = reference[OBS[1], :3], reference[OBS[1], 3:]
        radial = r/np.linalg.norm(r)
        normal = np.cross(r, velocity)
        normal /= np.linalg.norm(normal)
        basis = np.column_stack([radial, np.cross(normal, radial)])
        xy = reference[OBS[-1]:, :3] @ basis
        fit = case['recovered'][OBS[-1]:] @ basis
        ax.plot(xy[:, 0], xy[:, 1], '-', color='C0', lw=2.5, label='JPL reference')
        ax.plot(fit[:, 0], fit[:, 1], '--', color='C1', lw=1.5, label='Gauss')
        markers = np.arange(0, len(xy), 30)
        ax.plot(xy[markers, 0], xy[markers, 1], 'o', color='C0', ms=5,
                markerfacecolor='none', label='30-day positions')
        ax.plot(fit[markers, 0], fit[markers, 1], 'x', color='C1', ms=4)
        ax.annotate('Jan 10', xy=xy[0], xytext=(7, 8), textcoords='offset points', fontsize=9)
        ax.annotate('Jul 9', xy=xy[-1], xytext=(7, 8), textcoords='offset points', fontsize=9)
        ax.set_title(f"{case['name']} — day 180 error: {case['error'][-1]:,.0f} km", fontsize=11)
        ax.set_xlabel('Heliocentric orbital-plane x (AU)')
        ax.set_ylabel('Heliocentric orbital-plane y (AU)')
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(alpha=.25)
        ax.margins(.2)
        ax.legend(fontsize=9, loc='best')
    fig.text(.5, .035, 'True-scale projections onto each reference orbital plane. Markers compare matching times, every 30 days.',
             ha='center', fontsize=9)
    fig.text(.5, .012, 'Small differences can be hidden at this scale; see the close-up and 3D position-error figures. No alignment applied.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .065, 1, .95])
    return fig
