#!/usr/bin/env python3
"""Draws the grain in a stream from cases that run.py has kept, momentFoam and DSMC with the same colours: grain_slow.jpg or grain_Ma2.jpg.

    python3 validation/run.py grain_slow grain_Ma2 --keep cases
    python3 validation/grain_picture.py cases grain_slow
    python3 validation/grain_picture.py cases grain_Ma2

grain_slow: speed and streamlines in the plane y = 0 through the grain, pressure on the grain, R26 above and DSMC below. grain_Ma2: temperature in the plane, heat flux on the grain, R13, R26 and DSMC side by side. Streamlines: of the velocity components in the plane,
from the same points on the left. DSMC: means over the two layers of cells beside the plane, on the grain over the triangles within 0.055 lengths of a point; nothing else is smoothed. Needs pyvista besides numpy, scipy and matplotlib."""
import csv, os, sys, tempfile
import numpy as np, pyvista as pv
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
HERE = os.path.dirname(os.path.abspath(__file__)); pv.OFF_SCREEN = True
WIDTH, GAP, BOX = 2160, 18, (-1.999, 2.999, -1, 1, -2.399, 2.399)                       # pixels, part of the plane
FLOWS = dict(grain_slow=dict(models=('R26',), columns=1, height=960, zoom=2.9, middle=.25, plane=('speed', (0, 1), 'jet', (0, .25, .5, .75, 1), 'speed / speed of the stream'), body=('p', (.8, 1.2), 'coolwarm', (.8, .9, 1, 1.1, 1.2), 'pressure on the grain / that of the stream'), lines=True),
             grain_Ma2=dict(models=('R13', 'R26'), columns=3, height=640, zoom=2.05, middle=.45, plane=('T', (1, 2.1), 'jet', (1, 1.5, 2), 'temperature / that of the stream'), body=('q', (0, 4), 'jet', (0, 2, 4), r'heat flux into the grain / $p\sqrt{RT}$'), lines=False))


def moment(case, model, U):
    """slice of the mesh and surface of the grain, with values at the points"""
    foam = os.path.join(case, 'case.foam'); open(foam, 'w').close(); r = pv.OpenFOAMReader(foam); r.set_active_time_value(r.time_values[-1]); b = r.read(); os.remove(foam)
    d = os.path.join(case, 'postProcessing', 'momentFoam' + model); d = os.path.join(d, max(os.listdir(d), key=float), 'surface.csv'); rows = [l for l in csv.DictReader(open(d)) if l['patch'] == 'body']; body = b['boundary']['body']; body.clear_data()
    body.cell_data['p'] = [sum(float(l['t' + c])*float(l['n' + c]) for c in 'xyz') for l in rows]; body.cell_data['q'] = [float(l['q']) for l in rows]        # p: force of the gas along the normal, as DSMC counts it
    s = b['internalMesh'].cell_data_to_point_data().slice(normal='y', origin=(0, 1e-6, 0)); s.point_data['speed'] = np.hypot(s.point_data['U'][:, 0], s.point_data['U'][:, 2])/U; return s, body.cell_data_to_point_data()


def dsmc(flow, U):
    z = np.load(os.path.join(HERE, 'reference', flow + '.npz')); at = tuple(distance_transform_edt(~np.isfinite(z['T']), return_distances=False, return_indices=True))                       # inside the grain: the nearest value, which the grain hides
    e = [np.append(z[k] - .025, z[k][-1] + .025) for k in 'xz']; g = pv.RectilinearGrid(e[0], [0.], e[1])
    for k, v in dict(T=z['T'], speed=np.hypot(z['ux'], z['uz'])/U).items(): g.cell_data[k] = v[at].astype(float).ravel(order='F')
    g.cell_data['U'] = np.stack([z['ux'][at].ravel(order='F'), 0*z['ux'].ravel(), z['uz'][at].ravel(order='F')], 1).astype(float); tri = z['wallTriangles'].astype(int)
    b = pv.PolyData(z['wallPoints'], np.c_[np.full(len(tri), 3), tri].ravel()); b.point_data['p'], b.point_data['q'] = z['wallPressure'], z['wallHeat']; return g.cell_data_to_point_data(), b


def streamlines(plane, body, z0, h=.01):
    """lines of the velocity in the plane from x = -1.98 on, by the midpoint rule, outside the grain"""
    x, z = np.linspace(-1.99, 2.99, 250), np.linspace(-2.39, 2.39, 240); X, Z = np.meshgrid(x, z, indexing='ij'); q, k = np.unique(np.round(plane.points[:, ::2], 6), axis=0, return_index=True)
    f = RegularGridInterpolator((x, z), LinearNDInterpolator(q, plane.point_data['U'][k][:, ::2])(X, Z), bounds_error=False, fill_value=np.nan)
    c = body.slice(normal='y', origin=(0, 1e-6, 0)).points[:, ::2]; o = c.mean(0); a = np.arctan2(c[:, 1] - o[1], c[:, 0] - o[0]); k = np.argsort(a); r = np.hypot(*(c - o).T); L = []
    for start in z0:
        q = [np.array([-1.98, start])]
        while len(q) < 4000:
            p = q[-1]; v = f(p)[0]; v = f(p + h/2*v/max(np.hypot(*v), 1e-9))[0]
            if not np.hypot(*v) > 1e-5: break
            p = p + h*v/np.hypot(*v)
            if np.hypot(*(p - o)) < np.interp(np.arctan2(p[1] - o[1], p[0] - o[0]), a[k], r[k], period=2*np.pi) + .004: break
            q.append(p)
        L.append(np.array(q))
    return L


def picture(plane, body, spec, size, name):
    p = pv.Plotter(off_screen=True, window_size=size); p.set_background('white'); (a, clim, cmap, *_), (b, blim, bmap, *_) = spec['plane'], spec['body']; p.add_mesh(plane.clip_box(BOX, invert=False), scalars=a, cmap=cmap, clim=clim, show_scalar_bar=False, lighting=False)
    p.add_mesh(body, scalars=b, cmap=bmap, clim=blim, smooth_shading=True, show_scalar_bar=False, specular=.25, ambient=.3)
    for l in streamlines(plane, body, np.arange(-2.0625, 2.1, .275)) if spec['lines'] else ():
        if len(l) > 3: p.add_mesh(pv.lines_from_points(np.stack([l[:, 0], np.full(len(l), -.01), l[:, 1]], 1)[::4]).tube(radius=.0065), color='white', lighting=False)
    x = spec['middle']; p.camera_position = [(x - 2.85, -8.8, 2.3), (x, 0, 0), (0, 0, 1)]; p.camera.zoom(spec['zoom']); p.enable_anti_aliasing('ssaa'); p.screenshot(name); p.close(); return plt.imread(name)


def main(folder, flow='grain_slow', out=None):
    spec = FLOWS[flow]; U = float(np.load(os.path.join(HERE, 'reference', flow + '.npz'))['Mach'])*np.sqrt(5/3); n = spec['columns']; w, h = (WIDTH - (n - 1)*GAP)//n, spec['height']; strip = 230
    with tempfile.TemporaryDirectory() as d: im = [picture(*moment(os.path.join(folder, flow + '_' + m), m, U), spec, (w, h), d + '/a.png') for m in spec['models']] + [picture(*dsmc(flow, U), spec, (w, h), d + '/b.png')]
    rows = -(-len(im)//n); H = rows*h + (rows - 1)*GAP + strip; f = plt.figure(figsize=(WIDTH/200, H/200)); import matplotlib.patheffects as pe; size = 25 if n == 1 else 18
    for i, (a, text) in enumerate(zip(im, [('momentFoam, ' if n == 1 else 'momentFoam ') + m for m in spec['models']] + ['DSMC'])):
        ax = f.add_axes([i % n*(w + GAP)/WIDTH, (H - (i//n + 1)*h - i//n*GAP)/H, w/WIDTH, h/H]); ax.imshow(a, aspect='auto'); ax.axis('off')
        ax.text(w - 1.8*size, 3.1*size, text, color='white', fontsize=size, fontweight='bold', ha='right', va='center', path_effects=[pe.withStroke(linewidth=5, foreground='#222222')])
    for i, (_, c, cmap, ticks, text) in enumerate((spec['plane'], spec['body'])):
        ax = f.add_axes([(60 + i*1080)/WIDTH, 130/H, 960/WIDTH, 34/H]); ax.imshow(np.linspace(0, 1, 512)[None], cmap=cmap, aspect='auto', extent=(*c, 0, 1)); ax.set_yticks([]); ax.set_xticks(ticks); ax.tick_params(labelsize=17, length=5, pad=3); ax.set_title(text, fontsize=16.5, pad=7, loc='left')
        for s in ax.spines.values(): s.set_visible(False)
    out = out or os.path.join(HERE, flow + '.jpg')
    with plt.rc_context({'savefig.bbox': 'standard'}): f.savefig(out, dpi=200, **({'pil_kwargs': {'quality': 90}} if out.endswith('.jpg') else {}))
    plt.close(f); print(out)


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3, 4): sys.exit(__doc__)
    main(*sys.argv[1:])
