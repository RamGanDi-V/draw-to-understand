"""Public IFC model -> Plan (one storey), via ifcopenshell.

Tested on the buildingSMART "Duplex" sample (Revit export, IFC2x3, 21 spaces,
14 doors, 24 windows). What we take from the model and what we add:

  from IFC (exact)   spaces (number, name, footprint), doors (OverallWidth/
                     Height, position, direction), windows, furniture,
                     wall cut at `cut` m above the storey (door gaps appear
                     because door openings reach the floor)
  derived by rules   door -> the two spaces it connects (probe both sides),
                     window -> space, adjacency, egress graph
  added annotation   door tags D01.. + door schedule, per-room interior
                     width dimensions, symbols (optional, seeded)

    plan = load("Duplex_A_20110907.ifc", storey="Level 1")
"""
from __future__ import annotations

import math
import random

import numpy as np

from .model import EXT, Dim, Door, Plan, Room, Symbol, Window

KIND_WORDS = [("bath", "wc"), ("toilet", "wc"), ("wc", "wc"), ("bed", "bedroom"), ("kitchen", "kitchen"),
              ("living", "living"), ("stair", "stair"), ("hall", "corridor"), ("corridor", "corridor"),
              ("foyer", "corridor"), ("utility", "storage"), ("storage", "storage"), ("office", "office")]


def _kind(name):
    n = (name or "").lower()
    for w, k in KIND_WORDS:
        if w in n:
            return k
    return "other"


def _mesh(shape):
    v = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3) * 1000.0  # -> mm
    f = np.array(shape.geometry.faces, dtype=int).reshape(-1, 3)
    return v, f


def _footprint(v, f, zmin=None, zmax=None, min_area=1.0):
    """Union of the XY projections of triangles (optionally only those fully inside [zmin, zmax])."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    polys = []
    for tri in f:
        p = v[tri]
        if zmin is not None and (p[:, 2].min() < zmin - 1 or p[:, 2].max() > zmax + 1):
            continue
        pg = Polygon(p[:, :2])
        if pg.area > min_area:
            polys.append(pg)
    if not polys:
        return None
    return unary_union([q.buffer(0.5) for q in polys]).buffer(-0.5)


def load(path, storey="Level 1", cut=1.0, seed=0, add_symbols=True, density=1.0):
    import ifcopenshell
    import ifcopenshell.geom
    import ifcopenshell.util.element as uel
    from shapely.geometry import MultiPolygon, Point

    f = ifcopenshell.open(path)
    st = [s for s in f.by_type("IfcBuildingStorey") if s.Name == storey]
    assert st, f"storey {storey!r} not found: {[s.Name for s in f.by_type('IfcBuildingStorey')]}"
    st = st[0]
    elev = float(st.Elevation or 0.0) * 1000.0
    members = {e.id() for e in uel.get_decomposition(st)}

    gs = ifcopenshell.geom.settings()
    gs.set("use-world-coords", True)

    def shape(e):
        try:
            return ifcopenshell.geom.create_shape(gs, e)
        except Exception:
            return None

    plan = Plan(name=f"ifc:{path.split('/')[-1]}:{storey}", source="ifc", meta=dict(path=path, storey=storey))
    # ---- spaces
    for sp in f.by_type("IfcSpace"):
        if sp.id() not in members:
            continue
        sh = shape(sp)
        if sh is None:
            continue
        v, fa = _mesh(sh)
        fp = _footprint(v, fa)
        if fp is None:
            continue
        if isinstance(fp, MultiPolygon):
            fp = max(fp.geoms, key=lambda g: g.area)
        fp = fp.simplify(5)
        rid = sp.Name or f"S{sp.id()}"
        plan.rooms[rid] = Room(rid, sp.LongName or rid, _kind(sp.LongName), list(fp.exterior.coords)[:-1])
    # ---- walls: cut between floor and `cut` above it
    for w in list(f.by_type("IfcWall")):
        if w.id() not in members:
            continue
        sh = shape(w)
        if sh is None:
            continue
        v, fa = _mesh(sh)
        fp = _footprint(v, fa, elev - 5, elev + cut * 1000)
        if fp is None:
            continue
        for g in (fp.geoms if isinstance(fp, MultiPolygon) else [fp]):
            if g.area > 1e4:
                plan.walls.append(list(g.simplify(2).exterior.coords)[:-1])

    def side_rooms(c, ang, d=600):
        n = (-math.sin(ang), math.cos(ang))
        a = plan.room_at((c[0] + n[0] * d, c[1] + n[1] * d), tol=150)
        b = plan.room_at((c[0] - n[0] * d, c[1] - n[1] * d), tol=150)
        return a, b

    def placement(e):
        m = np.array(ifcopenshell.util.placement.get_local_placement(e.ObjectPlacement))
        return m[:2, 3] * 1000.0, math.atan2(m[1, 0], m[0, 0])

    import ifcopenshell.util.placement  # noqa: F401
    # ---- doors
    rng = random.Random(seed)
    doors = []
    for dd in f.by_type("IfcDoor"):
        if dd.id() not in members:
            continue
        sh = shape(dd)
        if sh is None:
            continue
        v, _ = _mesh(sh)
        org, ang = placement(dd)
        w = int(round((dd.OverallWidth or 0) * 1000)) if (dd.OverallWidth or 0) < 50 else int(round(dd.OverallWidth))
        # opening centre = bbox centre of the door body projected on the wall direction
        c = v[:, :2].mean(axis=0)
        u = np.array([math.cos(ang), math.sin(ang)])
        proj = (v[:, :2] - org) @ u
        center = org + u * (proj.min() + proj.max()) / 2
        nrm = np.array([-u[1], u[0]])
        dep = (v[:, :2] - center) @ nrm
        center = center + nrm * (dep.min() + dep.max()) / 2
        a, b = side_rooms(center, ang)
        if a == b:      # could not resolve two different sides (e.g. closet without an IfcSpace)
            plan.meta.setdefault("dropped_doors", []).append(dd.Name)
            continue
        h = dd.OverallHeight or 2.1
        doors.append((center, ang, w, int(round(h * 1000 if h < 50 else h)), (a, b), float(dep.max() - dep.min())))
    doors.sort(key=lambda t: (-round(t[0][1] / 1000), t[0][0]))
    for i, (c, ang, w, h, rr, t) in enumerate(doors, 1):
        plan.doors[f"d{i}"] = Door(f"d{i}", f"D{i:02d}", (float(c[0]), float(c[1])), ang, w, rr, height=h,
                                   fire_rating=rng.choice(["-", "-", "30 min"]), swing=1, hinge=1,
                                   thickness=max(100.0, t))
    # ---- windows
    for i, ww in enumerate([x for x in f.by_type("IfcWindow") if x.id() in members], 1):
        sh = shape(ww)
        if sh is None:
            continue
        v, _ = _mesh(sh)
        org, ang = placement(ww)
        u = np.array([math.cos(ang), math.sin(ang)])
        proj = (v[:, :2] - org) @ u
        center = org + u * (proj.min() + proj.max()) / 2
        nrm = np.array([-u[1], u[0]])
        dep = (v[:, :2] - center) @ nrm
        center = center + nrm * (dep.min() + dep.max()) / 2
        a, b = side_rooms(center, ang, 500)
        room = a if a != EXT else b
        width = ww.OverallWidth or (proj.max() - proj.min()) / 1000
        width = int(round(width * 1000 if width < 50 else width))
        plan.windows[f"w{i}"] = Window(f"w{i}", (float(center[0]), float(center[1])), ang, width, room,
                                       thickness=max(100.0, float(dep.max() - dep.min())))
    # ---- furniture (footprints, used as clutter + countable objects)
    for k, fu in enumerate([x for x in f.by_type("IfcFurnishingElement") if x.id() in members]):
        sh = shape(fu)
        if sh is None:
            continue
        v, fa = _mesh(sh)
        hull = _footprint(v, fa)
        if hull is None:
            continue
        hull = hull.convex_hull
        c = hull.centroid
        name = (fu.Name or "furniture").split(":")[0]
        plan.symbols.append(Symbol(f"f{k}", "furniture:" + name, (c.x, c.y), plan.room_at((c.x, c.y), 50),
                                   poly=list(hull.exterior.coords)[:-1] if hull.geom_type == "Polygon" else None))
    # ---- open passages: rooms touching with no wall between them (open-plan living/kitchen)
    from shapely.ops import unary_union
    wall_u = unary_union([__import__("shapely.geometry", fromlist=["Polygon"]).Polygon(w) for w in plan.walls])
    ids = list(plan.rooms)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            A, B = plan.rooms[a].shape, plan.rooms[b].shape
            if A.distance(B) > 60:
                continue
            seam = A.buffer(60).intersection(B.buffer(60)).difference(wall_u.buffer(20))
            if not seam.is_empty and seam.area > 500 * 60:
                plan.links.append((a, b))
    # ---- added annotation: interior width dims + seeded symbols
    sn = 0
    for r in plan.rooms.values():
        x0, y0, x1, y1 = r.bbox
        r.label_pos = (r.shape.representative_point().x, r.shape.representative_point().y)
        if x1 - x0 > 1500 and r.kind != "stair":
            plan.dims.append(Dim(f"dim_{r.id}", (x0, y1 - 350), (x1, y1 - 350), 0, int(round(x1 - x0)),
                                 ("room", r.id, "x")))
        if add_symbols and r.kind != "stair":
            for kind in ("smoke_detector", "outlet"):
                for _ in range(_poisson(rng, density * (1.2 if kind == "outlet" else 0.8))):
                    for _t in range(30):
                        p = (rng.uniform(x0, x1), rng.uniform(y0, y1))
                        if r.shape.buffer(-300).contains(Point(p)) and math.dist(p, r.label_pos) > 900:
                            break
                    else:
                        continue
                    plan.symbols.append(Symbol(f"s{sn}", kind, p, r.id)); sn += 1
    return plan


def _poisson(rng, lam):
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1
