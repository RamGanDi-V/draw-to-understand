"""Procedural office floor (double-loaded corridor), in the spirit of ezdxf /
TriView2CAD parametric generators: every element comes from explicit
parameters, so every answer is exact and any parameter can be edited to make
a counterfactual twin.

    plan = generate(seed=3, n_rooms=12, density=1.0)
    plan_cf = generate(seed=3, n_rooms=12, corridor_w=1000)   # same floor, narrower corridor
"""
from __future__ import annotations

import math
import random

from .model import EXT, Dim, Door, Plan, Room, Symbol, Window

EXT_T, INT_T = 300.0, 150.0               # wall thicknesses (mm)
DOOR_WIDTHS = [760, 800, 815, 850, 900, 1000]
SYMBOL_KINDS = ["smoke_detector", "extinguisher", "outlet", "sprinkler"]


def _cuts(rng, length, n, min_w=2600, max_w=6000):
    """Split [0, length] into n spans with widths in [min_w, max_w] (rounded to 50 mm)."""
    for _ in range(200):
        w = [rng.uniform(min_w, max_w) for _ in range(n)]
        k = length / sum(w)
        w = [round(x * k / 50) * 50 for x in w]
        w[-1] = length - sum(w[:-1])
        if all(min_w * 0.8 <= x <= max_w * 1.25 for x in w):
            break
    xs = [0]
    for x in w:
        xs.append(xs[-1] + x)
    return xs


def _wall_segments(lines, openings):
    """lines: [(p, q, t)] axis-aligned centre lines; openings: [(center, width)] on them.
    Returns wall footprint polygons with the openings cut out."""
    polys = []
    for (x1, y1), (x2, y2), t in lines:
        horiz = abs(y1 - y2) < 1e-6
        a, b = (min(x1, x2), max(x1, x2)) if horiz else (min(y1, y2), max(y1, y2))
        c = y1 if horiz else x1
        gaps = []
        for (ox, oy), w in openings:
            on = abs((oy if horiz else ox) - c) < 1e-3 and a <= (ox if horiz else oy) <= b
            if on:
                m = ox if horiz else oy
                gaps.append((m - w / 2, m + w / 2))
        # extend ends by t/2 so corners close
        pieces, s = [], a - t / 2
        for g0, g1 in sorted(gaps):
            pieces.append((s, g0)); s = g1
        pieces.append((s, b + t / 2))
        for p0, p1 in pieces:
            if p1 - p0 < 1:
                continue
            if horiz:
                polys.append([(p0, c - t / 2), (p1, c - t / 2), (p1, c + t / 2), (p0, c + t / 2)])
            else:
                polys.append([(c - t / 2, p0), (c + t / 2, p0), (c + t / 2, p1), (c - t / 2, p1)])
    return polys


def generate(seed=0, n_rooms=12, density=1.0, corridor_w=None, length=None, depth=None,
             exits=None, p_suite=0.25, p_no_window=0.2):
    """Return a Plan. `density` scales symbols and furniture clutter (0 = none, 2 = dense)."""
    rng = random.Random(seed)
    n_bot = n_rooms // 2
    n_top = n_rooms - n_bot
    L = length or round(rng.uniform(3600, 4600) * max(n_bot, n_top) / 100) * 100
    D = depth or round(rng.uniform(4500, 6500) / 50) * 50
    cw = rng.choice([1000, 1050, 1100, 1200, 1350, 1500, 1800, 2400])  # CLEAR width (always drawn: keeps the RNG stream identical for counterfactual twins)
    cw = corridor_w or cw
    yc0 = D + INT_T / 2                     # corridor south wall centre line
    yc1 = yc0 + cw + INT_T                  # corridor north wall centre line (clear = cw)
    H = yc1 + D + EXT_T / 2
    xb = _cuts(rng, L, n_bot)
    xt = _cuts(rng, L, n_top)

    plan = Plan(name=f"synth-{seed}", source="synthetic",
                meta=dict(gen=dict(seed=seed, n_rooms=n_rooms, density=density, corridor_w=corridor_w, length=length,
                              depth=depth, exits=exits, p_suite=p_suite, p_no_window=p_no_window), seed=seed, L=L, H=H, D=D, corridor_clear=cw, yc0=yc0, yc1=yc1, xb=xb, xt=xt))
    # ---------------------------------------------------------------- rooms
    rooms = []
    num = 101
    kinds_pool = ["office"] * 8 + ["wc", "storage", "meeting"]
    for row, xs, (y0, y1) in (("S", xb, (0, yc0)), ("N", xt, (yc1, H))):
        for i in range(len(xs) - 1):
            k = rng.choice(kinds_pool)
            x0 = xs[i] + (EXT_T / 2 if i == 0 else INT_T / 2)
            x1 = xs[i + 1] - (EXT_T / 2 if i == len(xs) - 2 else INT_T / 2)
            ya = y0 + (EXT_T / 2 if row == "S" else INT_T / 2)
            yb = y1 - (INT_T / 2 if row == "S" else EXT_T / 2)
            rid = str(num); num += 1
            r = Room(rid, {"office": "Office", "wc": "WC", "storage": "Storage", "meeting": "Meeting"}[k], k,
                     [(x0, ya), (x1, ya), (x1, yb), (x0, yb)])
            r.row, r.col = row, i
            rooms.append(r)
    corr = Room("100", "Corridor", "corridor", [(EXT_T / 2, yc0 + INT_T / 2), (L - EXT_T / 2, yc0 + INT_T / 2),
                                                 (L - EXT_T / 2, yc1 - INT_T / 2), (EXT_T / 2, yc1 - INT_T / 2)])
    plan.rooms[corr.id] = corr
    for r in rooms:
        plan.rooms[r.id] = r

    # ---------------------------------------------------------------- doors
    dn = 1
    openings = []

    def add_door(center, angle, rooms_, t, width=None, swing=None):
        nonlocal dn
        d = Door(id=f"d{dn}", tag=f"D{dn:02d}", center=center, angle=angle,
                 width=width or rng.choice(DOOR_WIDTHS), rooms=rooms_, thickness=t,
                 fire_rating=rng.choice(["-", "-", "30 min", "60 min"]),
                 swing=swing if swing is not None else rng.choice([1, -1]), hinge=rng.choice([1, -1]))
        plan.doors[d.id] = d
        openings.append((center, d.width))
        dn += 1
        return d

    by_row = {"S": [r for r in rooms if r.row == "S"], "N": [r for r in rooms if r.row == "N"]}
    suites = set()
    for row, rr in by_row.items():
        for i, r in enumerate(rr):
            # with prob p_suite, room i is reached only through its west neighbour (a suite)
            if i > 0 and (rr[i - 1].id not in suites) and rng.random() < p_suite:
                suites.add(r.id)
    for row, rr in by_row.items():
        ywall = yc0 if row == "S" else yc1
        for i, r in enumerate(rr):
            x0, _, x1, _ = r.bbox
            if r.id in suites:          # door in the partition to the west neighbour
                xm = (rr[i - 1].bbox[2] + x0) / 2
                ym = r.bbox[1] + (r.bbox[3] - r.bbox[1]) * rng.uniform(0.3, 0.7)
                ym = round(ym / 50) * 50
                add_door((xm, ym), math.pi / 2, (rr[i - 1].id, r.id), INT_T)
                continue
            w_max = 1000
            xm = rng.uniform(x0 + w_max / 2 + 150, x1 - w_max / 2 - 150)
            xm = round(xm / 50) * 50
            add_door((xm, ywall), 0.0, (r.id, corr.id), INT_T, swing=1 if row == "N" else -1)  # swing into the room
    # exits at corridor ends
    n_exits = exits if exits is not None else rng.choice([1, 2, 2])
    ym = (yc0 + yc1) / 2
    ends = [(0.0, "W"), (L, "E")][: n_exits] if rng.random() < 0.5 else [(L, "E"), (0.0, "W")][: n_exits]
    for x, _ in ends:
        add_door((x, ym), math.pi / 2, (corr.id, EXT), EXT_T, width=rng.choice([900, 1000, 1200]))

    # ---------------------------------------------------------------- windows
    wn = 1
    for r in rooms:
        if rng.random() < p_no_window and r.kind in ("office", "meeting"):
            continue
        if r.kind in ("storage",) and rng.random() < 0.7:
            continue
        x0, _, x1, _ = r.bbox
        k = rng.choice([1, 1, 2, 2, 3]) if (x1 - x0) > 3200 else 1
        yw = 0.0 if r.row == "S" else H
        for j in range(k):
            xc = x0 + (x1 - x0) * (j + 1) / (k + 1)
            w = rng.choice([900, 1200]) if k > 1 else rng.choice([1200, 1500, 1800])
            w = min(w, (x1 - x0) / k - 300)
            plan.windows[f"w{wn}"] = Window(f"w{wn}", (round(xc / 10) * 10, yw), 0.0, int(w), r.id, EXT_T)
            openings.append(((round(xc / 10) * 10, yw), w))
            wn += 1

    # ---------------------------------------------------------------- walls
    lines = [((0, 0), (L, 0), EXT_T), ((0, H), (L, H), EXT_T), ((0, 0), (0, H), EXT_T), ((L, 0), (L, H), EXT_T),
             ((0, yc0), (L, yc0), INT_T), ((0, yc1), (L, yc1), INT_T)]
    lines += [((x, 0), (x, yc0), INT_T) for x in xb[1:-1]]
    lines += [((x, yc1), (x, H), INT_T) for x in xt[1:-1]]
    plan.walls = _wall_segments(lines, openings)
    plan.meta["wall_lines"] = lines

    # ---------------------------------------------------------------- symbols + clutter
    # label anchors (kept free of symbols so counts stay visually unambiguous)
    for r in rooms:
        c = r.shape.centroid
        r.label_pos = (c.x, c.y)
    corr.label_pos = (L * 0.3, (yc0 + yc1) / 2)
    door_pts = [d.center for d in plan.doors.values()]
    sn = 1
    for r in [corr] + rooms:
        rng = random.Random(f"{seed}-sym-{r.id}")   # per-room stream: edits elsewhere keep these symbols
        x0, y0, x1, y1 = r.bbox
        taken = [r.label_pos]
        lam = density * (2.5 if r.kind == "corridor" else 1.2)
        for kind in SYMBOL_KINDS:
            n = _poisson(rng, lam * (0.6 if kind == "extinguisher" else 1.0))
            if r.kind == "corridor":
                n = _poisson(rng, lam * 1.5)
            for _ in range(n):
                for _try in range(40):
                    p = (rng.uniform(x0 + 400, x1 - 400), rng.uniform(y0 + 300, y1 - 300))
                    ok = all(math.dist(p, q) > 650 for q in taken[1:]) and math.dist(p, taken[0]) > 1300 \
                        and all(math.dist(p, q) > 1300 for q in door_pts)
                    if ok:
                        break
                else:
                    continue
                taken.append(p)
                plan.symbols.append(Symbol(f"s{sn}", kind, p, r.id, 300)); sn += 1
        if r.kind in ("office", "meeting") and density > 0:
            for _ in range(_poisson(rng, 1.5 * density)):
                cx, cy = rng.uniform(x0 + 900, x1 - 900), rng.uniform(y0 + 900, y1 - 900)
                plan.symbols.append(Symbol(f"s{sn}", "furniture:desk", (cx, cy), r.id, 1400,
                                           poly=[(cx - 700, cy - 350), (cx + 700, cy - 350), (cx + 700, cy + 350), (cx - 700, cy + 350)]))
                sn += 1
                plan.symbols.append(Symbol(f"s{sn}", "furniture:chair", (cx, cy - 700), r.id, 250)); sn += 1

    # ---------------------------------------------------------------- grid
    gx = [(chr(65 + i), x) for i, x in enumerate(xb)]
    gy = [("1", 0.0), ("2", yc0), ("3", yc1), ("4", H)]
    plan.grid = {"x": gx, "y": gy}

    # ---------------------------------------------------------------- dimensions
    plan.dims = synth_dims(plan)
    return plan


def synth_dims(plan):
    m = plan.meta
    dims = []
    # chain dims (centre-line to centre-line) below and above the building
    # offset is along the left normal of p1->p2: + is up for a left-to-right dim, west for a bottom-up dim
    for row, xs, y, off in (("S", m["xb"], 0.0, -1400), ("N", m["xt"], m["H"], 1400)):
        rr = [r for r in plan.rooms.values() if getattr(r, "row", None) == row]
        for i in range(len(xs) - 1):
            dims.append(Dim(f"dim_{row}{i}", (xs[i], y), (xs[i + 1], y), off,
                            int(round(xs[i + 1] - xs[i])), ("room", rr[i].id, "x")))
    # overall length
    dims.append(Dim("dim_L", (0, 0), (m["L"], 0), -2600, int(m["L"]), ("building", "-", "x")))
    # vertical chain on the west side: south depth, corridor (CL), north depth
    ys = [0.0, m["yc0"], m["yc1"], m["H"]]
    for i, b in enumerate([("row", "S", "y"), ("row", "corridor", "y"), ("row", "N", "y")]):
        dims.append(Dim(f"dim_v{i}", (0, ys[i]), (0, ys[i + 1]), 1400, int(round(ys[i + 1] - ys[i])), b))
    # clear corridor width, drawn inside the corridor
    xc = m["L"] * 0.62
    dims.append(Dim("dim_clr", (xc, m["yc0"] + INT_T / 2), (xc, m["yc1"] - INT_T / 2), 0,
                    int(m["corridor_clear"]), ("room", "100", "clear_y"), prefix="CLR "))
    return dims


def _poisson(rng, lam):
    if lam <= 0:
        return 0
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1
