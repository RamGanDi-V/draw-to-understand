"""Source-independent semantic plan model. Units: millimetres, y axis up.

Everything a question can ask about lives here, so answers are computed from
this object and never from pixels. Adapters (synthetic, IFC, ...) fill it in.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass, field

from shapely.geometry import Point, Polygon

EXT = "EXT"   # pseudo-room id for the outside


@dataclass
class Room:
    id: str                 # unique key, also the room number printed on the sheet, e.g. "104"
    name: str               # "Office", "Corridor", "Bedroom 1"
    kind: str               # office | corridor | wc | storage | bedroom | living | kitchen | stair | other
    poly: list              # [(x, y), ...] outline in mm
    label_pos: tuple | None = None   # where the room tag is printed (mm)

    @property
    def shape(self) -> Polygon:
        return Polygon(self.poly)

    @property
    def bbox(self):
        xs, ys = zip(*self.poly)
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def area_m2(self) -> float:
        return self.shape.area / 1e6


@dataclass
class Door:
    id: str                 # internal id
    tag: str                # tag printed on the plan and in the schedule, e.g. "D07"
    center: tuple           # (x, y) mm, centre of the opening
    angle: float            # direction of the wall the door sits in (rad)
    width: int              # nominal leaf width, mm
    rooms: tuple            # (room_a, room_b); EXT = outside
    height: int = 2100
    fire_rating: str = "-"  # "-", "30 min", "60 min"
    swing: int = 1          # +1 / -1: side of the wall the leaf swings to
    thickness: float = 150  # wall thickness at the door (mm)
    hinge: int = 1          # +1 / -1: hinge at the + or - end of the opening


@dataclass
class Window:
    id: str
    center: tuple
    angle: float
    width: int
    room: str
    thickness: float = 300


@dataclass
class Symbol:
    id: str
    kind: str               # smoke_detector | extinguisher | outlet | sprinkler | furniture:<name>
    pos: tuple
    room: str
    size: float = 300.0     # mm, for footprints (furniture) or symbol size hint
    poly: list | None = None


@dataclass
class Dim:
    """A dimension string. `binds` says what it measures, e.g. ("room", "104", "x")."""
    id: str
    p1: tuple               # measured points (mm)
    p2: tuple
    offset: float           # signed offset of the dimension line from p1-p2 (mm, left normal)
    value: int              # the number written on the sheet
    binds: tuple
    prefix: str = ""        # e.g. "CLR "


@dataclass
class Plan:
    name: str
    rooms: dict = field(default_factory=dict)      # id -> Room
    walls: list = field(default_factory=list)      # list of wall footprint polygons [(x, y), ...]
    doors: dict = field(default_factory=dict)      # id -> Door
    windows: dict = field(default_factory=dict)    # id -> Window
    symbols: list = field(default_factory=list)    # list of Symbol
    dims: list = field(default_factory=list)       # list of Dim
    links: list = field(default_factory=list)      # open passages without a door [(room_a, room_b)]
    grid: dict = field(default_factory=dict)       # {"x": [(label, x)], "y": [(label, y)]}
    source: str = "synthetic"
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ helpers
    def copy(self) -> "Plan":
        return copy.deepcopy(self)

    @property
    def bbox(self):
        xs = [x for r in self.rooms.values() for x, _ in r.poly]
        ys = [y for r in self.rooms.values() for _, y in r.poly]
        for w in self.walls:
            xs += [x for x, _ in w]; ys += [y for _, y in w]
        return min(xs), min(ys), max(xs), max(ys)

    def room_at(self, p, tol=1.0):
        pt = Point(p)
        best, bd = EXT, tol
        for r in self.rooms.values():
            d = r.shape.distance(pt)
            if d < bd or (d == 0 and best == EXT):
                best, bd = r.id, d
        return best

    def doors_of(self, rid):
        return [d for d in self.doors.values() if rid in d.rooms]

    def windows_of(self, rid):
        return [w for w in self.windows.values() if w.room == rid]

    def symbols_in(self, rid, kind=None):
        return [s for s in self.symbols if s.room == rid and (kind is None or s.kind == kind)]

    def door_between(self, a, b):
        return [d for d in self.doors.values() if set(d.rooms) == {a, b}]

    # ------------------------------------------------------------- topology
    def door_graph(self):
        """room -> {neighbour: cost}; cost 1 through a door, 0 through an open passage."""
        g = {rid: {} for rid in self.rooms}
        g[EXT] = {}
        for d in self.doors.values():
            a, b = d.rooms
            g.setdefault(a, {})[b] = 1
            g.setdefault(b, {})[a] = 1
        for a, b in self.links:
            g[a][b] = 0
            g[b][a] = 0
        return g

    def doors_to_exit(self, rid):
        """Minimum number of doors passed from room `rid` to the outside (0-1 BFS; None if unreachable)."""
        g = self.door_graph()
        dist, q = {rid: 0}, deque([rid])
        while q:
            u = q.popleft()
            for v, c in g[u].items():
                if v not in dist or dist[u] + c < dist[v]:
                    dist[v] = dist[u] + c
                    (q.appendleft if c == 0 else q.append)(v)
        return dist.get(EXT)

    def wall_adjacent(self, a, b, min_shared=500.0, wall_gap=400.0):
        """Rooms that share a wall (outlines within `wall_gap` along >= `min_shared` mm)."""
        A, B = self.rooms[a].shape, self.rooms[b].shape
        shared = A.buffer(wall_gap / 2, join_style=2).intersection(B.buffer(wall_gap / 2, join_style=2))
        if shared.is_empty:
            return False
        minx, miny, maxx, maxy = shared.bounds
        return max(maxx - minx, maxy - miny) >= min_shared


def seg_dir(angle):
    return math.cos(angle), math.sin(angle)


def renumber(plan: Plan, room_offset: int = 0, tag_offset: int = 0) -> Plan:
    """Shift room numbers (101 -> 101 + room_offset) and door tags (D01 -> D(1 + tag_offset)) so that
    ids carry no prior (otherwise "101" / "D01" are frequent answers). Returns a new plan."""
    import re as _re
    p = plan.copy()

    def rmap(rid):
        return str(int(rid) + room_offset) if rid != EXT and rid.isdigit() else rid
    p.rooms = {rmap(k): r for k, r in p.rooms.items()}
    for k, r in p.rooms.items():
        r.id = k
    for d in p.doors.values():
        d.rooms = tuple(rmap(x) for x in d.rooms)
        n = int(_re.sub(r"\D", "", d.tag)) + tag_offset
        d.tag = f"D{n:02d}"
    for w in p.windows.values():
        w.room = rmap(w.room)
    for s in p.symbols:
        s.room = rmap(s.room)
    for dm in p.dims:
        if dm.binds[0] == "room":
            dm.binds = (dm.binds[0], rmap(dm.binds[1]), dm.binds[2])
    p.links = [(rmap(a), rmap(b)) for a, b in p.links]
    p.name = f"{plan.name}~r{room_offset}t{tag_offset}"
    p.meta["renumber"] = (room_offset, tag_offset)
    return p
