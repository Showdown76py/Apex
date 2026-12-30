"""Road geometry, vehicle localization and shortest paths on the BeamNG map."""

import json
from dataclasses import dataclass
from heapq import heappop, heappush
from math import atan2, degrees

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .types import BODY_HALF_WIDTH

# BeamNG stores each link's lane counts relative to its entry node.
GRAPH = """
local nodes = map.getMap().nodes
local result,adj = {},{}
for k,n in pairs(nodes) do
  result[tostring(k)] = {{n.pos.x,n.pos.y,n.pos.z},n.radius,{},{}}
  adj[k] = {}
end
for k,n in pairs(nodes) do
  for other,e in pairs(n.links) do
    if (e.drivability or 1) >= 0.5 and not e.hiddenInNavi and not e.gatedRoad and adj[other] then
      local _,fwd = string.gsub(e.lanes or "", "%+", "")
      local _,rev = string.gsub(e.lanes or "", "%-", "")
      if e.inNode == other then fwd,rev = rev,fwd end
      if not e.oneWay or e.inNode == k then adj[k][other] = {fwd,rev} end
      if not e.oneWay or e.inNode == other then adj[other][k] = {rev,fwd} end
    end
  end
end
for k,links in pairs(adj) do
  for other,counts in pairs(links) do
    table.insert(result[tostring(k)][3],tostring(other))
    table.insert(result[tostring(k)][4],counts)
  end
end
return jsonEncode(result)
"""


def query(bng, script):
    value = bng.control.queue_lua_command(script, response=True)
    return json.loads(value) if isinstance(value, (str, bytes)) else value


def turn(a, b):
    """Return the signed heading change in degrees, positive to the left."""
    return degrees(atan2(a[0] * b[1] - a[1] * b[0], a[:2] @ b[:2]))


@dataclass(frozen=True)
class Section:
    """Directed road segment in the XY plane. Radius is half the road width."""

    start: np.ndarray
    direction: np.ndarray
    length: float
    radius: float
    two_way: bool
    lanes: tuple[int, int] = (0, 0)  # along this edge, opposing

    def same_axis(self, other):
        """Compare the directed centerline independently of lane counts and widths."""
        return (
            self.length == other.length
            and np.array_equal(self.start, other.start)
            and np.array_equal(self.direction, other.direction)
        )

    def lane_offset(self, side, left_traffic=False):
        """Signed distance left of the road axis to the turn-side through lane."""
        along, opposing = self.lanes
        if along <= 0 or opposing < 0:
            return None
        width = 2.0 * self.radius / (along + opposing)
        middle = (0.5 if left_traffic else -0.5) * opposing * width
        return middle + np.sign(side) * 0.5 * (along - 1) * width


@dataclass(frozen=True)
class Junction:
    incoming: Section
    outgoing: Section
    side: int  # positive left

    def tangent_arc(self, left_traffic=False, body_half=BODY_HALF_WIDTH):
        """Largest arc tangent to the two lanes that clears the inner corner.

        Return its radius and how far before the intersection of the road
        axes the arc leaves the approach lane. Long connectors are separate
        roads and cannot be treated as a single corner.
        """
        a, b = self.incoming, self.outgoing
        c = float(a.direction @ b.direction)
        if (
            abs(c) >= 1.0
            or np.linalg.norm(b.start - a.start - a.length * a.direction) > a.radius + b.radius
        ):
            return None
        entry = a.lane_offset(self.side, left_traffic)
        exit = b.lane_offset(self.side, left_traffic)
        if entry is None or exit is None:
            return None
        u, v = a.radius - body_half - self.side * entry, b.radius - body_half - self.side * exit
        if min(u, v) <= 0.0:
            return None
        sine = self.side * (a.direction[0] * b.direction[1] - a.direction[1] * b.direction[0])
        if sine <= 0.0:
            return None
        span = u + v + np.sqrt(2.0 * (1.0 + c) * u * v)
        distance = (span + self.side * (exit - c * entry)) / sine
        return float(span / (1.0 - c)), float(distance)


@dataclass(frozen=True)
class Approach:
    """Current multi-lane approach and preferred side of the next decision."""

    incoming: Section
    outgoing: Section
    side: int
    distance: float


@dataclass(frozen=True)
class Fork:
    """Two forward branches. The chosen exit is on side +1 if left of the other."""

    incoming: Section
    outgoing: Section
    alternative: Section
    side: int
    distance: float  # signed metres to the split, negative on the first exit edge
    leaves_ring: bool = False

    @property
    def single_lane(self):
        return all(e.lanes == (1, 0) for e in (self.incoming, self.outgoing, self.alternative))


class RoadMap:
    """Directed roads with 3D map matching and lane geometry in the XY plane.

    Each node gives its position, road radius, outgoing node names and
    optional pairs of lane counts in the forward and opposing directions.
    Node indices follow sorted names, independent of Lua iteration order.
    """

    def __init__(self, data):
        usable = {k for k, row in data.items() if row[2]}
        usable.update(n for row in data.values() for n in row[2] if n in data)
        self.names = sorted(usable)
        if not self.names:
            raise ValueError("Aucune route disponible")
        ids = {k: i for i, k in enumerate(self.names)}
        self.points = np.asarray([data[k][0] for k in self.names], float)
        self.widths = np.asarray([data[k][1] for k in self.names], float)
        self.links = [[ids[n] for n in data[k][2] if n in ids] for k in self.names]
        self.tree = cKDTree(self.points)
        self._sweep = self._tree = None
        self.edges = np.array(
            [(i, j) for i, links in enumerate(self.links) for j in links], dtype=int
        )
        self.in_degree = np.bincount(self.edges[:, 1], minlength=len(self.names))
        self._lanes = {}
        for i, k in enumerate(self.names):
            row = data[k]
            if len(row) > 3 and len(row[3]) == len(row[2]):
                for n, counts in zip(row[2], row[3]):
                    if n in ids and len(counts) == 2:
                        self._lanes[i, ids[n]] = tuple(map(int, counts))
        self.lane_counts = np.array(
            [self._lanes.get((a, b), (0, 0)) for a, b in self.edges], dtype=int
        )
        self.starts = self.points[self.edges[:, 0]]
        self.vectors = self.points[self.edges[:, 1]] - self.starts
        self.norm2 = np.maximum(0.001, (self.vectors**2).sum(axis=1))
        self._lengths = {
            tuple(edge): float(length)
            for edge, length in zip(self.edges, np.linalg.norm(self.vectors, axis=1))
        }
        self._heading = {
            tuple(edge): float(a)
            for edge, a in zip(self.edges, np.arctan2(self.vectors[:, 1], self.vectors[:, 0]))
        }

    def section(self, a, b):
        diff = self.points[b, :2] - self.points[a, :2]
        length = float(np.linalg.norm(diff))
        radius = float((self.widths[a] + self.widths[b]) * 0.5)
        if length > 0 and radius > 0 and np.isfinite([length, radius]).all():
            return Section(
                self.points[a, :2],
                diff / length,
                length,
                radius,
                a in self.links[b],
                self._lanes.get((a, b), (0, 0)),
            )
        return None

    def nearest(self, pos, forward):
        _, end, deviation = self.nearest_segment(pos, forward)
        return end, deviation

    def _lane_match(
        self, candidates, dif, distance, radii, cosine, left_traffic, forward, wheelbase
    ):
        """Rank overlapping roads by the closest legal lane and heading.

        A slip road can cross the centre of a through lane. The lateral
        coordinate is measured relative to each lane, keeping the vertical
        component of the original 3-D projection for stacked roads.
        """

        def loss(index):
            radius = radii[index]
            error2 = distance[index] ** 2
            along, opposing = self.lane_counts[index]
            d = self.vectors[index]
            length = np.hypot(d[0], d[1])
            half = radius
            wrong_side = False
            if along > 0 and opposing >= 0 and length > 0.0:
                lateral = (d[0] * dif[index, 1] - d[1] * dif[index, 0]) / length
                half = radius / (along + opposing)
                centre = (1 if left_traffic else -1) * opposing * half
                offset = lateral - centre
                # A lane on our side outranks a nearer opposing lane in
                # the overlap, including in the middle of a curved turn.
                wrong_side = (
                    opposing > 0 and (offset if not left_traffic else -offset) > along * half
                )
                lane = min(along - 1, max(0, round(0.5 * (offset / half + along - 1))))
                lane_error = offset - (2 * lane - along + 1) * half
                # Prefer the lane containing both axles. In a fork a rear
                # axle alone often sits on the axis of the wrong branch.
                yaw_sin = (d[0] * forward[1] - d[1] * forward[0]) / length
                front = lane_error + wheelbase * yaw_sin
                error2 = max(0.0, error2 - lateral**2) + max(lane_error**2, front**2)
            # Distance between the two heading vectors at half a lane width.
            return wrong_side, error2 + 2.0 * half**2 * (1.0 - cosine[index])

        return min(candidates, key=loss)

    def _overlaps_branch(self, a, b, start):
        """Can the other branch start inside this edge, before separation?

        Walk only forward within the footprint of a-b. A road crossing the
        same XY coordinates (or running parallel without a fork) is excluded.
        """
        if a == start:
            return True
        if len(self.links[a]) < 2:
            return False
        d = self.points[b] - self.points[a]
        length2 = d @ d
        if not length2:
            return False

        def station(node):
            delta = self.points[node] - self.points[a]
            u = (delta @ d) / length2
            if 0.0 < u < 1.0 and np.linalg.norm(delta - u * d) <= (
                (1.0 - u) * self.widths[a] + u * self.widths[b]
            ):
                return u
            return None

        if station(start) is None:
            return False
        stack = [(a, 0.0)]
        seen = {a, b}
        while stack:
            node, last = stack.pop()
            for n in self.links[node]:
                if n in seen:
                    continue
                u = station(n)
                if u is not None and u > last:
                    if n == start:
                        return True
                    seen.add(n)
                    stack.append((n, u))
        return False

    def _projections(self, pos, forward):
        dif = pos - self.starts
        u = np.clip(np.einsum("ij,ij->i", dif, self.vectors) / self.norm2, 0.0, 1.0)
        distance = np.linalg.norm(dif - u[:, None] * self.vectors, axis=1)
        cosine = (self.vectors @ forward) / np.sqrt(self.norm2)
        return dif, u, distance, cosine

    def nearest_segment(self, pos, forward, *, prefer_aligned=False, left_traffic=False):
        if prefer_aligned:
            return next(self.origins(pos, forward, left_traffic))
        # Segment projection avoids false off-road events on sparse maps.
        _, u, distance, cosine = self._projections(pos, forward)
        i = (distance - 2.0 * cosine).argmin()
        a, b = self.edges[i]
        radius = (1.0 - u[i]) * self.widths[a] + u[i] * self.widths[b]
        return int(a), int(b), float(distance[i] - radius)

    def origins(self, pos, forward, left_traffic=False, wheelbase=2.81):
        """Resolve the nearest lane, then any still shared fork footprints."""
        dif, u, distance, cosine = self._projections(pos, forward)
        radii = (1.0 - u) * self.widths[self.edges[:, 0]] + u * self.widths[self.edges[:, 1]]
        inside = (distance <= radii) & (radii > 0.0)
        aligned = np.flatnonzero(inside & (u > 0.0) & (u < 1.0) & (cosine > 0.95))
        if not len(aligned):
            # In a turn the rear axle can straddle the edge of a map
            # connector. Compare lane centres even then, rather than snapping
            # to the centreline of a road whose oncoming lane we cross.
            candidates = np.flatnonzero(inside & (u > 0.0) & (cosine > 0.0))
            # Very short links understate the paved area between two
            # branches. Count a nearby continuation only if its heading
            # agrees and it is connected inside the same fork.
            nearby = np.flatnonzero(
                (~inside)
                & (u > 0.0)
                & (u < 1.0)
                & (cosine > 0.95)
                & (distance <= radii + wheelbase)
                & (radii > 0.0)
            )
            compatible = [
                j
                for j in nearby
                if any(
                    self._overlaps_branch(*self.edges[k], self.edges[j, 0])
                    or self._overlaps_branch(*self.edges[j], self.edges[k, 0])
                    for k in candidates
                )
            ]
            aligned = [*candidates, *compatible]
        i = (
            self._lane_match(
                aligned, dif, distance, radii, cosine, left_traffic, forward, wheelbase
            )
            if len(aligned)
            else (distance - 2.0 * cosine).argmin()
        )
        a, b = map(int, self.edges[i])
        yield a, b, float(distance[i] - radii[i])
        if not inside[i]:
            return
        for j in np.flatnonzero(inside & (u < 1.0) & (cosine > np.sqrt(0.5))):
            if j == i:
                continue
            c, d = map(int, self.edges[j])
            if not (self._overlaps_branch(a, b, c) or self._overlaps_branch(c, d, a)):
                continue
            # A road with opposing lanes is only reachable on our own side.
            along, opposing = self.lane_counts[j]
            if along <= 0 or opposing < 0:
                continue
            dx, dy, _ = self.vectors[j]
            length = np.hypot(dx, dy)
            if length == 0.0:
                continue
            lateral = (dx * dif[j, 1] - dy * dif[j, 0]) / length
            half = radii[j] / (along + opposing)
            centre = (1 if left_traffic else -1) * opposing * half
            if abs(lateral - centre) + BODY_HALF_WIDTH <= along * half:
                yield c, d, float(distance[j] - radii[j])

    def oncoming_station(self, pose, a, b, wheelbase):
        """Longitudinal coordinate on a one-way road occupied in reverse.

        Neither the nearest edge alone nor a momentary negative heading at
        an intersection is sufficient. Both axles must be over the finite
        road in 3D, heading more along it than across it.
        """
        lanes, opposite = self._lanes.get((a, b), (0, 0))
        if not lanes or opposite or a in self.links[b]:
            return None
        delta = self.points[b] - self.points[a]
        length = float(np.linalg.norm(delta))
        if length <= wheelbase:
            return None
        axis = delta / length
        forward = pose.rotation[:, 0]
        along = float(axis @ forward)
        if along >= 0.0 or 2.0 * along**2 <= 1.0:
            return None
        rear = pose.pos - self.points[a]
        station = float(rear @ axis)
        for lever in (0.0, wheelbase):
            u = station + lever * along
            if not 0.0 < u < length:
                return None
            radius = self.widths[a] + (self.widths[b] - self.widths[a]) * u / length
            if np.linalg.norm(rear + lever * forward - u * axis) > radius:
                return None
        return station

    def match_route(self, pose, previous, route):
        """Resolve overlapping roads using a finite, forward route segment in 3D."""
        for node in route[:6]:
            delta = self.points[node] - self.points[previous]
            offset = pose.pos - self.points[previous]
            length2 = delta @ delta
            if length2 > 0.0 and delta @ pose.rotation[:, 0] > 0.85 * np.sqrt(length2):
                u = (offset @ delta) / length2
                if 0.0 <= u <= 1.0:
                    radius = (1.0 - u) * self.widths[previous] + u * self.widths[node]
                    deviation = np.linalg.norm(offset - u * delta) - radius
                    if deviation <= 0.0:
                        return node, float(deviation)
            previous = node
        return None

    def change_of_heading(self, a, b, c):
        """Absolute rotation (radians) at a directed transition."""
        incoming = self._heading.get((a, b))
        if incoming is None:
            return 0.0
        angle = abs(self._heading[b, c] - incoming)
        return min(angle, 2.0 * np.pi - angle)

    def _reverse_path(self, previous, start, end, wheelbase):
        """One shortest-path tree per goal on the directed edge graph.

        In the absence of exclusions and waypoints the best suffix is
        independent of the starting pose. Count the same length and angle
        as in A*. Reuse it for ambiguous origins and missed-turn recovery.
        """
        graph = self._sweep
        if graph is None or graph[0] != wheelbase:
            edges = [tuple(map(int, edge)) for edge in self.edges]
            index = {edge: i for i, edge in enumerate(edges)}
            pairs = [(i, index[b, c]) for i, (_, b) in enumerate(edges) for c in self.links[b]]
            x, y = np.array(pairs, dtype=np.int32).reshape(-1, 2).T
            lengths = np.linalg.norm(self.vectors, axis=1)
            angles = np.arctan2(self.vectors[:, 1], self.vectors[:, 0])
            gap = np.abs(angles[x] - angles[y])
            cost = lengths[y] + wheelbase * np.minimum(gap, 2.0 * np.pi - gap)
            matrix = csr_matrix((cost, (y, x)), shape=(len(edges),) * 2)
            self._sweep = graph = wheelbase, index, matrix
        _, index, matrix = graph
        tree = self._tree
        if tree is None or tree[0] != (wheelbase, end):
            targets = np.flatnonzero(self.edges[:, 1] == end)
            if not len(targets):
                raise ValueError("Aucun itinéraire praticable")
            distance, successor, _ = dijkstra(
                matrix, indices=targets, min_only=True, return_predecessors=True
            )
            self._tree = tree = (wheelbase, end), successor, distance
        node = index[previous, start]
        result = [start]
        while result[-1] != end:
            node = int(tree[1][node])
            if node < 0:
                raise ValueError("Aucun itinéraire praticable")
            result.append(int(self.edges[node, 1]))
        return result

    def path(self, start, end, excluded=(), *, previous=-1, via=None, forbidden=(), wheelbase=0.0):
        """Shortest path with optional restrictions on specific sequences of edges.

        For a banned turn A-B-C-D, reaching C from X must still allow C-D.
        Retain only the suffixes which might complete a banned sequence.
        """
        if not 0 <= end < len(self.points) or (via is not None and not 0 <= via < len(self.points)):
            raise ValueError("Destination inconnue")
        if not 0.0 <= wheelbase < np.inf:
            raise ValueError("Empattement invalide")
        if wheelbase and not forbidden and via is None and (previous, start) in self._lengths:
            route = self._reverse_path(previous, start, end, wheelbase)
            if not excluded or not any(edge in excluded for edge in zip(route, route[1:])):
                return route
        prefixes = {seq[:i] for seq in forbidden for i in range(1, len(seq))}

        def suffix(seq):
            longest = ()
            while seq:
                if seq in forbidden:
                    return None
                if not longest and seq in prefixes:
                    longest = seq
                seq = seq[1:]
            return longest

        # Removing a turn or a road can never shorten the shortest path.
        # Reuse the unconstrained reverse distances, when available, as
        # an admissible A* heuristic on retries. This avoids a large search
        # in the control loop after excluding an unsupported reversal.
        tree = self._tree
        known = (
            wheelbase
            and tree is not None
            and tree[0] == (wheelbase, end)
            and (previous, start) in self._lengths
        )
        if known:
            index = self._sweep[1]

            def estimate(a, b):
                return float(tree[2][index[a, b]])
        else:
            direct = np.linalg.norm(self.points - self.points[end], axis=1).tolist()

            def estimate(a, b):
                return direct[b]

        # A heading change also sweeps the front axle sideways by
        # wheelbase * |d yaw| in the rear-axle frame. Penalize that total
        # variation, without changing distances or vehicle commands. The
        # best continuation can depend on the incoming road.
        directional = bool(forbidden or wheelbase)
        source = (
            previous if directional else -1,
            start,
            suffix((previous, start)),
            via in (None, start),
        )
        cost, parent, queue = {source: 0.0}, {}, [(estimate(previous, start), 0.0, source)]
        while queue:
            _, value, state = heappop(queue)
            if value > cost[state]:
                continue
            incoming, i, trail, visited = state
            if i == end and visited:
                route = [end]
                while state != source:
                    state = parent[state]
                    route.append(state[1])
                return route[::-1]
            for j in self.links[i]:
                # On a retry a two-edge loop would only hide another U-turn.
                if (i, j) in excluded or (forbidden and j == incoming):
                    continue
                remaining = suffix(trail + (j,)) if prefixes else ()
                if remaining is None:
                    continue
                target = (i if directional else -1, j, remaining, visited or j == via)
                new = value + self._lengths[i, j]
                if wheelbase:
                    new += wheelbase * self.change_of_heading(incoming, i, j)
                if new < cost.get(target, np.inf):
                    cost[target], parent[target] = new, state
                    heappush(queue, (new + estimate(i, j), new, target))
        raise ValueError("Aucun itinéraire praticable")
