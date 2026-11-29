"""Independent reference geometry for the contact v2 Phase 2 tests.

Nothing here imports ``psierra.contact``: the distances are written from the
textbook closest-point constructions so the tests do not inherit a bug from
the implementation under test.

- point–segment: clamped orthogonal projection.
- point–triangle: orthogonal projection onto the plane when it falls inside
  (barycentric coordinates >= 0), otherwise the minimum over the three edges
  (Ericson, *Real-Time Collision Detection*, §5.1.5).
- segment–segment: the unconstrained critical point of |a(u) - b(v)|^2 when it
  lies in [0, 1]^2, otherwise the minimum of the four endpoint–segment
  distances (the minimum of a convex quadratic over a square is interior or on
  its boundary). Exact for parallel segments as well (Ericson §5.1.9).
"""

from __future__ import annotations

import numpy as np


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of points p (N, 3) to segments [a, b] (N, 3)."""
    ab = b - a
    t = np.einsum("na,na->n", p - a, ab) / np.einsum("na,na->n", ab, ab)
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(p - a - t[:, None] * ab, axis=1)


def point_triangle_distance(p: np.ndarray, t0: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Distance of points p (N, 3) to triangles (t0, t1, t2), each (N, 3)."""
    p, t0, t1, t2 = (np.atleast_2d(np.asarray(v, dtype=np.float64)) for v in (p, t0, t1, t2))
    e1, e2 = t1 - t0, t2 - t0
    n = np.cross(e1, e2)
    nn = np.einsum("na,na->n", n, n)
    w = p - t0
    # Barycentric coordinates of the projection (Cramer's rule with the normal).
    b1 = np.einsum("na,na->n", np.cross(w, e2), n) / nn
    b2 = np.einsum("na,na->n", np.cross(e1, w), n) / nn
    inside = (b1 >= 0.0) & (b2 >= 0.0) & (b1 + b2 <= 1.0)
    plane = np.abs(np.einsum("na,na->n", w, n)) / np.sqrt(nn)
    edges = np.minimum.reduce(
        [point_segment_distance(p, t0, t1), point_segment_distance(p, t1, t2), point_segment_distance(p, t2, t0)]
    )
    return np.where(inside, np.minimum(plane, edges), edges)


def segment_segment_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> np.ndarray:
    """Distance between segments [a0, a1] and [b0, b1], each (N, 3)."""
    a0, a1, b0, b1 = (np.atleast_2d(np.asarray(v, dtype=np.float64)) for v in (a0, a1, b0, b1))
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = np.einsum("na,na->n", d1, d1)
    e = np.einsum("na,na->n", d2, d2)
    b = np.einsum("na,na->n", d1, d2)
    c = np.einsum("na,na->n", d1, r)
    f = np.einsum("na,na->n", d2, r)
    den = a * e - b * b
    ok = den > 1e-14 * a * e
    safe = np.where(ok, den, 1.0)
    u = (b * f - c * e) / safe
    v = (a * f - b * c) / safe
    interior = ok & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    d_int = np.linalg.norm(a0 + u[:, None] * d1 - b0 - v[:, None] * d2, axis=1)
    d_bnd = np.minimum.reduce(
        [
            point_segment_distance(a0, b0, b1),
            point_segment_distance(a1, b0, b1),
            point_segment_distance(b0, a0, a1),
            point_segment_distance(b1, a0, a1),
        ]
    )
    return np.where(interior, np.minimum(d_int, d_bnd), d_bnd)


def grid_sheet(nx: int, ny: int, h: float, *, diagonal: str = "alternate") -> tuple[np.ndarray, np.ndarray]:
    """Flat (nx+1) x (ny+1) vertex grid in z = 0 with spacing h, triangles wound +z."""
    gx, gy = np.meshgrid(np.arange(nx + 1) * h, np.arange(ny + 1) * h, indexing="ij")
    X = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    faces = []
    for i in range(nx):
        for j in range(ny):
            v00, v10, v11, v01 = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            if diagonal == "alternate" and (i + j) % 2:
                faces += [[v00, v10, v01], [v10, v11, v01]]
            else:
                faces += [[v00, v10, v11], [v00, v11, v01]]
    return X, np.array(faces, dtype=np.int64)


def triangle_areas(X: np.ndarray, F: np.ndarray) -> np.ndarray:
    t = X[F]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def barrier(s: np.ndarray, s_hat: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contract §1.3: b(s) = -(s - ŝ)^2 ln(s/ŝ) for s < ŝ, and b', b'' (written out independently)."""
    s = np.asarray(s, dtype=np.float64)
    act = s < s_hat
    b = np.where(act, -((s - s_hat) ** 2) * np.log(np.where(act, s, s_hat) / s_hat), 0.0)
    db = np.where(act, -2.0 * (s - s_hat) * np.log(np.where(act, s, s_hat) / s_hat) - (s - s_hat) ** 2 / s, 0.0)
    d2b = np.where(
        act,
        -2.0 * np.log(np.where(act, s, s_hat) / s_hat) - 4.0 * (s - s_hat) / s + (s - s_hat) ** 2 / s**2,
        0.0,
    )
    return b, db, d2b


# ---------------------------------------------------------------------------
# Improved max approximator (contract §1.3a; Li et al. 2023, Convergent IPC §4.2–4.3)
# ---------------------------------------------------------------------------


def _surface_topology(F: np.ndarray, n_v: int) -> dict:
    """Edges (sorted rows), faces per edge, interior edges/vertices and valence of one surface."""
    directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    interior_edge = counts == 2
    boundary_vertex = np.zeros(n_v, dtype=bool)
    boundary_vertex[E[~interior_edge].ravel()] = True
    valence = np.bincount(E.ravel(), minlength=n_v)
    return {"E": E, "interior_edge": interior_edge, "interior_vertex": ~boundary_vertex, "valence": valence}


class ImprovedMaxReference:
    """Brute-force contact energy of contract §1.3a over *all* primitives (no broad phase).

    E_c = κ/d̂² [ α Σ_x (A_x/2) Ψ_s(x) + (1 − α) Σ_e (A_e/2) Ψ_w(e) ],

    Ψ_s(x) = Σ_{t ∌ x} b(x,t) − Σ_{e ∈ E_int, e ⊄ St(x)} b(x,e) + Σ_{y ∈ V_int, y ∉ St(x)} b(x,y),
    Ψ_w(e) = Σ_{e' ∩ e = ∅} b(e,e') − Σ_{y ∉ e} (ρ(y) − 1) b(y,e).

    Written from the formulas, one vertex / edge at a time:
    - vertices are identified by their global row (``rows``) for every incidence test;
    - St(x) = all faces containing row(x), their edges and their vertices;
    - E_int / V_int / ρ are computed per surface (an edge is interior when two faces
      of its own surface share it);
    - without self-contact a primitive is admissible only if it belongs to another
      surface than x (or e);
    - A_x = (1/3) Σ incident face areas, A_e = (1/3) Σ incident face areas (reference X);
    - d̂ = ρ_d h̄ (h̄ mean edge length over all surfaces), κ = κ̂ E / d̂.
    """

    def __init__(self, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        X, F, E, rows, Av, Ae, sv, sf, se, int_e, int_v, val = ([] for _ in range(12))
        off = 0
        for k, (Xk, Fk, rk) in enumerate(parts):
            Xk, Fk = np.asarray(Xk, dtype=np.float64), np.asarray(Fk, dtype=np.int64)
            topo = _surface_topology(Fk, len(Xk))
            Ek = topo["E"]
            area = triangle_areas(Xk, Fk)
            av = np.zeros(len(Xk))
            for j in range(3):
                np.add.at(av, Fk[:, j], area / 3.0)
            lookup = {tuple(e): i for i, e in enumerate(Ek)}
            ae = np.zeros(len(Ek))
            for f, a in zip(Fk, area):
                for i, j in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                    ae[lookup[(min(i, j), max(i, j))]] += a / 3.0
            X.append(Xk)
            F.append(Fk + off)
            E.append(Ek + off)
            rows.append(np.asarray(rk, dtype=np.int64))
            Av.append(av)
            Ae.append(ae)
            sv.append(np.full(len(Xk), k))
            sf.append(np.full(len(Fk), k))
            se.append(np.full(len(Ek), k))
            int_e.append(topo["interior_edge"])
            int_v.append(topo["interior_vertex"])
            val.append(topo["valence"])
            off += len(Xk)
        self.X, self.F, self.E = np.vstack(X), np.vstack(F), np.vstack(E)
        self.rows = np.concatenate(rows)
        self.Av, self.Ae = np.concatenate(Av), np.concatenate(Ae)
        self.sv, self.sf, self.se = np.concatenate(sv), np.concatenate(sf), np.concatenate(se)
        self.interior_edge, self.interior_vertex = np.concatenate(int_e), np.concatenate(int_v)
        self.valence = np.concatenate(val)
        self.hbar = float(np.mean(np.linalg.norm(self.X[self.E[:, 1]] - self.X[self.E[:, 0]], axis=1)))
        r = self.rows
        self.face_rows = r[self.F]
        self.edge_rows = r[self.E]
        # Closed star of each vertex, by global row.
        self.star_vertices: list[set[int]] = []
        self.star_edges: list[set[tuple[int, int]]] = []
        for i in range(len(self.X)):
            fr = self.face_rows[np.any(self.face_rows == r[i], axis=1)]
            self.star_vertices.append(set(fr.ravel().tolist()))
            self.star_edges.append(
                {tuple(sorted((int(f[a]), int(f[b])))) for f in fr for a, b in ((0, 1), (1, 2), (2, 0))}
            )

    def parameters(self, rho: float, kappa_hat: float, E: float) -> tuple[float, float]:
        dhat = rho * self.hbar
        return dhat, kappa_hat * E / dhat

    def terms(self, x: np.ndarray, self_contact: bool, alpha: float, dhat: float) -> dict:
        """All terms with s < ŝ: {(kind, key): [weight, s, local vertices]} (weights without κ/d̂²).

        Keys: PT (x, f), EE (e, e') with e < e', PE (point, edge) (Ψ_s and Ψ_w merged),
        PP (x, y) ordered.
        """
        y = np.asarray(x, dtype=np.float64)[self.rows]
        s_hat = dhat * dhat
        out: dict = {}

        def add(key: tuple, w: float, s: float, verts: tuple) -> None:
            if s >= s_hat or w == 0.0:
                return
            if key in out:
                out[key][0] += w
            else:
                out[key] = [w, s, verts]

        nv, ne = len(self.X), len(self.E)
        for i in range(nv):
            ok_f = np.ones(len(self.F), bool) if self_contact else self.sf != self.sv[i]
            ok_e = np.ones(ne, bool) if self_contact else self.se != self.sv[i]
            ok_v = np.ones(nv, bool) if self_contact else self.sv != self.sv[i]
            ri = self.rows[i]
            wx = alpha * 0.5 * self.Av[i]
            # PT: triangles not containing x.
            fs = np.flatnonzero(ok_f & np.all(self.face_rows != ri, axis=1))
            if fs.size:
                t = y[self.F[fs]]
                d = point_triangle_distance(np.repeat(y[i][None], fs.size, 0), t[:, 0], t[:, 1], t[:, 2])
                for f, dd in zip(fs, d):
                    add(("PT", (i, int(f))), wx, dd * dd, (i, *self.F[f]))
            # PE (Ψ_s): interior edges not in St(x).
            for e in np.flatnonzero(ok_e & self.interior_edge):
                if tuple(sorted(self.edge_rows[e].tolist())) in self.star_edges[i]:
                    continue
                a, b = self.E[e]
                d = point_segment_distance(y[i][None], y[a][None], y[b][None])[0]
                add(("PE", (i, int(e))), -wx, d * d, (i, a, b))
            # PP: interior vertices not in St(x).
            for j in np.flatnonzero(ok_v & self.interior_vertex):
                if self.rows[j] in self.star_vertices[i]:
                    continue
                add(("PP", (i, int(j))), wx, float(np.sum((y[i] - y[j]) ** 2)), (i, j))

        if alpha < 1.0:
            for e in range(ne):
                we = (1.0 - alpha) * 0.5 * self.Ae[e]
                ok_e = np.ones(ne, bool) if self_contact else self.se != self.se[e]
                ok_v = np.ones(nv, bool) if self_contact else self.sv != self.se[e]
                re = self.edge_rows[e]
                a0, a1 = self.E[e]
                # EE: edges disjoint from e (each unordered pair receives A_e/2 from both sides).
                gs = np.flatnonzero(ok_e & ~np.any(np.isin(self.edge_rows, re), axis=1))
                if gs.size:
                    eb = self.E[gs]
                    n = gs.size
                    d = segment_segment_distance(
                        np.repeat(y[a0][None], n, 0), np.repeat(y[a1][None], n, 0), y[eb[:, 0]], y[eb[:, 1]]
                    )
                    for g, (b0, b1), dd in zip(gs, eb, d):
                        key = ("EE", (min(e, int(g)), max(e, int(g))))
                        add(key, we, dd * dd, (a0, a1, b0, b1) if e < g else (b0, b1, a0, a1))
                # PE (Ψ_w): vertices y not on e, weight −(ρ(y) − 1).
                js = np.flatnonzero(ok_v & ~np.isin(self.rows, re))
                if js.size:
                    n = js.size
                    d = point_segment_distance(y[js], np.repeat(y[a0][None], n, 0), np.repeat(y[a1][None], n, 0))
                    for j, dd in zip(js, d):
                        add(("PE", (int(j), e)), -we * (self.valence[j] - 1), dd * dd, (j, a0, a1))
        return out

    def energy(self, x: np.ndarray, self_contact: bool, alpha: float, rho: float, kappa_hat: float, E: float) -> float:
        dhat, kappa = self.parameters(rho, kappa_hat, E)
        terms = self.terms(x, self_contact, alpha, dhat)
        total = sum(w * barrier(np.array([s]), dhat * dhat)[0][0] for w, s, _ in terms.values())
        return float(kappa * total / dhat**2)

    def diagnostics(
        self, x: np.ndarray, self_contact: bool, alpha: float, rho: float, kappa_hat: float, E: float
    ) -> tuple[int, float]:
        """(number of active terms, signed Σ −∂E_k/∂d_k)."""
        dhat, kappa = self.parameters(rho, kappa_hat, E)
        terms = self.terms(x, self_contact, alpha, dhat)
        force = 0.0
        for w, s, _ in terms.values():
            db = barrier(np.array([s]), dhat * dhat)[1][0]
            force += -kappa / dhat**2 * w * db * 2.0 * np.sqrt(s)
        return len(terms), float(force)

    def point_term(self, x: np.ndarray, i: int, self_contact: bool, dhat: float) -> float:
        """Ψ_s(x_i) [L^2·...] = Σ of the point's barrier terms (α = 1, no area factor)."""
        terms = self.terms(x, self_contact, 1.0, dhat)
        s_hat = dhat * dhat
        total = 0.0
        for (kind, key), (w, s, _) in terms.items():
            if key[0] == i:
                total += np.sign(w) * barrier(np.array([s]), s_hat)[0][0]
        return float(total)

    def edge_term(self, x: np.ndarray, e: int, self_contact: bool, dhat: float) -> float:
        """Ψ_w(e) by brute force (no area factor)."""
        yv = np.asarray(x, dtype=np.float64)[self.rows]
        s_hat = dhat * dhat
        re = self.edge_rows[e]
        a0, a1 = self.E[e]
        ok_e = ~np.any(np.isin(self.edge_rows, re), axis=1)
        ok_v = ~np.isin(self.rows, re)
        if not self_contact:
            ok_e &= self.se != self.se[e]
            ok_v &= self.sv != self.se[e]
        gs, js = np.flatnonzero(ok_e), np.flatnonzero(ok_v)
        eb = self.E[gs]
        d_ee = segment_segment_distance(
            np.repeat(yv[a0][None], gs.size, 0), np.repeat(yv[a1][None], gs.size, 0), yv[eb[:, 0]], yv[eb[:, 1]]
        )
        d_pe = point_segment_distance(yv[js], np.repeat(yv[a0][None], js.size, 0), np.repeat(yv[a1][None], js.size, 0))
        return float(
            barrier(d_ee**2, s_hat)[0].sum() - np.sum((self.valence[js] - 1) * barrier(d_pe**2, s_hat)[0])
        )
