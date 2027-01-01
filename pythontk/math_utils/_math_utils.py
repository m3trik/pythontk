# !/usr/bin/python
# coding=utf-8
from bisect import bisect_left
import math
from operator import mul
from typing import (
    Callable,
    Dict,
    List,
    Tuple,
    Union,
    Sequence,
    Any,
    Optional,
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    import numpy as np

# from this package:
from pythontk.core_utils._core_utils import CoreUtils
from pythontk.core_utils.help_mixin import HelpMixin

# The facade's bodies, split by concept (CODE_STANDARD section 3): each is a
# MathUtils base; the public methods (signatures + docstrings) stay here for
# the flat ``ptk.<method>`` surface.
from pythontk.math_utils._clustering import _MathClusteringInternal
from pythontk.math_utils._curve_fit import _MathCurveFitInternal


class MathUtils(
    _MathClusteringInternal,
    _MathCurveFitInternal,
    HelpMixin,
):
    """ """

    # Centimeter-relative length factors (1 unit -> N centimeters).
    LENGTH_UNIT_FACTORS = {
        "mm": 0.1,
        "cm": 1.0,
        "m": 100.0,
        "km": 100000.0,
        "in": 2.54,
        "ft": 30.48,
        "yd": 91.44,
        "mi": 160934.4,
    }
    #: Radians in one of each angle unit (1 unit -> N radians).
    ANGLE_UNIT_RADIANS = {
        "rad": 1.0,
        "deg": math.pi / 180.0,
        "min": math.pi / 10800.0,
        "sec": math.pi / 648000.0,
    }

    @staticmethod
    def eval_expression(expression: str) -> str:
        """Evaluate a math expression string (calculator engine).

        Exposes the ``math`` module's functions/constants plus ``abs/round/min/max/pow``.
        The expression is parsed to an AST and only arithmetic nodes are evaluated
        (numeric literals; the binary operators ``+ - * / // % **``; unary ``+``/``-``;
        and calls to the exposed names). Attribute access, subscripting, comprehensions
        and every other construct return ``"Error"`` -- so a nulled-``__builtins__``
        escape such as ``(1).__class__.__base__.__subclasses__()`` cannot reach the
        object graph. Integer-valued floats are returned without a trailing ``.0``.

        Parameters:
            expression (str): e.g. ``"sin(pi/2) + 2**3"``.

        Returns:
            str: the formatted result, ``""`` for an empty expression, or ``"Error"``
                when the expression is invalid or uses a disallowed construct.

        Example:
            MathUtils.eval_expression("2+2")        -> "4"
            MathUtils.eval_expression("10/4")       -> "2.5"
            MathUtils.eval_expression("sqrt(16)")   -> "4"
        """
        if not expression:
            return ""
        import ast
        import operator

        allowed_names = {
            name: getattr(math, name) for name in dir(math) if not name.startswith("__")
        }
        allowed_names.update(
            {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
        )
        binops = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
        }
        unaryops = {ast.UAdd: operator.pos, ast.USub: operator.neg}

        def _ev(node):
            if isinstance(node, ast.Expression):
                return _ev(node.body)
            if isinstance(node, ast.Constant) and isinstance(
                node.value, (int, float, complex)
            ):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in binops:
                return binops[type(node.op)](_ev(node.left), _ev(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in unaryops:
                return unaryops[type(node.op)](_ev(node.operand))
            if isinstance(node, ast.Name) and node.id in allowed_names:
                return allowed_names[node.id]
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and not node.keywords
                and node.func.id in allowed_names
            ):
                fn = allowed_names[node.func.id]
                if callable(fn):
                    return fn(*[_ev(a) for a in node.args])
            raise ValueError("disallowed expression")

        try:
            result = _ev(ast.parse(expression, mode="eval"))
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            return str(result)
        except Exception:
            return "Error"

    @classmethod
    def convert_length_unit(cls, value: float, from_unit: str, to_unit: str) -> str:
        """Convert a length ``value`` between units (mm, cm, m, km, in, ft, yd, mi).

        Parameters:
            value (float): the numeric value to convert.
            from_unit (str): source unit key (one of ``LENGTH_UNIT_FACTORS``).
            to_unit (str): target unit key.

        Returns:
            str: the converted value rounded to 6 decimals, or ``"Error"`` for an
                unknown unit / non-numeric value.

        Example:
            MathUtils.convert_length_unit(100, "cm", "m")  -> "1.0"
            MathUtils.convert_length_unit(1, "in", "cm")   -> "2.54"
        """
        try:
            factors = cls.LENGTH_UNIT_FACTORS
            if from_unit not in factors or to_unit not in factors:
                return "Error"
            cm_value = float(value) * factors[from_unit]
            return str(round(cm_value / factors[to_unit], 6))
        except (TypeError, ValueError):
            return "Error"

    @classmethod
    def metres_per_unit(
        cls, unit: Union[str, float], default: Optional[float] = None
    ) -> Optional[float]:
        """Meters in one *unit* (a :attr:`LENGTH_UNIT_FACTORS` key, any case, or
        the meters themselves, where a scene's unit is any length).

        The scale a record's DCC lengths travel beside (``unit_scale``), so a
        reader in meters -- glTF, a game engine -- multiplies them back.

        Parameters:
            unit (str | float): mm, cm, m, km, in, ft, yd or mi; or a number of meters.
            default (float, optional): What an unknown unit answers.

        Returns:
            float | None: Meters per *unit*, or *default*.

        Example:
            MathUtils.metres_per_unit("cm")  -> 0.01
        """
        if isinstance(unit, (int, float)):
            return float(unit)
        factor = cls.LENGTH_UNIT_FACTORS.get(str(unit).lower())
        return default if factor is None else factor / 100.0

    @classmethod
    def radians_per_unit(
        cls, unit: str, default: Optional[float] = None
    ) -> Optional[float]:
        """Radians in one *unit* (an :attr:`ANGLE_UNIT_RADIANS` key, any case):
        the one angle table each host's units read.

        Parameters:
            unit (str): rad, deg, min or sec.
            default (float, optional): What an unknown unit answers.

        Returns:
            float | None: Radians per *unit*, or *default*.

        Example:
            MathUtils.radians_per_unit("deg")  -> 0.017453...
        """
        factor = cls.ANGLE_UNIT_RADIANS.get(str(unit).lower())
        return default if factor is None else factor

    @staticmethod
    def calculate_uv_padding(
        map_size: int, normalize: bool = False, factor: int = 256
    ) -> float:
        """Texture gutter width for a given map size — one rule, every consumer.

        The gutter (bleed margin between UV islands, and between an island and the
        tile edge) has to scale with the map or it is either wasteful at high
        resolutions or too thin to survive mip-mapping at low ones. Tying it to a
        fixed fraction of the map does both.

        Parameters:
            map_size (int): Map size in pixels (width or height).
            normalize (bool): Return the padding as a fraction of the map instead
                of pixels.
            factor (int): Divisor setting the gutter. 256 (default) = 1/256 of the map.

        Returns:
            float: Padding in pixels, or normalized to 0-1 units when *normalize*.

        The normalized result is map-size-INVARIANT — ``(size / factor) / size`` is
        ``1 / factor`` for every size — which is what makes it safe to bake into a
        packer: the same call yields 4 px at 1024, 8 px at 2048, 16 px at 4096, and
        always the same fraction of the tile.

        Example:
            MathUtils.calculate_uv_padding(4096)                  -> 16.0
            MathUtils.calculate_uv_padding(4096, normalize=True)  -> 0.00390625
        """
        padding = map_size / factor
        return padding / map_size if normalize else padding

    @classmethod
    def uv_tile_margin(cls, map_size: int, factor: int = 256) -> float:
        """Normalized border a UV tile keeps clear — one rule, every consumer.

        Half the island gutter (:meth:`calculate_uv_padding`), because the
        border is shared: an island inset by half on each side of a tile
        seam still clears a full gutter from its neighbor across it. Like
        the normalized gutter it is map-size-invariant, so a layout built
        at one resolution stays correct at another.

        Parameters:
            map_size (int): Map size in pixels (width or height).
            factor (int): Divisor setting the gutter. 256 (default).

        Returns:
            float: The margin in normalized (0-1) tile units.

        Example:
            MathUtils.uv_tile_margin(4096)  -> 0.001953125
        """
        return cls.calculate_uv_padding(map_size, normalize=True, factor=factor) / 2

    @staticmethod
    def udim_to_tile(udim: int) -> Tuple[int, int]:
        """UDIM tile number to its (u, v) tile offset — one rule, every packer.

        The UDIM scheme is ``1001 + u + 10 * v`` with u spanning a 10-tile row
        (0-9) and v unbounded; the returned offsets are the tile's bottom-left
        corner in UV units, ready to anchor a pack box.

        Parameters:
            udim (int): UDIM tile number, e.g. 1001.

        Returns:
            tuple: ``(u, v)`` integer tile offsets.

        Example:
            MathUtils.udim_to_tile(1001)  -> (0, 0)
            MathUtils.udim_to_tile(1012)  -> (1, 1)
        """
        return (udim - 1001) % 10, (udim - 1001) // 10

    @staticmethod
    def majority_tile(bounds) -> Optional[Tuple[int, int]]:
        """The tile most of the given UV boxes occupy — one rule, every gatherer.

        Each box votes for the tile containing its bbox center; the most-voted
        tile wins, ties going to the first seen. This is what "the target tile"
        means for a gather with no explicit UDIM: the bulk of a layout defines
        where it lives, so only the strays travel.

        Parameters:
            bounds (iterable): ``(u_min, v_min, u_max, v_max)`` boxes.

        Returns:
            tuple: The winning ``(u, v)`` integer tile offsets, or None when
            *bounds* is empty.

        Example:
            MathUtils.majority_tile([(0.1, 0.1, 0.4, 0.4), (0.5, 0.2, 0.9, 0.6),
                                     (3.1, 2.1, 3.4, 2.4)])  -> (0, 0)
        """
        from collections import Counter

        votes = Counter(
            (
                math.floor((u_min + u_max) / 2.0),
                math.floor((v_min + v_max) / 2.0),
            )
            for u_min, v_min, u_max, v_max in bounds
        )
        return votes.most_common(1)[0][0] if votes else None

    @staticmethod
    def fit_into_tile(
        bounds: Tuple[float, float, float, float],
        tile: Tuple[int, int],
        margin: float = 0.0,
    ) -> Tuple[float, float]:
        """Relative offset that moves a UV bounding box inside a unit tile — one rule, every gatherer.

        Two passes per axis: unless the box already overlaps the tile's span
        on that axis, a whole-tile translation brings the box's center tile
        onto *tile* (preserving the box's sub-tile position, the cheap
        stand-in for a real repack); then a minimal clamp pulls any
        remaining overhang inside the margin-inset tile. A box straddling
        the target's border therefore gets the smallest pull-in rather than
        a full-tile shove. A box too big for the inset tile is centered on
        it instead, splitting the unavoidable overhang (best effort) —
        notably a box spanning the tile exactly does not move.

        Parameters:
            bounds (tuple): ``(u_min, v_min, u_max, v_max)`` of the box.
            tile (tuple): ``(u, v)`` integer tile offsets — the tile's
                bottom-left corner (see :meth:`udim_to_tile`).
            margin (float): Normalized border inset kept clear inside the
                tile (e.g. half the island gutter). Default 0.0.

        Returns:
            tuple: ``(du, dv)`` relative offset to apply to the box;
            ``(0.0, 0.0)`` when it already fits.

        Example:
            MathUtils.fit_into_tile((2.1, 0.2, 2.4, 0.5), (0, 0))  -> (-2.0, 0.0)
            MathUtils.fit_into_tile((0.9, 0.1, 1.2, 0.4), (0, 0))  -> (-0.2, 0.0)
        """
        u_min, v_min, u_max, v_max = bounds
        offsets = []
        for lo, hi, t in ((u_min, u_max, tile[0]), (v_min, v_max, tile[1])):
            if hi - lo > 1.0 - 2 * margin:
                # Too big to fit the inset tile — center it, so the unavoidable
                # overhang is split evenly. Anchoring an edge instead would push
                # a shell that already spans the tile exactly (the common
                # full-coverage layout) off the far border by the whole margin.
                offsets.append((t + 0.5) - (lo + hi) / 2.0)
                continue
            if hi > t and lo < t + 1.0:  # already overlaps — clamp minimally
                delta = 0.0
            else:
                delta = float(t) - math.floor((lo + hi) / 2.0)
            lo_lim, hi_lim = t + margin, t + 1.0 - margin
            overhang = (hi + delta) - hi_lim
            if overhang > 0:
                delta -= overhang
            shortfall = lo_lim - (lo + delta)
            if shortfall > 0:  # after the max-edge clamp, so the min edge wins
                delta += shortfall
            offsets.append(delta)
        return tuple(offsets)

    @staticmethod
    def next_clear_offset(
        bounds: Tuple[float, float, float, float],
        blockers,
        axis: int,
        direction: int,
        margin: float = 0.0,
        tolerance: float = 1e-9,
    ) -> Optional[float]:
        """Offset that parks a box in the next gap along an axis — one rule, every nudger.

        Walks a box past its neighbors instead of over a fixed grid: the
        landing spots considered are one *margin* short of each blocker's near
        edge and one *margin* past its far edge, and the nearest spot **strictly
        ahead whose landed box overlaps nothing** wins. Because each spot is
        validated for fit, a gap too small for the box is skipped rather than
        landed in, so repeated calls step cleanly from neighbor to neighbor.

        Blockers that do not overlap the box on the perpendicular axis are not
        in its lane and are ignored entirely — moving along *axis* never changes
        that overlap, so this is exactly a 2D overlap test.

        Parameters:
            bounds (tuple): ``(u_min, v_min, u_max, v_max)`` of the moving box.
            blockers (iterable): ``(u_min, v_min, u_max, v_max)`` boxes to
                avoid. The moving box must not be among them.
            axis (int): ``0`` = u / horizontal, ``1`` = v / vertical.
            direction (int): ``+1`` / ``-1``. Zero yields None.
            margin (float): Clearance left between the box and the blocker it
                parks against. Default 0.0.
            tolerance (float): Slack below which a candidate counts as "not
                actually ahead" — keeps a box already parked at the margin from
                returning a ~0 offset, which would read as a dead button.

        Returns:
            float: The relative offset to apply along *axis*, or None when no
            blocker lies ahead in the lane (the caller falls back to its own
            rule, e.g. a grid snap).

        Example:
            # A 0.2-tall box below two shells, the gap between them too small.
            MathUtils.next_clear_offset(
                (0.0, 0.1, 0.3, 0.3), [(0.0, 1.0, 0.3, 1.4), (0.0, 1.5, 0.3, 1.9)], 1, 1
            )  -> 0.7   # parks just under the lower shell
        """
        if not direction:
            return None

        lo, hi = (0, 2) if axis == 0 else (1, 3)
        perp_lo, perp_hi = (1, 3) if axis == 0 else (0, 2)
        box_lo, box_hi = bounds[lo], bounds[hi]
        span = box_hi - box_lo

        # Only same-lane blockers can ever be hit, so this one filter serves both
        # candidate generation and the fit test below.
        lane = [
            b
            for b in blockers
            if b[perp_hi] > bounds[perp_lo] and b[perp_lo] < bounds[perp_hi]
        ]
        if not lane:
            return None

        candidates = []
        for other in lane:
            for landed_lo in (other[lo] - margin - span, other[hi] + margin):
                offset = landed_lo - box_lo
                if direction > 0 and offset > tolerance:
                    candidates.append(offset)
                elif direction < 0 and offset < -tolerance:
                    candidates.append(offset)

        for offset in sorted(candidates, key=abs):
            landed_lo, landed_hi = box_lo + offset, box_hi + offset
            if all(
                b[hi] <= landed_lo + tolerance or b[lo] >= landed_hi - tolerance
                for b in lane
            ):
                return offset
        return None

    @staticmethod
    def max_axis_skew(axes, degenerate_length: float = 1e-9) -> float:
        """Worst pairwise misalignment of a matrix's axis vectors — one rule, every consumer.

        Measures how far a transform's axes are from mutually perpendicular:
        the maximum absolute cosine between any pair of the three axis vectors.
        0.0 means a fully orthogonal basis; anything above a caller's tolerance
        is shear. This is the condition the FBX format cannot represent (its
        "Non-orthogonal matrix support" warning), so both DCC engines' transform
        diagnostics share this measurement. Pure scale — uniform or not — keeps
        axes perpendicular and reads 0.0 here.

        Parameters:
            axes: Three axis vectors (any iterables of 3 floats) — the basis
                rows or columns of a transform matrix.
            degenerate_length (float): Axes shorter than this are treated as
                zero-scale; their direction is meaningless, so 0.0 is returned.

        Returns:
            float: Max abs cosine across the three axis pairs, in 0.0-1.0.

        Example:
            MathUtils.max_axis_skew([(1, 0, 0), (0, 2, 0), (0, 0, 0.5)])  -> 0.0
            MathUtils.max_axis_skew([(1, 0, 0), (0.5, 1, 0), (0, 0, 1)])  # sheared > 0
        """
        # Unrolled on purpose: this runs once per node per sampled frame in
        # the DCC shear scans (6000+ calls per scene-export pass), where the
        # generator-and-zip form cost 0.04 ms a call -- a quarter second of
        # pure Python per scan.
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = (tuple(axis) for axis in axes)
        la = math.sqrt(ax * ax + ay * ay + az * az)
        lb = math.sqrt(bx * bx + by * by + bz * bz)
        lc = math.sqrt(cx * cx + cy * cy + cz * cz)
        if la < degenerate_length or lb < degenerate_length or lc < degenerate_length:
            return 0.0
        return max(
            abs((ax * bx + ay * by + az * bz) / (la * lb)),
            abs((ax * cx + ay * cy + az * cz) / (la * lc)),
            abs((bx * cx + by * cy + bz * cz) / (lb * lc)),
        )

    @staticmethod
    def linear_sum_assignment(
        cost_matrix: Sequence[Sequence[float]],
        maximize: bool = False,
    ) -> Tuple[List[int], List[int]]:
        """Solve the linear sum assignment problem (Hungarian algorithm).

        Uses scipy.optimize.linear_sum_assignment when available (10-100x faster),
        otherwise falls back to a pure Python implementation.

        Parameters:
            cost_matrix: Rectangular or square cost matrix (rows x cols). Each entry
                is the cost of assigning row i to column j.
            maximize: If True, finds the assignment with maximum total score instead
                of minimum total cost.

        Returns:
            Tuple[List[int], List[int]]: (row_indices, col_indices) such that
                pairing row_indices[k] -> col_indices[k] yields the optimal assignment.
                The number of pairs is ``min(n_rows, n_cols)``.

        Example:
            cost = [[4, 1, 3],
                    [2, 0, 5],
                    [3, 2, 2]]
            rows, cols = MathUtils.linear_sum_assignment(cost)
        """
        return _MathClusteringInternal.linear_sum_assignment(cost_matrix, maximize)

    @staticmethod
    def fit_similarity(
        source: Sequence[Sequence[float]],
        target: Sequence[Sequence[float]],
    ) -> Optional[Tuple[float, List[List[float]], List[float], float]]:
        """The similarity transform taking paired *source* points onto *target*.

        ``target ~= scale * rotation @ source + translation`` in the least-squares
        sense (Umeyama, 1991), the rotation a proper one (no mirror). What maps
        one space onto another when the same points are known in both -- a
        file's vertices before and after an interchange that changed the axes
        and the units -- with no axis or unit convention written down.

        Parameters:
            source: N points (each 2D or 3D, all alike).
            target: The same N points in the other space.

        Returns:
            ``(scale, rotation rows, translation, residual)`` -- the residual the
            RMS distance from each mapped source point to its target, in the
            target's units -- or ``None`` when the pairs cannot fix the
            transform: fewer than three, unequal counts, or all on one line.
        """
        import numpy as np

        a = np.asarray(source, dtype=float)
        b = np.asarray(target, dtype=float)
        if a.ndim != 2 or a.shape != b.shape or a.shape[0] < 3:
            return None
        mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
        da, db = a - mean_a, b - mean_b
        spread = float((da**2).sum()) / len(a)
        if spread <= 1e-24:
            return None
        u, s, vt = np.linalg.svd(db.T @ da / len(a))
        # Collinear pairs leave a rotation free about their line.
        if a.shape[1] > 2 and s[1] <= 1e-9 * max(s[0], 1e-300):
            return None
        flip = np.eye(a.shape[1])
        if np.linalg.det(u) * np.linalg.det(vt) < 0:
            flip[-1, -1] = -1.0
        rotation = u @ flip @ vt
        scale = float(np.trace(np.diag(s) @ flip)) / spread
        translation = mean_b - scale * rotation @ mean_a
        mapped = scale * a @ rotation.T + translation
        residual = float(np.sqrt(((mapped - b) ** 2).sum(axis=1).mean()))
        return scale, rotation.tolist(), translation.tolist(), residual

    @staticmethod
    def kmeans_clustering(
        points: Sequence[Sequence[float]],
        k: int,
        max_iterations: int = 30,
        seed_indices: Optional[List[int]] = None,
    ) -> List[List[int]]:
        """
        Perform K-Means clustering on a set of points.

        Parameters:
            points: List of (x, y, z) tuples or list of lists.
            k: Number of clusters.
            max_iterations: Maximum number of iterations.
            seed_indices: Optional list of indices to use as initial centers.
                          If provided, the first k indices will be used as seeds.
                          If None, uses farthest-point sampling.

        Returns:
            List of lists, where each inner list contains the indices of points in that cluster.
        """
        return _MathClusteringInternal.kmeans_clustering(
            points, k, max_iterations, seed_indices
        )

    @staticmethod
    def kmeans_1d(
        values: Sequence[float],
        k: int = 3,
        max_iterations: int = 10,
    ) -> Tuple[List[float], List[List[float]]]:
        """
        Perform 1D K-Means clustering to find natural breakpoints in scalar data.

        Useful for separating "small", "medium", and "large" items based on size.
        Uses numpy for vectorized operations when available.

        Parameters:
            values: Sequence of scalar values to cluster.
            k: Number of clusters (default 3 for small/medium/large classification).
            max_iterations: Maximum iterations for convergence.

        Returns:
            Tuple of (centers, groups) where:
                - centers: List of cluster center values (sorted ascending).
                - groups: List of lists, each containing ALL input values belonging to that cluster.

        Example:
            centers, groups = kmeans_1d([1, 2, 3, 50, 55, 60], k=2)
            # centers ≈ [2.0, 55.0]
            # groups ≈ [[1, 2, 3], [50, 55, 60]]

            # Duplicates are preserved:
            centers, groups = kmeans_1d([1, 1, 1, 50, 50], k=2)
            # groups ≈ [[1, 1, 1], [50, 50]]
        """
        return _MathClusteringInternal.kmeans_1d(values, k, max_iterations)

    @classmethod
    def get_kmeans_threshold(
        cls,
        values: Sequence[float],
        k: int = 3,
    ) -> float:
        """
        Use K-Means to find an adaptive threshold separating "parts" from "bodies".

        For assembly classification (e.g., separating small lids from large containers),
        this finds the natural breakpoint between the smallest cluster(s) and the largest.

        Parameters:
            values: Sequence of size values (e.g., volumes, areas).
            k: Number of clusters to use (default 3 for small/medium/large).

        Returns:
            A threshold value such that items below it are "parts" and above are "bodies".
            Returns 0.0 if values is empty.

        Example:
            threshold = get_kmeans_threshold([0.8, 1.2, 2.1, 12.4, 15.0], k=3)
            # threshold ≈ 7.25 (midpoint between medium and large clusters)
        """
        return super().get_kmeans_threshold(values, k)

    @staticmethod
    def connected_components(count: int, groups) -> List[int]:
        """The connected components of *count* vertices that *groups* join.

        Each row of *groups* is a set of vertex indices joined to each other --
        an edge's two, a triangle's three (all rows one width; an ``(M, K)``
        array or nested sequences). Vectorized (numpy), so a dense mesh's
        shells come apart in a few passes.

        Parameters:
            count: The number of vertices (indices ``0 .. count - 1``).
            groups: The rows joining them.

        Returns:
            List[int]: One component index per vertex, the components numbered
                ``0 ..`` in the order of their lowest vertex; a vertex no row
                names is a component of its own.

        Example:
            MathUtils.connected_components(6, [[0, 1], [1, 2], [4, 5]])
            # [0, 0, 0, 1, 2, 2]
        """
        return _MathClusteringInternal.connected_components(count, groups)

    @staticmethod
    def strongly_connected(edges) -> List[List[Any]]:
        """The strongly connected components of the directed graph *edges* make.

        Tarjan's algorithm, iterative, so a deep graph cannot exhaust the
        stack. A component of more than one vertex is a cycle; a vertex alone
        is one only where an edge leads from it to itself.

        Parameters:
            edges: ``(source, target)`` pairs of hashable vertices.

        Returns:
            List[List]: Every component, each a list of its vertices; a
                component comes before every component it can be reached
                from (reverse topological order).

        Example:
            MathUtils.strongly_connected([("a", "b"), ("b", "a"), ("b", "c")])
            # [["c"], ["b", "a"]]
        """
        adjacency: Dict[Any, List[Any]] = {}
        for source, target in edges:
            adjacency.setdefault(source, []).append(target)
            adjacency.setdefault(target, [])
        index: Dict[Any, int] = {}
        low: Dict[Any, int] = {}
        on_stack: set = set()
        stack: List[Any] = []
        components: List[List[Any]] = []
        for root in adjacency:
            if root in index:
                continue
            index[root] = low[root] = len(index)
            stack.append(root)
            on_stack.add(root)
            work: List[Tuple[Any, int]] = [(root, 0)]  # an explicit call stack
            while work:
                node, position = work[-1]
                successors = adjacency[node]
                if position < len(successors):
                    work[-1] = (node, position + 1)
                    nxt = successors[position]
                    if nxt not in index:
                        index[nxt] = low[nxt] = len(index)
                        stack.append(nxt)
                        on_stack.add(nxt)
                        work.append((nxt, 0))
                    elif nxt in on_stack:
                        low[node] = min(low[node], index[nxt])
                    continue
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    component: List[Any] = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        component.append(member)
                        if member == node:
                            break
                    components.append(component)
        return components

    @staticmethod
    @CoreUtils.listify
    def move_decimal_point(num, places) -> Union[float, List[float]]:
        """Move the decimal place in a given number.

        Parameters:
            num (int/float): The number in which you are modifying.
            places (int): The number of decimal places to move.

        Returns:
            (float)

        Example:
            move_decimal_point(11.05, -2) #returns: 0.1105
        """
        from decimal import Decimal

        num_decimal = Decimal(str(num))  # Convert the input number to a Decimal object
        scaling_factor = (
            Decimal(10) ** places
        )  # Create a scaling factor as a Decimal object (exact for negative places)

        result = (
            num_decimal * scaling_factor
        )  # Perform the operation using Decimal objects
        return float(result)  # Convert the result back to a float

    @staticmethod
    def get_vector_from_two_points(
        a: List[float], b: List[float]
    ) -> Tuple[float, float, float]:
        """Get a directional vector from a given start and end point.

        Parameters:
            a (List[float]): A start point given as [x, y, z].
            b (List[float]): An end point given as [x, y, z].

        Returns:
            Tuple[float, float, float]: The directional vector from the start point to the end point.

        Example:
            get_vector_from_two_points([1, 2, 3], [1, 1, -1]) #returns: (0, -1, -4)
        """
        return (b[0] - a[0], b[1] - a[1], b[2] - a[2])

    @staticmethod
    @CoreUtils.listify
    def clamp(n=0.0, minimum=0.0, maximum=1.0) -> Union[float, List[float]]:
        """Clamps the value x between min and max.

        Parameters:
            n (float)(tuple): The numeric value to clamp.
            minimum (float): Clamp min value.
            maximum (float): Clamp max value.

        Returns:
            (float)

        Example:
            clamp(range(10), 3, 7) #returns: [3, 3, 3, 3, 4, 5, 6, 7, 7, 7]
        """
        return max(minimum, min(n, maximum))

    @staticmethod
    def clamp_range(
        start,
        end,
        clamp_start=None,
        clamp_end=None,
        validate=True,
    ):
        """Clamp a numeric range (start, end) to optional boundaries with validation.

        Parameters:
            start (float): Range start value.
            end (float): Range end value.
            clamp_start (float, optional): Optional minimum boundary for start.
            clamp_end (float, optional): Optional maximum boundary for end.
            validate (bool): If True, validates that start < end and returns None if invalid.
                           If False, no validation is performed (use with caution).

        Returns:
            tuple: Clamped (start, end) tuple, or None if validation fails.

        Example:
            clamp_range(5, 15) #returns: (5, 15)
            clamp_range(5, 15, clamp_start=10) #returns: (10, 15)
            clamp_range(5, 15, clamp_end=12) #returns: (5, 12)
            clamp_range(5, 15, clamp_start=10, clamp_end=12) #returns: (10, 12)
            clamp_range(15, 5, clamp_start=10, clamp_end=12) #returns: None (invalid: start >= end)
            clamp_range(5, 15, clamp_start=20) #returns: None (clamping makes it invalid)
            clamp_range(None, 15) #returns: None (None values not allowed)
        """
        if start is None or end is None:
            return None

        # Clamp start and end to their respective boundaries
        final_start = max(start, clamp_start) if clamp_start is not None else start
        final_end = min(end, clamp_end) if clamp_end is not None else end

        # Validate that start < end
        if validate and final_start >= final_end:
            return None

        return (final_start, final_end)

    @classmethod
    def normalize(cls, vector, amount=1):
        """Normalize a 2 or 3 dimensional vector.

        Parameters:
            vector (tuple): A two or three point vector. ie. (-0.03484, 0.0, -0.55195)
            amount (float): (1) Normalize standard. (value other than 0 or 1) Normalize using the given float value as desired length.

        Returns:
            (tuple)

        Example:
            normalize((2, 3, 4)) #returns: (0.3713906763541037, 0.5570860145311556, 0.7427813527082074)
            normalize((2, 3)) #returns: (0.5547001962252291, 0.8320502943378437)
            normalize((2, 3, 4), 2) #returns: (0.7427813527082074, 1.1141720290623112, 1.4855627054164149)
        """
        n = len(vector)  # determine 2 or 3d vector.
        length = cls.get_magnitude(vector)
        return tuple(vector[i] / length * amount for i in range(n))

    @staticmethod
    def get_magnitude(vector):
        """Get the magnatude (length) of a given vector.

        Parameters:
            vector (tuple): A two or three point vector. ie. (-0.03484, 0.0, -0.55195)

        Returns:
            (float)

        Example:
            get_magnitude((2, 3, 4)) #returns: 5.385164807134504
            get_magnitude((2, 3)) #returns: 3.605551275463989
        """
        from math import sqrt

        n = len(vector)  # determine 2 or 3d vector.
        return sqrt(sum(vector[i] * vector[i] for i in range(n)))

    @classmethod
    def dot_product(cls, v1, v2, normalize_input=False):
        """Returns the dot product of two 3D float arrays.  If $normalize_input
        is set then the vectors are normalized before the dot product is calculated.

        Parameters:
            v1 (tuple): The first 3 point vector.
            v2 (tuple): The second 3 point vector.
            normalize_input (int): Normalize v1, v2 before calculating the point float list.

        Returns:
            (float) Dot product of the two vectors.

        Example:
            dot_product((1, 2, 3), (1, 1, -1)) #returns: 0
            dot_product((1, 2), (1, 1)) #returns: 3
        """
        if normalize_input:  # normalize the input vectors
            v1 = cls.normalize(v1)
            v2 = cls.normalize(v2)

        return sum((a * b) for a, b in zip(v1, v2))  # the dot product

    @classmethod
    def cross_product(cls, a, b, c=None, normalize=0):
        """Get the cross product of two vectors, using two 3d vectors, or 3 points.

        Parameters:
            a (tuple): A point represented as x,y,z or a 3 point vector.
            b (tuple): A point represented as x,y,z or a 3 point vector.
            c (tuple): A point represented as x,y,z (used only when working with 3 point values instead of 2 vectors).
            normalize (float): (0) Do not normalize. (1) Normalize standard. (value other than 0 or 1) Normalize using the given float value as desired length.

        Returns:
            (tuple)

        Example:
            cross_product((1, 2, 3), (1, 1, -1)) #returns: (-5, 4, -1),
            cross_product((3, 1, 1), (1, 4, 2), (1, 3, 4)) #returns: (7, 4, 2),
            cross_product((1, 2, 3), (1, 1, -1), None, 1) #returns: (-0.7715167498104595, 0.6172133998483676, -0.1543033499620919)
        """
        if c is not None:  # convert points to vectors and unpack.
            a = cls.get_vector_from_two_points(a, b)
            b = cls.get_vector_from_two_points(b, c)

        ax, ay, az = a
        bx, by, bz = b

        result = ((ay * bz) - (az * by), (az * bx) - (ax * bz), (ax * by) - (ay * bx))

        # Parallel by the angle, not the size: two tiny edges have a normal too, and what
        # rounding leaves of two long parallel ones is none (it returns as it is).
        if normalize and cls.get_magnitude(result) > 1e-9 * cls.get_magnitude(a) * cls.get_magnitude(b):
            result = cls.normalize(result, normalize)

        return result

    @staticmethod
    def matrix_product(
        a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]
    ) -> List[List[float]]:
        """The product of two matrices held as nested rows, of any size that meets.

        Parameters:
            a: The left matrix, a sequence of rows.
            b: The right matrix, as many rows as *a* has columns.

        Returns:
            Its rows: each row of *a* by each column of *b*. For column vectors *b*
            applies first, for row vectors *a* does.

        Raises:
            ValueError: A row of *a* is not as long as *b* has rows.

        Example:
            matrix_product([[1, 2], [3, 4]], [[0, 1], [1, 0]]) #returns: [[2, 1], [4, 3]]
        """
        if any(len(row) != len(b) for row in a):
            raise ValueError(f"a matrix of {len(b)} rows takes one of {len(b)} columns on its left")
        columns = list(zip(*b))
        return [[sum(map(mul, row, column)) for column in columns] for row in a]

    @staticmethod
    def flat_matrix_product(a: Sequence[float], b: Sequence[float]) -> List[float]:
        """The product of two 4 x 4 matrices, each 16 numbers, a row after another.

        Written out, as a scene multiplies thousands: each term is added in turn, so its last
        digit is the same on every Python (:meth:`matrix_product`'s ``sum`` rounds floats
        another way from 3.12 on).

        Parameters:
            a: The left matrix; for points as rows (Maya's layout) it applies first.
            b: The right matrix.

        Returns:
            The 16 numbers of ``a b``. Two matrices held column after column give theirs with
            the arguments the other way round.

        Raises:
            ValueError: One of them is not 16 numbers.
        """
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15 = a
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = b
        return [
            a0 * b0 + a1 * b4 + a2 * b8 + a3 * b12, a0 * b1 + a1 * b5 + a2 * b9 + a3 * b13,
            a0 * b2 + a1 * b6 + a2 * b10 + a3 * b14, a0 * b3 + a1 * b7 + a2 * b11 + a3 * b15,
            a4 * b0 + a5 * b4 + a6 * b8 + a7 * b12, a4 * b1 + a5 * b5 + a6 * b9 + a7 * b13,
            a4 * b2 + a5 * b6 + a6 * b10 + a7 * b14, a4 * b3 + a5 * b7 + a6 * b11 + a7 * b15,
            a8 * b0 + a9 * b4 + a10 * b8 + a11 * b12, a8 * b1 + a9 * b5 + a10 * b9 + a11 * b13,
            a8 * b2 + a9 * b6 + a10 * b10 + a11 * b14, a8 * b3 + a9 * b7 + a10 * b11 + a11 * b15,
            a12 * b0 + a13 * b4 + a14 * b8 + a15 * b12, a12 * b1 + a13 * b5 + a14 * b9 + a15 * b13,
            a12 * b2 + a13 * b6 + a14 * b10 + a15 * b14, a12 * b3 + a13 * b7 + a14 * b11 + a15 * b15,
        ]  # fmt: skip

    @staticmethod
    def flat_matrix_inverse(m: Sequence[float]) -> List[float]:
        """The inverse of a 4 x 4 matrix of 16 numbers (:meth:`flat_matrix_product`'s layout).

        A place (any move, turn, scale and shear, its translation the last four numbers) is
        written out; any other is eliminated row by row.

        Parameters:
            m: The matrix, a row or a column after another.

        Returns:
            The 16 numbers of its inverse, laid out as *m* is.

        Raises:
            ValueError: *m* is not 16 numbers.
            ZeroDivisionError: *m* has no inverse: a scale of zero, or rows that lie in one
                plane but for what rounding leaves. However small a scale is, it has one.

        Example:
            flat_matrix_inverse([2,0,0,0, 0,2,0,0, 0,0,2,0, 4,6,8,1])[12:] #returns: [-2.0, -3.0, -4.0, 1.0]
        """
        a, b, c, a3, d, e, f, d3, g, h, i, g3, x, y, z, w = m
        if not (a3 or d3 or g3) and w == 1.0:
            p, q, r = e * i - f * h, f * g - d * i, d * h - e * g
            size = a * p + b * q + c * r
            # Its volume against the most its rows could span: under 1e-15 of that is rounding.
            if size * size > 1e-30 * (a * a + b * b + c * c) * (d * d + e * e + f * f) * (g * g + h * h + i * i):
                p, q, r = p / size, q / size, r / size
                s, t, u = (c * h - b * i) / size, (a * i - c * g) / size, (b * g - a * h) / size
                v, w, o = (b * f - c * e) / size, (c * d - a * f) / size, (a * e - b * d) / size
                return [
                    p, s, v, 0.0, q, t, w, 0.0, r, u, o, 0.0,
                    -(x * p + y * q + z * r), -(x * s + y * t + z * u), -(x * v + y * w + z * o), 1.0,
                ]  # fmt: skip
        rows = [[*m[r * 4 : r * 4 + 4], *(1.0 if c == r else 0.0 for c in range(4))] for r in range(4)]
        least = [1e-15 * max(map(abs, row[:4])) for row in rows]  # what rounding leaves of each
        for c in range(4):
            pivot = max(range(c, 4), key=lambda r: abs(rows[r][c]))
            if abs(rows[pivot][c]) <= least[pivot]:
                raise ZeroDivisionError("the matrix has no inverse")
            rows[c], rows[pivot], least[c], least[pivot] = rows[pivot], rows[c], least[pivot], least[c]
            d = rows[c][c]
            rows[c] = [v / d for v in rows[c]]
            for r in range(4):
                if r != c and rows[r][c]:
                    f = rows[r][c]
                    rows[r] = [a - f * b for a, b in zip(rows[r], rows[c])]
        return [v for row in rows for v in row[4:]]

    @classmethod
    def move_point_relative(cls, p, d, v=None):
        """Move a point relative to it's current position.

        Parameters:
            p (tuple): A points x, y, z values.
            d (tuple)(float): The distance to move. Use a float value when moving along a vector,
                                    and a point value to move in a given distance.
            v (tuple): Optional: A vectors x, y, z values can be given to move the point along that vector.

        Returns:
            (tuple) point.

        Example:
            move_point_relative((0, 5, 0), (0, 5, 0)) #returns: (0, 10, 0)
            move_point_relative((0, 5, 0), 5, (0, 1, 0)) #returns: (0, 10, 0)
        """
        x, y, z = p

        if v is not None:  # move along a vector if one is given.
            assert isinstance(d, (float, int)), (
                "# Error: {}\n  The distance parameter requires an integer or float value when moving along a vector.\n  {} {} given. #".format(
                    __file__, type(d), d
                )
            )
            dx, dy, dz = cls.normalize(v, d)
        else:
            assert isinstance(d, (list, tuple, set)), (
                "# Error: {}\n  The distance parameter requires an list, tuple, set value when not moving along a vector.\n  {} {} given. #".format(
                    __file__, type(d), d
                )
            )
            dx, dy, dz = d

        result = (x + dx, y + dy, z + dz)

        return result

    @classmethod
    def move_point_relative_along_vector(cls, a, b, vect, dist, toward=True):
        """Move a point (a) along a given vector toward or away from a given point (b).

        Parameters:
            a (tuple): The point to move given as (x,y,z).
            b (tuple): The point to move toward.
            vect (tuple): A vector to move the point along.
            dist (float): The linear amount to move the point.
            toward (bool): Move the point toward or away from.

        Returns:
            (tuple) point.

        Example: move_point_relative_along_vector((0, 0, 0), (0, 10, 0), (0, 1, 0), 5) #returns: (0.0, 5.0, 0.0)
        Example: move_point_relative_along_vector((0, 0, 0), (0, 10, 0), (0, 1, 0), 5, False) #returns: (0.0, -15.0, 0.0)
        """
        lowest = None
        for i in [
            dist,
            -dist,
        ]:  # move in pos and neg direction, and determine which is moving closer to the reference point.
            p = cls.move_point_relative(a, i, vect)
            d = cls.distance_between_points(p, b)
            if lowest is None or (d < lowest if toward else d > lowest):
                result, lowest = (p, d)

        return result

    @staticmethod
    def distance_between_points(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
        """Calculates the Euclidean distance between two points in N-dimensional space.

        Parameters:
            a (Tuple[float, ...]): Coordinates of the first point, can be of any dimension.
            b (Tuple[float, ...]): Coordinates of the second point, must have the same dimension as `a`.

        Returns:
            float: The Euclidean distance between the two points.
        """
        import math

        # Utilize zip to pair corresponding coordinates and compute their squared differences
        squared_diffs = ((p1 - p2) ** 2 for p1, p2 in zip(a, b))

        # Sum the squared differences and take the square root to get the distance
        return math.sqrt(sum(squared_diffs))

    @staticmethod
    def sample_triangles(points, triangles, count: int, seed: int = 0, faces: bool = False):
        """Points spread evenly over a triangle mesh's surface: each triangle
        drawn in proportion to its area, each point uniform within it. A
        measure taken from them weighs a region by its area, where one taken
        from the vertices weighs it by how finely it is cut.

        Parameters:
            points: The vertices, a row each (x, y, z; further values ignored).
            triangles: Vertex indices, three a triangle (flat, or a row each).
            count: How many points.
            seed: The draw's seed: the same mesh gives the same points.
            faces: Also return the triangle each point lies on (a caller
                that sorts the points by part).

        Returns:
            ``(count, 3)`` floats; no rows for a mesh with no area, or with
            one that is not a finite number (a vertex blown up). With
            *faces*, ``(points, triangle indices)``.

        Example:
            sample_triangles([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2], 100)
        """
        import numpy as np

        none = (np.empty((0, 3)), np.empty(0, dtype=np.int64)) if faces else np.empty((0, 3))
        corners = np.asarray(points, dtype=float).reshape(len(points), -1)[:, :3]
        corners = corners[np.asarray(triangles, dtype=np.int64).reshape(-1, 3)]
        if count <= 0 or not len(corners):
            return none
        with np.errstate(over="ignore", invalid="ignore"):
            area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
            total = area.sum()
        if not (np.isfinite(total) and total > 0.0):
            return none
        draw = np.random.default_rng(seed)
        drawn = draw.choice(len(area), size=int(count), p=area / total)
        root, across = np.sqrt(draw.random(int(count))), draw.random(int(count))
        weights = np.stack([1.0 - root, root * (1.0 - across), root * across], axis=1)
        spread = (corners[drawn] * weights[:, :, None]).sum(axis=1)
        return (spread, drawn) if faces else spread

    @staticmethod
    def nearest_triangles(points, vertices, triangles, chunk: Optional[int] = None, spots: bool = False):
        """How far each of *points* is from a triangle mesh's surface, and the
        triangle it is nearest: every point against every triangle. Exact,
        and as slow as the two counts multiplied: a dense mesh is
        ``TriangleTree``'s, or a host's own search's (a BVH, an
        intersector), and this is what they are held to.

        Parameters:
            points: The points, a row each (x, y, z; further values ignored).
            vertices: The mesh's vertices, a row each.
            triangles: Vertex indices, three a triangle (flat, or a row each).
            chunk: Points measured in one pass; sized to the mesh when
                ``None`` (memory, not the answer).
            spots: Give where on the surface each is nearest to too.

        Returns:
            ``(distances, triangle indices)``, one each a point: ``inf`` and
            ``-1`` where the mesh has no triangle. With *spots*, a row each of
            those places after them (``nan`` where there is none).

        Example:
            nearest_triangles([(0.2, 0.2, 3)], [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [0, 1, 2])
            # (array([3.]), array([0]))
        """
        import numpy as np

        count = len(points)
        distances, nearest = np.full(count, np.inf), np.full(count, -1, dtype=np.int64)
        places = np.full((count, 3), np.nan)
        rows = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        if not count or not len(rows):
            return (distances, nearest, places) if spots else (distances, nearest)
        query = np.asarray(points, dtype=float).reshape(count, -1)[:, :3]
        corners = np.asarray(vertices, dtype=float).reshape(len(vertices), -1)[:, :3][rows]
        a, b, c = corners[None, :, 0], corners[None, :, 1], corners[None, :, 2]
        step = int(chunk) if chunk else max(1, 2_000_000 // len(rows))
        for start in range(0, count, step):
            p = query[start : start + step, None, :]
            weights = _MathClusteringInternal._triangle_weights(p, a, b, c)
            spot = a * weights[..., 0:1] + b * weights[..., 1:2] + c * weights[..., 2:3]
            reach = np.linalg.norm(spot - p, axis=-1)
            best = reach.argmin(axis=1)
            distances[start : start + step] = reach[np.arange(len(best)), best]
            nearest[start : start + step] = best
            places[start : start + step] = spot[np.arange(len(best)), best]
        return (distances, nearest, places) if spots else (distances, nearest)

    @staticmethod
    def get_center_of_two_points(
        a: List[float], b: List[float]
    ) -> Tuple[float, float, float]:
        """Get the point in the middle of two given points.

        Parameters:
            a (List[float]): A point given as [x, y, z].
            b (List[float]): A point given as [x, y, z].

        Returns:
            Tuple[float, float, float]: The center point between the two input points.

        Example:
            get_center_of_two_points([0, 10, 0], [0, 5, 0]) #returns: (0.0, 7.5, 0.0)
        """
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)

    @classmethod
    def get_angle_from_two_vectors(cls, v1, v2, degree=False):
        """Get an angle from two given vectors.

        Parameters:
            v1 (tuple): A vectors xyz values as a tuple.
            v2 (tuple): A vectors xyz values as a tuple.
            degree (bool): Convert the radian result to degrees.

        Returns:
            (float)

        Example:
            get_angle_from_two_vectors((1, 2, 3), (1, 1, -1)) #returns: 1.5707963267948966,
            get_angle_from_two_vectors((1, 2, 3), (1, 1, -1), True) #returns: 90
        """
        from math import acos, degrees

        def length(v):
            return (cls.dot_product(v, v)) ** 0.5

        cosine = cls.dot_product(v1, v2) / (length(v1) * length(v2))
        # Clamp to acos's valid domain; float rounding can push identical/parallel
        # vectors just past +-1 (e.g. 1.0000000000000002) -> math domain error.
        result = acos(max(-1.0, min(1.0, cosine)))

        if degree:
            result = round(degrees(result), 2)
        return result

    @staticmethod
    def get_angle_from_three_points(a, b, c, degree=False):
        """Get the opposing angle from 3 given points.

        Parameters:
            a (tuple): A point given as (x,y,z).
            b (tuple): A point given as (x,y,z).
            c (tuple): A point given as (x,y,z).
            degree (bool): Convert the radian result to degrees.

        Returns:
            (float)

        Example:
            get_angle_from_three_points((1, 1, 1), (-1, 2, 3), (1, 4, -3)) #returns: 0.7904487543360762,
            get_angle_from_three_points((1, 1, 1), (-1, 2, 3), (1, 4, -3), True) #returns: 45.29
        """
        from math import sqrt, acos, degrees

        ba = [aa - bb for aa, bb in zip(a, b)]  # create vectors from points
        bc = [cc - bb for cc, bb in zip(c, b)]

        nba = sqrt(sum((x**2.0 for x in ba)))  # normalize vector
        ba = [x / nba for x in ba]

        nbc = sqrt(sum((x**2.0 for x in bc)))
        bc = [x / nbc for x in bc]

        scalar = sum(
            (aa * bb for aa, bb in zip(ba, bc))
        )  # get scalar from normalized vectors
        scalar = max(
            -1.0, min(1.0, scalar)
        )  # guard float rounding past +-1 (collinear)

        angle = acos(scalar)  # get the angle in radian

        if degree:
            angle = round(degrees(angle), 2)
        return angle

    @staticmethod
    def get_two_sides_of_asa_triangle(a1, a2, s, unit="degrees"):
        """Get the length of two sides of a triangle, given two angles, and the length of the side in-between.

        Parameters:
            a1 (float): Angle in radians or degrees. (unit flag must be set if value given in radians)
            a2 (float): Angle in radians or degrees. (unit flag must be set if value given in radians)
            s (float): The distance of the side between the two given angles.
            unit (str): Specify whether the angle values are given in degrees or radians. (valid: 'radians', 'degrees')(default: degrees)

        Returns:
            (tuple)

        Raises:
            ValueError: If the two angles sum to >= 180° — no triangle exists
                (the two side rays are parallel or diverge).

        Example:
            get_two_sides_of_asa_triangle(60, 60, 100) #returns: (100.0, 100.0)
        """
        from math import sin, radians, degrees, pi

        if unit == "degrees":
            a1, a2 = radians(a1), radians(a2)

        a3 = pi - a1 - a2

        if a3 <= 0 or abs(sin(a3)) < 1e-9:
            raise ValueError(
                "Degenerate ASA triangle: the two angles sum to "
                f"{degrees(a1 + a2):.4f}° — the side rays never meet."
            )

        result = ((s / sin(a3)) * sin(a1), (s / sin(a3)) * sin(a2))

        return result

    @classmethod
    def xyz_rotation(cls, theta, axis, degree=False):
        """Get the rotation about the X,Y,Z axes given an angle for rotation
        (in radians) and an axis about which to do the rotation.

        Parameters:
            theta (float):The angular position of a vector in radians.
            axis (tuple): The rotation axis given as float values (x,y,z).
            degree (bool): Convert the radian result to degrees.

        Returns:
            (tuple) 3 point rotation.

        Example:
            xyz_rotation(2, (0, 1, 0)) #returns: (3.589792907376932e-09, 1.9999999964102069, 3.589792907376932e-09)
            xyz_rotation(2, (0, 1, 0), True) #returns: (0.0, 114.59, 0.0)
        """
        from math import cos, sin, sqrt, atan2, degrees, pi

        # set up the xyzw quaternion values
        theta *= 0.5
        w = cos(theta)
        factor = sin(theta)
        axisLen2 = cls.dot_product(axis, axis, 0)

        if axisLen2 != 1.0 and axisLen2 != 0.0:
            factor /= sqrt(axisLen2)
        x, y, z = factor * axis[0], factor * axis[1], factor * axis[2]

        # setup rotation in a matrix
        ww, xx, yy, zz = w * w, x * x, y * y, z * z
        s = 2.0 / (ww + xx + yy + zz)
        xy, xz, yz, wx, wy, wz = x * y, x * z, y * z, w * x, w * y, w * z
        matrix = [
            1.0 - s * (yy + zz),
            s * (xy + wz),
            s * (xz - wy),
            None,
            None,
            1.0 - s * (xx + zz),
            s * (yz + wx),
            None,
            None,
            s * (yz - wx),
            1.0 - s * (xx + yy),
        ]

        # get x,y,z values for rotation
        cosB = sqrt(matrix[0] * matrix[0] + matrix[1] * matrix[1])
        if cosB > 1.0e-10:
            a, b, c = solution1 = [
                atan2(matrix[6], matrix[10]),
                atan2(-matrix[2], cosB),
                atan2(matrix[1], matrix[0]),
            ]

            solution2 = [
                a + (pi if a < pi else -pi),
                (pi if b > -pi else -pi) - b,
                c + (pi if c < pi else -pi),
            ]

            if sum([abs(solution2[0]), abs(solution2[1]), abs(solution2[2])]) < sum(
                [abs(solution1[0]), abs(solution1[1]), abs(solution1[2])]
            ):
                rotation = solution2
            else:
                rotation = solution1

        else:
            rotation = [atan2(-matrix[9], matrix[5]), atan2(-matrix[2], cosB), 0.0]

        if degree:
            rotation = [round(degrees(r), 2) for r in rotation]
        return tuple(rotation)

    @staticmethod
    def lerp(start, end, t: float):
        """Linear interpolation between two values or two equal-length points.

        Scalars interpolate to a scalar; equal-length point/vector sequences
        interpolate component-wise to a tuple.

        Parameters:
            start: Start value (scalar) or point/vector (sequence).
            end: End value/point, matching ``start``.
            t (float): Interpolation factor (0.0 to 1.0).

        Returns:
            float | tuple: Interpolated value, or component-wise tuple for
            sequence inputs.
        """
        if isinstance(start, (list, tuple)):
            return tuple(a + t * (b - a) for a, b in zip(start, end))
        return start + t * (end - start)

    @classmethod
    def safe_normalize(cls, vector, fallback, amount: float = 1):
        """:meth:`normalize`, returning ``fallback`` for a ~zero-length vector.

        Guards the degenerate (coincident / zero) case so callers don't have to
        repeat the magnitude check before normalizing.
        """
        return (
            cls.normalize(vector, amount)
            if cls.get_magnitude(vector) > 1e-9
            else fallback
        )

    @staticmethod
    def smoothstep(x, edge0: float = 0.0, edge1: float = 1.0):
        """Canonical clamped Hermite smoothstep (``3t² − 2t³``).

        Eases ``x`` within ``[edge0, edge1]`` to a smooth ``0``..``1`` with zero
        slope at both ends; ``x`` outside the range clamps to ``0``/``1`` (so a
        raw ratio is safe to pass). Distinct from
        :meth:`ProgressionCurves.smooth_step`, which applies a weight exponent
        and does not clamp. An array ``x`` (numpy, or a sequence) is eased
        element-wise and returns an array.

        Parameters:
            x (float | array-like): Input value(s).
            edge0 (float): Lower edge (maps to 0).
            edge1 (float): Upper edge (maps to 1).

        Returns:
            float | numpy.ndarray: Smoothed value(s) in ``0``..``1``.
        """
        if not isinstance(x, (int, float)):
            import numpy as np

            x = np.asarray(x, dtype=float)
            if edge0 == edge1:
                return np.where(x < edge0, 0.0, 1.0)
            t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)
        if edge0 == edge1:
            return 0.0 if x < edge0 else 1.0
        t = (x - edge0) / (edge1 - edge0)
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        return t * t * (3.0 - 2.0 * t)

    @staticmethod
    def resolve_falloff_profile(
        profile: Union[str, Callable],
    ) -> Callable[[float], float]:
        """Resolve a falloff profile to a callable ``f(t) -> w`` over t in [0, 1].

        Parameters:
            profile (str/callable): A callable is passed through unchanged.
                "smoothstep" maps to :meth:`smoothstep` (clamped Hermite); any
                name in ``ProgressionCurves.CALCULATION_MODES`` (e.g. "linear",
                "ease_in_out", "sine") maps to that curve function.

        Returns:
            (callable) The profile function.
        """
        # Deferred: progression.py imports MathUtils, so a module-level import
        # here would be circular.
        from pythontk.math_utils.progression import ProgressionCurves

        if callable(profile):
            return profile
        if isinstance(profile, str):
            name = profile.lower()
            if name == "smoothstep":
                return MathUtils.smoothstep
            if name in ProgressionCurves.CALCULATION_MODES:
                fn = getattr(ProgressionCurves, name)
                return lambda t: fn(t)
        valid = ["smoothstep"] + list(ProgressionCurves.CALCULATION_MODES)
        raise ValueError(
            f"Invalid falloff profile: {profile!r}. "
            f"Expected a callable or one of {valid}."
        )

    @staticmethod
    def bspline_clamped_knots(stations: List[float], degree: int) -> List[float]:
        """Clamped knot vector over *stations* via knot averaging (de Boor).

        Interior knots average consecutive stations so each control point's
        basis function peaks near its own station; the ``degree + 1`` end
        multiplicities pin the ends (basis exactly 1 at the end stations).

        Parameters:
            stations (list): Strictly increasing parameter values, one per
                control point.
            degree (int): B-spline degree (>= 1, <= len(stations) - 1).

        Returns:
            (list) The clamped knot vector, length ``len(stations) + degree + 1``.
        """
        n = len(stations)
        interior = [
            sum(stations[j : j + degree]) / degree for j in range(1, n - degree)
        ]
        return [stations[0]] * (degree + 1) + interior + [stations[-1]] * (degree + 1)

    @staticmethod
    def bspline_basis(
        knots: List[float], span: int, degree: int, s: float
    ) -> List[float]:
        """The non-zero B-spline basis values ``N[span - degree .. span]`` at
        *s* (Cox-de Boor recurrence, The NURBS Book A2.2).

        Parameters:
            knots (list): Knot vector (e.g. from :meth:`bspline_clamped_knots`).
            span (int): Knot span index containing *s*.
            degree (int): B-spline degree.
            s (float): Parameter value.

        Returns:
            (list) ``degree + 1`` basis values; they sum to 1 everywhere
            inside the domain.
        """
        N = [1.0] + [0.0] * degree
        left = [0.0] * (degree + 1)
        right = [0.0] * (degree + 1)
        for j in range(1, degree + 1):
            left[j] = s - knots[span + 1 - j]
            right[j] = knots[span + j] - s
            saved = 0.0
            for r in range(j):
                temp = N[r] / (right[r + 1] + left[j - r])
                N[r] = saved + right[r + 1] * temp
                saved = left[j - r] * temp
            N[j] = saved
        return N

    @staticmethod
    def ricker(x: float) -> float:
        """Ricker (Mexican-hat) wavelet — a unit ridge flanked by two balanced
        troughs (the negated 2nd derivative of a gaussian).

        It integrates to zero, so as a bump/crease/fold cross-section it
        displaces *out* at the crest and *in* to either side — mean-preserving,
        rather than one-sided. Peak is ``1`` at ``x == 0``; zero crossings at
        ``x == ±1``.

        Parameters:
            x (float): Distance from the crest, in half-width units.

        Returns:
            float: Wavelet value.
        """
        xx = x * x
        return (1.0 - xx) * math.exp(-0.5 * xx)

    @staticmethod
    def catenary(t: float, tension: float) -> float:
        """Normalized catenary (``cosh``) profile across a span.

        Returns ``1`` at the span center (``t == 0``) and ``0`` at the supports
        (``|t| == 1``) — the true curve a chain/cable/cloth assumes hung between
        two points. ``tension`` is the shape parameter: ``→0`` degenerates to a
        parabola, larger values give the deeper, more V-shaped sag of a slack,
        heavy line. The peak is always ``1`` so absolute depth is controlled by
        the caller.

        Parameters:
            t (float): Centered span coordinate (``-1``..``1``; ``0`` = center).
            tension (float): Catenary shape parameter (clamped to ``0``..``50``).

        Returns:
            float: Profile value in ``0``..``1``.
        """
        t = -1.0 if t < -1.0 else (1.0 if t > 1.0 else t)
        tension = 0.0 if tension < 0.0 else (50.0 if tension > 50.0 else tension)
        if tension <= 1e-6:
            return 1.0 - t * t  # parabolic limit
        ct = math.cosh(tension)
        return (ct - math.cosh(tension * t)) / (ct - 1.0)

    @classmethod
    def catenary_sag(
        cls,
        t: float,
        tension: float,
        round_amount: float = 0.0,
        gather: float = 0.0,
    ) -> float:
        """Catenary sag profile, optionally rounded / gathered at the supports.

        A pure catenary meets each support with a non-zero slope, so adjacent
        spans form a sharp cusp there. Blending toward ``sin²(πs)`` (zero slope
        at both ends) rounds that cusp into a smooth dome. The center peak stays
        ``1`` either way.

        ``gather`` adds an orthogonal *push-pull* lobe at each support — the
        ``ring²·(2.4 − 3.4·ring)`` shape (``ring = cos²(πs)``): the profile
        lifts **above** the baseline right at the support (a gathered-header
        pucker rising above the rail — the *push*) and **dips** just inside it
        as the slack falls off (the *pull*), easing back to ``0`` by mid-span so
        the center sag is untouched. Independent of ``round_amount``.

        Parameters:
            t (float): Centered span coordinate (``-1``..``1``; ``0`` = center).
            tension (float): Catenary shape parameter (see :meth:`catenary`).
            round_amount (float): ``0``..``1`` blend — ``0`` keeps the crisp
                catenary, ``1`` is fully rounded.
            gather (float): ``≥0`` push-pull overshoot at the supports (``0`` =
                none). At ``1`` the support lifts a full sag-unit above the
                baseline with a ``~0.18`` sag dip just inside.

        Returns:
            float: Profile value (``0``..``1`` for ``gather == 0``; dips below
                ``0`` near the supports when ``gather > 0``).
        """
        cat = cls.catenary(t, tension)
        if round_amount > 0.0:
            s = (t + 1.0) * 0.5  # back to 0..1 within the span
            rounded = math.sin(math.pi * s) ** 2
            cat += (rounded - cat) * min(1.0, round_amount)
        if gather > 0.0:
            ring = math.cos(math.pi * (t + 1.0) * 0.5) ** 2  # 1 at supports, 0 center
            cat += gather * ring * ring * (2.4 - 3.4 * ring)
        return cat

    @staticmethod
    def evaluate_sampled_progress(
        time_value: float,
        sample_times: Sequence[float],
        progress: Sequence[float],
        tolerance: float = 1e-6,
    ) -> float:
        """Interpolate normalized progress from sampled time/progress pairs.

        Parameters:
            time_value (float): The time at which to evaluate progress.
            sample_times (Sequence[float]): Monotonically increasing sample times.
            progress (Sequence[float]): Normalized progress values mapped to sample times.
            tolerance (float): Comparison tolerance for matching sample times exactly.

        Returns:
            float: The interpolated progress value.
        """
        if not sample_times or not progress:
            return 0.0

        limit = min(len(sample_times), len(progress))
        if limit == 0:
            return 0.0

        if time_value <= sample_times[0]:
            return float(progress[0])
        if time_value >= sample_times[limit - 1]:
            return float(progress[limit - 1])

        index = bisect_left(sample_times, time_value, 0, limit)

        if index < limit and math.isclose(
            sample_times[index], time_value, abs_tol=tolerance
        ):
            return float(progress[index])

        prev_index = max(0, index - 1)
        next_index = min(limit - 1, index)

        t0 = sample_times[prev_index]
        t1 = sample_times[next_index]
        p0 = progress[prev_index]
        p1 = progress[next_index]

        if math.isclose(t1, t0, abs_tol=tolerance):
            return float(p1)

        ratio = (time_value - t0) / (t1 - t0)
        return float(p0 + (p1 - p0) * ratio)

    @staticmethod
    def generate_geometric_sequence(
        base_value: int, terms: int, common_ratio: float = 2.0
    ) -> List[int]:
        """Generate a geometric sequence.

        Parameters:
            base_value (int): The initial value of the sequence.
            terms (int): The number of terms in the sequence.
            common_ratio (float, optional): The common ratio of the geometric sequence. Defaults to 2.0.

        Returns:
            List[int]: A list of values in the geometric sequence.

        Example:
            >>> generate_geometric_sequence(2, 5)
            [2, 4, 8, 16, 32]

            >>> generate_geometric_sequence(3, 4, 3.0)
            [3, 9, 27, 81]

        A geometric sequence is a sequence of numbers where each term after the first is
        found by multiplying the previous term by a fixed, non-zero number called the
        common ratio. In this function, the base value is the starting number of the
        sequence, the terms parameter specifies the number of elements in the sequence,
        and the common ratio is the fixed multiplier.
        """
        sequence = [base_value * common_ratio ** (n - 1) for n in range(1, terms + 1)]
        return [int(round(value)) for value in sequence]

    @staticmethod
    def remap(
        value: Union[float, List[Any], Tuple[Any, ...], "np.ndarray"],
        old_range: Tuple[float, float],
        new_range: Tuple[float, float],
        clamp: bool = False,
    ) -> Union[float, List[Any], Tuple[Any, ...], "np.ndarray"]:
        """Remaps a value, list, or tuple of varying sizes from one range to another.

        Parameters:
            value: The value to remap.
            old_range: The original range of the value.
            new_range: The new range to remap the value to.
            clamp: Whether to clamp the remapped value within the new range.

        Returns:
            The remapped value, list, or tuple.
        """
        import numpy as np

        old_min, old_max = map(float, old_range)
        new_min, new_max = map(float, new_range)

        if old_min == old_max:
            raise ValueError(
                "[remap] old_range min and max cannot be the same (division by zero)."
            )

        scale = (new_max - new_min) / (old_max - old_min)
        offset = new_min - old_min * scale

        # Ordered clamp bounds so a descending target range (e.g. (255, 0)) still
        # clamps to the actual interval instead of collapsing to one endpoint.
        clamp_lo, clamp_hi = (
            (new_min, new_max) if new_min <= new_max else (new_max, new_min)
        )

        def process_element(element: Any) -> Any:
            """Recursively remaps individual elements while preserving structure."""
            if isinstance(element, (int, float)):  # Single number
                remapped = element * scale + offset
                return max(min(remapped, clamp_hi), clamp_lo) if clamp else remapped
            elif isinstance(element, np.ndarray):  # NumPy array fix
                remapped = element.astype(np.float64) * scale + offset
                return np.clip(remapped, clamp_lo, clamp_hi) if clamp else remapped
            elif isinstance(element, (list, tuple)):  # Nested list or tuple
                return type(element)(process_element(e) for e in element)
            return element  # Return unchanged if not a number

        return process_element(value)

    @staticmethod
    def point_segment_distance(
        p: Sequence[float], a: Sequence[float], b: Sequence[float]
    ) -> float:
        """Perpendicular distance from point ``p`` to the segment ``a``-``b``.

        Works in any dimension (uses the shortest common length of the inputs);
        clamps to the segment endpoints, so a point past an end measures to that
        end rather than the infinite line.

        Parameters:
            p (Sequence[float]): The query point.
            a (Sequence[float]): Segment start.
            b (Sequence[float]): Segment end.

        Returns:
            float: The Euclidean distance from ``p`` to the closest point on the
            segment.
        """
        n = min(len(p), len(a), len(b))
        ab = [b[i] - a[i] for i in range(n)]
        ap = [p[i] - a[i] for i in range(n)]
        denom = sum(c * c for c in ab)
        if denom < 1e-24:  # degenerate segment -> distance to the point ``a``
            return sum(c * c for c in ap) ** 0.5
        t = sum(ap[i] * ab[i] for i in range(n)) / denom
        t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
        return sum((ap[i] - t * ab[i]) ** 2 for i in range(n)) ** 0.5

    @staticmethod
    def nearest_power_of_two(value: int) -> int:
        """Finds the nearest power of two for a given integer without using the math module.

        Parameters:
            value (int): The input value.

        Returns:
            int: The nearest power of two.
        """
        if value <= 0:
            return 1  # Default to smallest power of two (avoid errors)

        # Start with the smallest power of two
        lower_power = 1
        while lower_power * 2 <= value:
            lower_power *= 2  # Double until reaching or exceeding the value

        # Find the next higher power of two
        upper_power = lower_power * 2

        # Return the closest of the two
        return (
            lower_power
            if (value - lower_power) < (upper_power - value)
            else upper_power
        )

    @staticmethod
    def is_close_to_whole(value: float, tolerance: float = 1e-4) -> bool:
        """Check if a float value is close to a whole number within tolerance.

        Parameters:
            value (float): The value to check.
            tolerance (float): The maximum difference from a whole number to be considered close.
                Default is 1e-4 (0.0001).

        Returns:
            bool: True if the value is within tolerance of a whole number, False otherwise.

        Example:
            is_close_to_whole(10.0) #returns: True
            is_close_to_whole(10.00001) #returns: True
            is_close_to_whole(10.5) #returns: False
            is_close_to_whole(9.9999) #returns: True
        """
        return abs(value - round(value)) <= tolerance

    @staticmethod
    def is_near(a, b, within: float) -> bool:
        """Whether *b*, an array of *a*'s shape (a matrix, a point), is *a* as far as numbers of
        that size can say: none is further from *a*'s than *within* of the greatest in *a*, or of
        one where that is less. Single precision keeps so many digits, not so many decimals: what
        it leaves of a matrix grows with how far off that stands.

        Example:
            is_near([0.0, 1000.0], [0.0, 1000.001], 2e-6) #returns: True
            is_near([0.0, 1.0], [0.0, 1.001], 2e-6) #returns: False
        """
        import numpy as np

        a = np.asarray(a)
        return bool(np.abs(a - b).max() <= within * max(1.0, float(np.abs(a).max())))

    @staticmethod
    def unit_factor(factor: float, within: float = 1e-6, units: Sequence[float] = (1.0, math.degrees(1.0), math.radians(1.0))) -> float:
        """*factor*, measured, as the change of unit it is, where it is one but for a share of *within*
        (what single precision leaves of it): one of *units* a power of ten off, as a meter's
        centimeters and a radian's degrees are. Any other is given back as it came.

        Example:
            unit_factor(99.999994) #returns: 100.0
            unit_factor(-57.29578) #returns: -57.29577951308232
            unit_factor(2.54) #returns: 2.54
        """
        for unit in units if factor and math.isfinite(factor) else ():
            near = unit * 10.0 ** round(math.log10(abs(factor) / unit))
            if abs(abs(factor) - near) <= within * near:
                return math.copysign(near, factor)
        return factor

    @staticmethod
    def step_offset(
        value: float,
        step: float,
        direction: int,
        snap: bool = False,
        tolerance: float = 1e-6,
    ) -> float:
        """Offset that advances *value* one *step* along *direction* on a grid anchored at 0.

        Two modes, both returning a *relative* offset (add it to ``value``):

        - ``snap=False`` (relative): a plain ``direction * step``. Any sub-step
          drift in ``value`` is preserved.
        - ``snap=True``: moves to the next grid line in ``direction``, so the
          result always lands on a multiple of ``step``. A value already on a
          grid line advances a full step; an off-grid value first absorbs the
          drift.

        Parameters:
            value (float): The current coordinate.
            step (float): Grid spacing. Must be non-zero; the sign is ignored.
            direction (int): ``+1`` / ``-1``. Zero yields no offset.
            snap (bool): Snap to the grid rather than offsetting relatively.
            tolerance (float): Grid-line epsilon, in units of *step*, guarding
                against a value that is on a line only up to float error being
                treated as off-grid (which would make the button appear dead).

        Returns:
            float: The relative offset to apply to *value*.

        Example:
            step_offset(0.13, 0.5, 1) #returns: 0.5
            step_offset(0.13, 0.5, 1, snap=True) #returns: 0.37  (lands on 0.5)
            step_offset(0.13, 0.5, -1, snap=True) #returns: -0.13 (lands on 0.0)
            step_offset(0.5, 0.5, 1, snap=True) #returns: 0.5    (lands on 1.0)
        """
        if not direction:
            return 0.0
        step = abs(step)
        if not step:
            raise ValueError("step must be non-zero.")

        if not snap:
            return step if direction > 0 else -step

        quotient = value / step
        if direction > 0:
            line = math.floor(quotient + tolerance) + 1
        else:
            line = math.ceil(quotient - tolerance) - 1
        return line * step - value

    @staticmethod
    def round_value(
        value: float,
        mode: str = "none",
        max_distance: float = 1.5,
    ) -> Union[int, float]:
        """General-purpose rounding function with multiple modes.

        Provides a unified interface for various rounding strategies, from precise
        preservation to aesthetic snapping.

        Parameters:
            value (float): The value to round.
            mode (str): Rounding mode to use. Options:
                - "none": No rounding, return value as-is (default)
                - "nearest": Round to nearest whole number (standard rounding)
                - "floor": Always round down
                - "ceil": Always round up
                - "half_up": Round .5 and above up, below .5 down
                - "preferred": Round to aesthetically pleasing numbers when very close.
                  Examples: 24→25, 19→20, 99→100. Conservative approach.
                - "aggressive_preferred": Round to preferred numbers even when farther away.
                  Examples: 48.x→50, 73.x→75, 88.x→90, 23.x→25, 7.x→10.
            max_distance (float): Maximum distance for "preferred" mode to consider a
                preferred number. Only used when mode="preferred". Default is 1.5.

        Returns:
            Union[int, float]: The rounded value (int for most modes, float for "none").

        Example:
            round_value(10.7, mode="nearest") #returns: 11
            round_value(10.7, mode="floor") #returns: 10
            round_value(10.5, mode="half_up") #returns: 11
            round_value(24.8, mode="preferred") #returns: 25
            round_value(48.5, mode="aggressive_preferred") #returns: 50
            round_value(10.7, mode="none") #returns: 10.7
        """
        if mode == "none":
            return value
        elif mode == "nearest":
            return int(round(value))
        elif mode == "floor":
            return int(math.floor(value))
        elif mode == "ceil":
            return int(math.ceil(value))
        elif mode == "half_up":
            return int(math.floor(value + 0.5))
        elif mode == "preferred":
            return MathUtils.round_to_preferred(value, max_distance)
        elif mode == "aggressive_preferred":
            return MathUtils.round_to_aggressive_preferred(value)
        else:
            raise ValueError(
                f"Invalid rounding mode: '{mode}'. "
                f"Valid options: 'none', 'nearest', 'floor', 'ceil', 'half_up', 'preferred', 'aggressive_preferred'"
            )

    @staticmethod
    def round_to_preferred(value: float, max_distance: float = 1.5) -> int:
        """Round to aesthetically pleasing 'round' numbers (conservative approach).

        Only rounds to preferred numbers if they're within max_distance frames.
        Preferred numbers in order of priority:
        - Multiples of 100 (0, 100, 200, ...)
        - Multiples of 50 (50, 150, 250, ...)
        - Multiples of 25 (25, 75, 125, ...)
        - Multiples of 20 (20, 40, 60, 80, ...)
        - Multiples of 10 (10, 30, 70, 90, ...)
        - Multiples of 5 (5, 15, 35, 45, ...)

        Parameters:
            value (float): The value to round
            max_distance (float): Maximum distance from value to consider a preferred number.
                Default is 1.5, meaning only round if a preferred number is very close.

        Returns:
            int: The rounded value to the nearest preferred number

        Example:
            round_to_preferred(24.8) #returns: 25
            round_to_preferred(19.3) #returns: 20
            round_to_preferred(99.5) #returns: 100
            round_to_preferred(48.5) #returns: 49 (not 50, too far away with default max_distance)
        """
        # Handle exact integers
        rounded = round(value)
        if value == rounded:
            return int(rounded)

        # Candidate preferred numbers: the bracketing multiples of each tier.
        floor_val = math.floor(value)
        candidates = set()
        for step in (100, 50, 25, 20, 10, 5):
            candidates.add((floor_val // step) * step)
            candidates.add((floor_val // step + 1) * step)

        candidates = [c for c in candidates if abs(c - value) <= max_distance]
        if not candidates:
            return int(round(value))  # no preferred number close enough

        # Closest candidate; ties prefer the "rounder" number
        # (100 > 50 > 25 > 20 > 10 > 5), then the higher value.
        min_distance = min(abs(c - value) for c in candidates)
        tied = [c for c in candidates if abs(c - value) == min_distance]
        if len(tied) > 1:
            for multiple in (100, 50, 25, 20, 10, 5):
                for t in tied:
                    if t % multiple == 0:
                        return int(t)
            return int(max(tied))
        return int(tied[0])

    @classmethod
    def round_to_aggressive_preferred(cls, value: float) -> int:
        """Round to aesthetically pleasing 'round' numbers (aggressive approach).

        :meth:`round_to_preferred` with a wide search radius (10) — rounds to
        preferred numbers even when farther away.
        Examples: 48.x→50, 73.x→75, 88.x→90, 23.x→25, 7.x→10

        Parameters:
            value (float): The value to round

        Returns:
            int: The rounded value to the nearest preferred number

        Example:
            round_to_aggressive_preferred(48.5) #returns: 50
            round_to_aggressive_preferred(73.2) #returns: 75
            round_to_aggressive_preferred(88.9) #returns: 90
            round_to_aggressive_preferred(23.4) #returns: 25
            round_to_aggressive_preferred(7.8) #returns: 10
        """
        return cls.round_to_preferred(value, max_distance=10)

    @staticmethod
    def best_rotate_order(
        solutions: Dict[str, Sequence[Sequence[float]]],
        current: Optional[str] = None,
        gimbal_margin: float = 10.0,
    ) -> Optional[str]:
        """The Euler rotate order that keeps a keyed rotation on the fewest channels.

        A turn about one fixed axis between two keys is ONE channel's change in
        the right order and all three in the wrong one -- which is both why
        rotating a prop "on one axis" changes every value and why the keyed
        turn wobbles (Euler interpolation of three channels is not a turn about
        one axis). The order that moves each key-to-key step through as few
        channels as possible is the one the animation was meant for.

        DCC-neutral: the caller re-solves its keys into every candidate order
        (chained, so each set is continuous) and this scores them.

        Parameters:
            solutions: ``{order: [(x, y, z) per key, in degrees]}``, one entry
                per candidate order ("xyz", "zyx", ...), keys in time order.
            current: The node's present order. Wins ties, so a rotation every
                order serves equally (a single-axis hinge) is left alone.
            gimbal_margin: Degrees. An order whose MIDDLE channel comes within
                this of +/-90 at any key sits at gimbal lock there, and only
                wins when every order does.

        Returns:
            (str/None): The best order, or None for no *solutions*.
        """
        threshold = math.sin(math.radians(gimbal_margin))

        def score(order):
            keys = solutions[order]
            spread = 0.0
            for a, b in zip(keys, keys[1:]):
                deltas = [abs(b[i] - a[i]) for i in range(3)]
                spread += sum(deltas) - max(deltas)
            middle = "xyz".index(order[1])
            locked = any(
                abs(math.cos(math.radians(k[middle]))) < threshold for k in keys
            )
            return (locked, round(spread, 6), order != current, order)

        return min(solutions, key=score) if solutions else None

    @staticmethod
    def calculate_rotation_distance(
        r1_vals: Tuple[float, float, float],
        r2_vals: Tuple[float, float, float],
        bbox_points: Optional[List[Any]] = None,
        om_module: Optional[Any] = None,
    ) -> float:
        """Calculate the effective rotation distance between two Euler rotations.

        This method calculates the arc length traveled by the furthest point on an object's
        bounding box as it rotates from r1 to r2. This provides a "surface speed" equivalent
        for rotation, useful for motion-based retiming.

        If OpenMaya (om_module) and bbox_points are provided, it uses accurate quaternion
        math and axis-projection to find the maximum arc length.
        If not, it falls back to a simple Euler distance approximation.

        Parameters:
            r1_vals: Start rotation in degrees (x, y, z).
            r2_vals: End rotation in degrees (x, y, z).
            bbox_points: List of object-space bounding box points (MVector or similar).
                         Required for accurate surface speed calculation.
            om_module: The OpenMaya module or equivalent (passed to avoid dependency).
                       Required for accurate quaternion math.

        Returns:
            float: The calculated rotation distance (arc length).
        """
        dist_rot = 0.0
        deg_to_rad = math.pi / 180.0

        if om_module and bbox_points:
            try:
                # Convert Euler (degrees) to MQuaternion
                e1 = om_module.MEulerRotation(
                    math.radians(r1_vals[0]),
                    math.radians(r1_vals[1]),
                    math.radians(r1_vals[2]),
                )
                e2 = om_module.MEulerRotation(
                    math.radians(r2_vals[0]),
                    math.radians(r2_vals[1]),
                    math.radians(r2_vals[2]),
                )

                q1 = e1.asQuaternion()
                q2 = e2.asQuaternion()

                # Calculate relative rotation: q_diff = q1.inverse() * q2
                # This gives the rotation needed to go from q1 to q2, in the local frame of q1
                q_diff = q1.inverse() * q2

                # Extract axis and angle
                # getAxisAngle returns (MVector axis, float angle)
                axis, angle_rad = q_diff.getAxisAngle()

                # Normalize angle to [-pi, pi] for shortest path
                if angle_rad > math.pi:
                    angle_rad -= 2 * math.pi
                angle_rad = abs(angle_rad)

                if angle_rad > 1e-6:
                    # Calculate effective radius: max distance of any corner from the rotation axis
                    # Distance from point P to line (origin, axis) is |P x axis| if axis is normalized
                    max_radius = 0.0
                    for point in bbox_points:
                        # Cross product magnitude gives distance to axis
                        # (assuming axis passes through origin, which is object center)
                        dist = (point ^ axis).length()
                        if dist > max_radius:
                            max_radius = dist

                    dist_rot = angle_rad * max_radius
                return dist_rot

            except Exception:
                # Fall through to fallback if OM fails
                pass

        # Fallback to simple Euler distance
        d_rx = abs(r2_vals[0] - r1_vals[0])
        d_ry = abs(r2_vals[1] - r1_vals[1])
        d_rz = abs(r2_vals[2] - r1_vals[2])
        angle_dist_deg = math.sqrt(d_rx * d_rx + d_ry * d_ry + d_rz * d_rz)

        # Fallback radius (average of dimensions or unit radius)
        avg_radius = 1.0
        if bbox_points:
            # Rough estimate from first point if available (assuming it's a vector-like object)
            try:
                avg_radius = bbox_points[0].length()
            except AttributeError:
                pass

        dist_rot = angle_dist_deg * deg_to_rad * avg_radius
        return dist_rot

    @staticmethod
    def fit_hermite_slopes(
        times: Sequence[float],
        values: Sequence[float],
        keep_indices: Sequence[int],
        flat_tolerance: float = 0.0,
    ) -> Tuple[List[float], List[float]]:
        """Fit cubic-Hermite tangent slopes at a subset of samples so the
        sparse curve reproduces the dense one.

        Given dense samples ``(times, values)`` and the indices of the keys
        that will survive (see :meth:`IterUtils.find_extrema_indices`), solve
        one slope per kept key (value per time unit) by least squares
        against every dropped sample.  This is the tangent-restoration half
        of a reduce-to-extremes pass: the result is what a hand-keyed curve through the
        kept keys would need to trace the baked motion.

        A segment whose samples all sit within *flat_tolerance* of its start
        value is a hold: the two slopes facing into it are pinned to zero
        (so the hold never drifts) and the key's tangent is broken -- its
        other side stays fitted.  A gap in the samples (two kept neighbors well
        past the usual step apart) is straight, pinned the same way to its own
        slope.  Everywhere else a key's in and out slopes are unified.  A key the samples cannot constrain (its neighbors are
        adjacent samples) falls back to the sampled finite difference.

        Parameters:
            times: Array-like sample times, ascending.
            values: Array-like sample values, same length as *times*.
            keep_indices: Ascending indices into the samples that become keys.
            flat_tolerance: Max deviation from the segment start for the
                segment to count as a hold.

        Returns:
            ``(in_slopes, out_slopes)`` -- two float lists aligned with
            *keep_indices*.  Empty lists when nothing is kept.
        """
        return _MathCurveFitInternal.fit_hermite_slopes(
            times, values, keep_indices, flat_tolerance
        )

    @staticmethod
    def evaluate_hermite(
        times: Sequence[float],
        values: Sequence[float],
        keep_indices: Sequence[int],
        in_slopes: Sequence[float],
        out_slopes: Sequence[float],
        at: Optional[Sequence[float]] = None,
    ) -> "np.ndarray":
        """Evaluate the sparse cubic-Hermite curve a reduction produces.

        The curve through the kept keys with the fitted slopes -- what
        :meth:`fit_hermite_slopes` promises will trace the dense samples --
        evaluated at *at* (default: every sample time), so a caller can
        measure the fit without a DCC. Outside the kept range the curve
        holds its end values, as a constant-infinity animation curve does.

        Parameters:
            times: Dense sample times, ascending.
            values: Dense sample values.
            keep_indices: Ascending indices of the kept keys.
            in_slopes: In-slope per kept key (value per time unit).
            out_slopes: Out-slope per kept key.
            at: Times to evaluate at; None evaluates at every sample time.

        Returns:
            numpy float array of curve values, one per requested time.
        """
        return _MathCurveFitInternal.evaluate_hermite(
            times, values, keep_indices, in_slopes, out_slopes, at
        )

    @staticmethod
    def bezier_stray(first: Sequence[float], second: Sequence[float]) -> "np.ndarray":
        """How far cubic Bezier spans stray from the line between their ends.

        Exact, and from the two inner control points alone: nothing is
        sampled.  It is what a key reducer asks of a span before it takes the
        span for a hold, or for a straight run: two equal keys whose tangents
        slope swing by this much between them.  Where a handle's length
        counts, the span is a curve in time as well, and the answer is the
        same.

        Parameters:
            first: Per span, how far its first inner control point lies off
                the line, in value units (the sign tells the side). For a
                tangent of slope ``m`` over a span of ``dt`` that rises by
                ``dv``, it is ``(m * dt - dv) / 3``.
            second: The same for its second one: ``(dv - m * dt) / 3``.

        Returns:
            numpy float array, the largest distance along each span.
        """
        return _MathCurveFitInternal.bezier_stray(first, second)

    @staticmethod
    def spans_with_a_frame(
        times: Sequence[float], tolerance: float = 1e-3
    ) -> "np.ndarray":
        """Which spans between keys have a whole frame inside them.

        No tangent can move a frame in any other: a key stands on each frame
        it covers.  So what a span plays between its keys is asked of these
        alone, and of none in a per-frame bake.

        Parameters:
            times: Key times in frames, ascending.
            tolerance: A key this near a whole frame stands on it.

        Returns:
            numpy bool array, one flag per span (``len(times) - 1``).
        """
        import numpy as np

        t = np.asarray(times, dtype=float)
        return np.floor(t[:-1] + tolerance) + 1.0 < t[1:] - tolerance

    @staticmethod
    def unkeyed_frames(times: Sequence[float], tolerance: float = 1e-3) -> "np.ndarray":
        """The whole frames between the first key and the last that no key stands on.

        What plays there is in the curve and not in its keys, so what judges a curve
        by samples reads these beside them (:meth:`reduce_samples`).

        Parameters:
            times: Key times in frames, ascending.
            tolerance: A key this near a whole frame stands on it.

        Returns:
            numpy float array, ascending.
        """
        import numpy as np

        t = np.asarray(times, dtype=float)
        if len(t) < 2:
            return np.zeros(0)
        frames = np.arange(np.floor(t[0]) + 1.0, np.ceil(t[-1]))
        after = np.searchsorted(t, frames)
        return frames[np.minimum(frames - t[after - 1], t[after] - frames) > tolerance]

    @staticmethod
    def keyed_every_frame(
        times: Sequence[float], values: Sequence[float], tolerance: float = 1e-6
    ) -> bool:
        """Whether keys at *times* holding *values* are a bake's samples, not
        an author's keys: some three in a row stand a frame apart, and every
        span the value moves over is a frame long at most (a still run between
        them may be longer, its frames dropped). An author's keys move over
        longer spans or stand apart (a value held at a few keys, a step's pair
        a frame apart), so what thins a bake leaves them as set.

        Parameters:
            times: Key times in frames, ascending.
            values: One value per key.
            tolerance: How far two values may stand apart and still hold,
                relative to the larger of 1 and the value.
        """
        if len(times) < 3 or len(times) != len(values):
            return False
        # A sampler keys frame after frame; an author's keys stand apart, or a hair after one
        # another where a tool drew a jump by two (``KeyCurve._with_jumps``).
        if not any(t2 - t0 <= 2.0 + 2e-6 and min(t1 - t0, t2 - t1) > 0.05 for t0, t1, t2 in zip(times, times[1:], times[2:])):
            return False
        for t0, t1, v0, v1 in zip(times, times[1:], values, values[1:]):
            if t1 - t0 > 1.0 + 1e-6 and abs(v1 - v0) > tolerance * max(1.0, abs(v0), abs(v1)):
                return False
        return True

    @staticmethod
    def fit_spans(
        times: Sequence[float],
        values: Sequence[float],
        keep_indices: Sequence[int],
        max_error: float,
    ) -> Tuple[List[int], List[float], List[float]]:
        """Put back the keys a curve was sampled from: one cubic per span.

        For samples whose own keys are known (*keep_indices*), where
        :meth:`reduce_samples` finds keys of its own. Each span between two of
        them is fitted alone, so a tangent that breaks at a key, a straight run
        and a hold come back as they were; a span no one cubic holds within
        *max_error* is cut into the longest runs one does.

        Parameters:
            times: Sample times, ascending.
            values: Sample values, same length.
            keep_indices: The samples that are keys; the first and the last
                always are.
            max_error: Largest allowed |curve - sample|, in value units.

        Returns:
            ``(keep_indices, in_slopes, out_slopes)``, as :meth:`reduce_samples`'
            and for :meth:`evaluate_hermite`.
        """
        return _MathCurveFitInternal.fit_spans(times, values, keep_indices, max_error)

    @staticmethod
    def reduce_samples(
        times: Sequence[float],
        values: Sequence[float],
        value_tolerance: float = 1e-5,
        max_error: Optional[float] = None,
    ) -> Tuple[List[int], List[float], List[float]]:
        """Pick the keys and tangents that reproduce dense samples within a bound.

        The whole reduce-to-extremes pass in one call: the shape-defining
        keys (:meth:`IterUtils.find_extrema_indices`), their least-squares
        tangents (:meth:`fit_hermite_slopes`), and then a refinement the
        pair alone lacks -- wherever the refit curve deviates from a sample
        by more than *max_error*, the worst sample of that segment becomes a
        key and the tangents are fitted again, until every segment is
        within the bound. One cubic per half-wave holds a sine to ~2%, but
        a segment with an inflection between its extrema (the sum of two
        splines with different key times -- a constrained child under an
        animated parent) does not: measured 6% of amplitude on plain
        constraint bakes, 293 of 1063 curves over 5%. Refinement brings
        every curve inside the bound at the cost of a few keys each.

        Where samples are missing (a bake's still frames, dropped), the curve is
        the straight line between the two beside them, which both become keys.

        Parameters:
            times: Dense sample times, ascending.
            values: Dense sample values, same length.
            value_tolerance: Flatness tolerance for the extrema pass and the
                hold detection of the fit.
            max_error: Largest allowed |curve - sample|, in value units.
                None (default) allows 1% of the curve's own amplitude
                (``max - min``); 0 disables refinement (extrema only).

        Returns:
            ``(keep_indices, in_slopes, out_slopes)`` -- ascending indices
            into the samples and the slopes aligned with them. Fewer than
            three samples, or a curve with nothing to drop, come back as
            every index with the fitted slopes.
        """
        return _MathCurveFitInternal.reduce_samples(
            times, values, value_tolerance, max_error
        )


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

    # -----------------------------------------------------------------------------
    # Notes
    # -----------------------------------------------------------------------------
