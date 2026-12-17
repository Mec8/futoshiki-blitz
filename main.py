"""Futoshiki solver: bitmask domains, bounds propagation, MRV search.

Reads a batch of puzzles (T, then per puzzle N K, givens, inequalities)
from the single file in /input and writes solved grids to /output.
Falls back to stdin/stdout when /input holds no file (local sample check).
"""

import os
import sys


def solve_one(n, givens, ineqs):
    cells = n * n
    full = (1 << (n + 1)) - 2  # bits 1..n

    # Longest inequality chains bound each cell's possible values:
    # a cell below a chain of length L is at most n - L, and so on.
    below = [[] for _ in range(cells)]  # cells that must be smaller
    above = [[] for _ in range(cells)]  # cells that must be larger
    for a, b in ineqs:
        above[a].append(b)
        below[b].append(a)

    # One topological pass gives every cell's longest chain both ways.
    indegree = [len(below[i]) for i in range(cells)]
    queue = [i for i in range(cells) if indegree[i] == 0]
    topo = []
    while queue:
        node = queue.pop()
        topo.append(node)
        for nxt in above[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    depth_down = [0] * cells
    for node in topo:
        for nxt in above[node]:
            if depth_down[node] + 1 > depth_down[nxt]:
                depth_down[nxt] = depth_down[node] + 1
    depth_up = [0] * cells
    for node in reversed(topo):
        for nxt in below[node]:
            if depth_up[node] + 1 > depth_up[nxt]:
                depth_up[nxt] = depth_up[node] + 1

    dom = [full] * cells
    for i in range(cells):
        lo = depth_down[i] + 1
        hi = n - depth_up[i]
        mask = 0
        for v in range(lo, hi + 1):
            mask |= 1 << v
        dom[i] = mask
    for i, g in enumerate(givens):
        if g:
            dom[i] = 1 << g

    peers = []
    for r in range(n):
        for c in range(n):
            ps = []
            base = r * n
            for cc in range(n):
                if cc != c:
                    ps.append(base + cc)
            for rr in range(n):
                if rr != r:
                    ps.append(rr * n + c)
            peers.append(ps)

    units = []
    for r in range(n):
        units.append([r * n + c for c in range(n)])
    for c in range(n):
        units.append([r * n + c for r in range(n)])

    # below_mask[v]: bits for values < v; above_mask[v]: values > v.
    below_mask = [0] * (n + 2)
    above_mask = [0] * (n + 2)
    for v in range(1, n + 1):
        below_mask[v] = (1 << v) - 2
        above_mask[v] = full ^ ((1 << (v + 1)) - 2)

    def propagate(dom):
        while True:
            # Cheap rules first, to a fixed point: inequality bounds
            # through empty cells, and assigned values leaving peers.
            changed = True
            while changed:
                changed = False
                for a, b in ineqs:
                    da = dom[a]
                    db = dom[b]
                    if not da or not db:
                        return False
                    na = da & below_mask[db.bit_length() - 1]
                    if na != da:
                        if not na:
                            return False
                        dom[a] = da = na
                        changed = True
                    nb = db & above_mask[(da & -da).bit_length() - 1]
                    if nb != db:
                        if not nb:
                            return False
                        dom[b] = nb
                        changed = True
                for i in range(cells):
                    d = dom[i]
                    if d and not (d & (d - 1)):
                        for p in peers[i]:
                            if dom[p] & d:
                                nd = dom[p] & ~d
                                if not nd:
                                    return False
                                dom[p] = nd
                                changed = True
            # Hidden singles: a value with one home in a unit goes there.
            # Only worth scanning once the cheap rules settle.
            found = False
            for unit in units:
                for v in range(1, n + 1):
                    bit = 1 << v
                    home = -1
                    count = 0
                    for i in unit:
                        if dom[i] & bit:
                            count += 1
                            home = i
                            if count > 1:
                                break
                    if count == 0:
                        return False
                    if count == 1 and dom[home] != bit:
                        dom[home] = bit
                        found = True
            if not found:
                return True

    def search(dom):
        if not propagate(dom):
            return None
        pick = -1
        pick_size = n + 1
        for i in range(cells):
            size = dom[i].bit_count()
            if 1 < size < pick_size:
                pick = i
                pick_size = size
                if size == 2:
                    break
        if pick < 0:
            return dom
        rest = dom[pick]
        while rest:
            bit = rest & -rest
            rest ^= bit
            child = dom[:]
            child[pick] = bit
            solved = search(child)
            if solved is not None:
                return solved
        return None

    solved = search(dom)
    return [d.bit_length() - 1 for d in solved]


def run(data):
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        cells = n * n
        givens = nums[pos:pos + cells]
        pos += cells
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        grid = solve_one(n, givens, ineqs)
        for r in range(n):
            out_lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    name = None
    try:
        entries = os.listdir(in_dir)
    except OSError:
        entries = []
    for entry in entries:
        if entry.endswith(".in"):
            name = entry
            break
    if name is not None:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        result = run(data)
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
