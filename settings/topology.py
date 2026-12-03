"""
Diagrams of the topology: the dynamic cluster structure,
the tree elected in every round and the network distance
matrix.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from settings.config import dataset_results_dir

BOX_W = 1.0
NODE_GAP = 0.3

def save_distance_matrix(matrix: pd.DataFrame, output_path: str | Path) -> Path:
    """
    Saves the pairwise node-distance matrix.
    """
    output_path = Path(output_path)
    matrix.to_csv(output_path)
    return output_path

def plot_distance_heatmap(matrix: pd.DataFrame, output_path: str | Path, seed: int = 42) -> Path:
    """
    Correlation-matrix-style heatmap of the full pairwise distance matrix.
    """
    fig, ax = plt.subplots(figsize=(max(6, len(matrix) * 0.7), max(5, len(matrix) * 0.7)))

    im = ax.imshow(matrix.values, cmap="viridis_r")

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, fontsize=9, rotation=45, ha="right")
    ax.set_yticklabels(matrix.index, fontsize=9)

    vmax = matrix.values.max()
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            val = matrix.values[i, j]
            if i == j:
                continue
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=7, color="white" if val > vmax * 0.5 else "black")

    fig.colorbar(im, ax=ax, label="Distance (km)")
    ax.set_title(f"Pairwise node distance matrix", fontsize=12)

    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=140, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    return output_path

def _structure_x(structure, unit: float = BOX_W + NODE_GAP, gap: float = 0.6) -> dict:
    """
    x position of every physical node and every cluster, for any cluster tree:
    the nodes of a level-1 cluster side by side, distant nodes after the child
    clusters of the cluster they are attached to, and every cluster centred
    over its child clusters (or members).
    """
    x: dict = {}
    cursor = [0.0]

    def walk(cid):
        c = structure.cluster(cid)
        if c.level == 1:
            for n in c.items:
                x[n] = cursor[0]
                cursor[0] += unit
            cursor[0] += unit * gap
        else:
            for k in c.items:
                walk(k)
            for n in c.contributors:
                x[n] = cursor[0]
                cursor[0] += unit
            if c.contributors:
                cursor[0] += unit * gap
        items = c.items
        x[cid] = sum(x[i] for i in items) / len(items)

    walk(structure.top)
    return x

def generate_node_positions(
    name: str,
    structure,
    network_seed: int,
    positions: dict,
    task_type: str,
    dataset_name: str,
    mode: str,
    run_idx: int,
) -> Path | None:
    """
    Saves the node positions (km) with the pairwise distance matrix.
    """

    out_dir = dataset_results_dir(task_type, dataset_name) / mode / f"run_{run_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from settings.network import distance_matrix, save_positions
        import json
        (out_dir / "cluster_tree.json").write_text(json.dumps(structure.as_nested()))
        save_positions(positions, out_dir / "node_positions_km.json")
        # positions always follow the multi-cluster structure (also for a single
        # cluster), so both topologies share the same network
        matrix = distance_matrix(positions)
        save_distance_matrix(matrix, out_dir / "node_distances.csv")
        plot_distance_heatmap(matrix, out_dir / "node_distances_heatmap.png", seed=network_seed)
    except Exception as e:
        print(f" - INFO - Node {name}] Could not generate topology diagram: {e!r}")

# ----------------------------------------------------------- tree of a round
C_NAVY, C_TEAL, C_CORAL, C_GREY, C_FAR = "#1E2761", "#028090", "#E4572E", "#9AA3B8", "#EEF1F6"


def plot_round_tree(structure, parents: dict, positions: dict, output_path: str | Path, round_id: int,
                    epoch: int, dead: set | None = None, latency_ms: dict | None = None) -> Path:
    """
    Tree actually used in one round, drawn over the fixed clusters:
    """
    from matplotlib.patches import Circle, FancyBboxPatch as FBP
    from matplotlib.lines import Line2D
    from settings.network import distance_km

    dead = set(dead or ())
    unit = 1.0
    x = _structure_x(structure, unit=unit, gap=0.7)
    H = 1.6
    R = 0.34
    s = structure
    par = {n: (v or {}).get("parent") for n, v in parents.items()}
    cap = {n: (v or {}).get("cap") for n, v in parents.items()}

    def leader_of(cid):
        c = s.cluster(cid)
        lead = [n for n in s.candidates_of(cid) if n in par and (par[n] is None or par[n] not in c.nodes)]
        return lead[0] if len(lead) == 1 else None

    leaders = {cid: leader_of(cid) for cid in s.clusters}
    ypos = {cid: s.cluster(cid).level * H for cid in s.clusters}

    # one-node clusters: the node is drawn once, in the bottom row
    single = {cid for cid, c in s.clusters.items() if c.level == 1 and len(c.items) == 1}
    for cid in single:
        ypos[cid] = 0.0
        x[cid] = x[s.cluster(cid).items[0]]
    # one colour per level for the leaders
    LEVEL_COLORS = ["#028090", "#3A6EA5", "#7B4FA0", "#C2557A", "#D9822B"]
    def lvl_color(level):
        return LEVEL_COLORS[(level - 1) % len(LEVEL_COLORS)]

    xs = [v for k, v in x.items() if k in s.chain]
    width = max(xs) - min(xs) + 2.0
    fig_w = max(8.0, 0.78 * width + 1.0)
    fig_h = max(4.0, 1.25 * (s.depth + 1) + 1.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # cluster boxes
    for cid, c in s.clusters.items():
        if cid in single:          # one-node cluster: no box, only its name under the node
            ax.text(x[c.items[0]], -R - 0.1, cid, ha="center", va="top", fontsize=6.5, color="#4A5578")
            continue
        nx = [x[n] for n in c.nodes]
        m = 0.48 + 0.14 * (c.level - 1)
        x0, x1 = min(nx) - m, max(nx) + m
        y0, y1 = -0.58 - 0.14 * (c.level - 1), ypos[cid] + 0.52
        ax.add_patch(FBP((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
                         linewidth=1.0, edgecolor=C_GREY, facecolor="none", linestyle=(0, (4, 3))))
        txt = f"{'Root cluster' if cid == s.top else 'Cluster'} {cid} (level {c.level})"
        if x1 - x0 < 2.2:          # one-node cluster: short label
            txt = cid
        if c.level == 1:
            ax.text(x0 + 0.08, y0 + 0.06, txt, fontsize=6.5, color="#4A5578", ha="left", va="bottom")
        else:
            ax.text(x0 + 0.1, y1 - 0.08, txt, fontsize=7, color="#4A5578", ha="left", va="top")

    def circle(cx, cy, name, state, color=C_TEAL):
        style = {
            "node":   dict(fc="white", ec=C_NAVY, ls="-", tc=C_NAVY),
            "leader": dict(fc=color, ec=color, ls="-", tc="white"),
            "far":    dict(fc=C_FAR, ec=C_GREY, ls="-", tc="#4A5578"),
            "dead":   dict(fc="white", ec=C_CORAL, ls="--", tc=C_CORAL),
            "absent": dict(fc="white", ec=C_GREY, ls="--", tc=C_GREY),
            "slot":   dict(fc="white", ec=C_GREY, ls="--", tc=C_GREY),
        }[state]
        ax.add_patch(Circle((cx, cy), R, facecolor=style["fc"], edgecolor=style["ec"], linewidth=1.2,
                            linestyle=style["ls"], zorder=3))
        sub = {"dead": "failed", "absent": "no reply", "slot": ""}.get(state)
        if sub is None:
            sub = f"cap {cap[name]:.1f}" if cap.get(name) is not None else ""
        ax.text(cx, cy + (0.07 if sub else 0), name, ha="center", va="center", fontsize=7.5,
                fontweight="bold" if state != "node" else "normal", color=style["tc"], zorder=4)
        if sub:
            ax.text(cx, cy - 0.13, sub, ha="center", va="center", fontsize=5.5, color=style["tc"], zorder=4)

    def link(xa, ya, xb, yb, a, b, dashed=False, t=0.5):
        d = math_hypot(xb - xa, yb - ya)
        if d == 0:
            return
        ux, uy = (xb - xa) / d, (yb - ya) / d
        ax.annotate("", xy=(xb - ux * (R + 0.02), yb - uy * (R + 0.02)),
                    xytext=(xa + ux * (R + 0.02), ya + uy * (R + 0.02)),
                    arrowprops=dict(arrowstyle="-|>", color=C_GREY if dashed else C_TEAL, linewidth=1.0,
                                    linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0), zorder=2)
        if a == b or not positions:
            return
        label = f"{distance_km(positions, a, b):.1f} km"
        if latency_ms is not None and (a, b) in latency_ms:
            label += f"\n{latency_ms[(a, b)]:.1f} ms"
        ax.text(xa + (xb - xa) * t, ya + (yb - ya) * t, label, ha="center", va="center", fontsize=5.5,
                fontweight="bold", color=C_NAVY, zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none"))

    # physical nodes
    for n in s.nodes:
        cid1 = s.first_cluster(n)
        if n in dead:
            st = "dead"
        elif n not in par:
            st = "absent"
        elif s.is_distant(n):
            st = "far"
        elif leaders.get(cid1) == n:
            st = "leader"
        else:
            st = "node"
        circle(x[n], 0.0, n, st, color=lvl_color(1))
        if s.is_distant(n):
            ax.text(x[n], -R - 0.1, "distant", ha="center", va="top", fontsize=6, color="#4A5578")

    # cluster leaders + arrows
    for cid, c in s.clusters.items():
        L = leaders[cid]
        if cid in single:
            continue          # already drawn in the bottom row, no arrow to itself
        circle(x[cid], ypos[cid], L or "?", "leader" if L else "slot", color=lvl_color(c.level))
        if L is None:
            continue
        if c.level == 1:
            for n in c.items:
                if n in par and (n == L or par[n] == L):
                    vertical = abs(x[n] - x[cid]) < 1e-6
                    # many members: labels low on the lines, where they are far apart
                    t = (0.55 if vertical else 0.42) if len(c.items) <= 3 else 0.22
                    link(x[n], 0.0, x[cid], ypos[cid], n, L, t=t)
        else:
            for k in c.items:
                Lk = leaders.get(k)
                if Lk is not None and (Lk == L or par.get(Lk) == L):
                    link(x[k], ypos[k], x[cid], ypos[cid], Lk, L, t=0.55)
        for n in c.contributors:
            if n in par and par[n] == L:
                link(x[n], 0.0, x[cid], ypos[cid], n, L, dashed=True, t=0.35)

    root = leaders.get(s.top)
    ax.set_xlim(min(xs) - 1.0, max(xs) + 1.0)
    ax.set_ylim(-0.75 - 0.14 * s.depth - 0.35, s.depth * H + 0.75)
    ax.set_aspect("equal")

    ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=C_NAVY, ms=8, label="Node (capacity)"),
               *[Line2D([], [], marker="o", ls="", mfc=lvl_color(l), mec=lvl_color(l), ms=8,
                        label=("Root" if l == s.depth else f"Level-{l} leader")) for l in range(1, s.depth + 1)],
               Line2D([], [], marker="o", ls="", mfc=C_FAR, mec=C_GREY, ms=8, label="Distant node (contributes only)"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=C_CORAL, ms=8, label="Declared dead"),
               Line2D([0, 1], [0, 0], color=C_TEAL, label="Contribution to the leader")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=len(handles), fontsize=7,
              frameon=False, handletextpad=0.4, columnspacing=1.2)
    ax.set_title(f"Round {round_id} — Global Leader: {root or '?'}", fontsize=10, color=C_NAVY)
    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return output_path

def math_hypot(a, b):
    import math
    return math.hypot(a, b)
