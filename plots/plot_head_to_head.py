"""Slide-1 plot: our team vs the best other team, on every Aquora board where we have a result.

Boards that differ only in the seed (orig / s00 / s01 / s02 at the same size and λ) are merged into
one bar pair: bar = mean over the seeds that side has, error bar = min..max.

Per instance, the score is shown as a % of the best result known for it: the best of the QOBLIB
best-known value (BKV), every leaderboard entry and our hand-in files. Objectives are negative,
so this is score / best (higher is better, 100% = best known).

Our team = best of our accounts' Aquora entries (``TEAM``) and ``handin/*.sol``. Instances that
only another team has entered get their own pair, our side drawn as "not run by us".

    .venv/bin/python plots/plot_head_to_head.py --light    # handin/head_to_head_light.png
    .venv/bin/python plots/plot_head_to_head.py            # handin/head_to_head_dark.png
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEAM = {"Jules02", "Sahilkar", "Hugo_Tadeo", "Akuji"}  # our team's Aquora accounts
LEADERBOARD = "results/leaderboard_2026-11-22.csv"

THEMES = {
    "dark": dict(surface="#111113", ink="#f0efec", ink2="#c3c2b7", muted="#8a897f", grid="#2a2a2c",
                 us="#3987e5", other="#5f5e58"),
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#8a897f", grid="#e6e5e1",
                  us="#2a78d6", other="#bdbcb5"),
}
LAM_ORDER = ["0", "1e-6", "1e-5", "5e-5", "1e-4", "5e-4", "1e-3", "1e-2"]
NAME = re.compile(r"po_(a\d{3})_(t\d{2})_(orig|s\d\d)_b\d{3}_l(.+)")


def load_boards():
    """[(instance, vars, ours, best_other)] for Aquora boards with both our team and another team.
    (Aquora entries only; kept for plot_slide1.py / plot_team_frontier.py.)"""
    best, nv = defaultdict(dict), {}
    with open(LEADERBOARD) as f:
        for r in csv.DictReader(f):
            side = "us" if r["user"] in TEAM else "them"
            i, o = r["instance"], int(r["objective"])
            nv[i] = int(r["variables"])
            best[i][side] = min(best[i].get(side, o), o)
    return sorted(((i, nv[i], d["us"], d["them"]) for i, d in best.items() if len(d) == 2),
                  key=lambda x: (x[1], x[0]))


def load_all():
    """instance -> dict(vars, us, them, bkv); us = best of Aquora + hand-in, them = best other team."""
    d = defaultdict(dict)
    with open(LEADERBOARD) as f:
        for r in csv.DictReader(f):
            e = d[r["instance"]]
            e["vars"] = int(r["variables"])
            if r["best known"]:
                e["bkv"] = int(r["best known"])
            side = "us" if r["user"] in TEAM else "them"
            o = int(r["objective"])
            e[side] = min(e.get(side, o), o)
    for line in open("handin/RESULTS.md"):  # BKVs and sizes for hand-in files
        if line.startswith("| `po_"):
            c = [x.strip() for x in line.split("|")]
            i = c[1].strip("`").removesuffix(".sol")
            if i in d:
                d[i]["vars"] = int(c[3].replace(",", ""))
                if c[5] not in ("—", ""):
                    d[i]["bkv"] = int(c[5])
    for f in Path("handin").glob("*.sol"):
        i = f.stem
        if i in d:
            obj = next(int(x.split()[1]) for x in f.read_text().splitlines() if x.startswith("objective"))
            d[i]["us"] = min(d[i].get("us", obj), obj)
    return d


def main(theme="light"):
    t = THEMES[theme]
    d = load_all()

    # % of best known per instance, grouped over seeds by (assets, days, λ)
    groups = defaultdict(lambda: dict(us=[], them=[], vars=0))
    wins = ties = losses = 0
    for i, e in d.items():
        a, tt, seed, lam = NAME.match(i).groups()
        ref = min(v for k, v in e.items() if k in ("us", "them", "bkv"))
        # instances we have not run get their own pair (not merged with our seeds: no fake ties)
        g = groups[(a, tt, lam) if "us" in e else (a, tt, lam, seed)]
        g["vars"] = e["vars"]
        if "us" in e:
            g["us"].append(e["us"] / ref * 100)
        else:
            g["them"].append(e["them"] / ref * 100)
        if "us" in e and "them" in e:
            g["them"].append(e["them"] / ref * 100)
            wins += e["us"] < e["them"]
            ties += e["us"] == e["them"]
            losses += e["us"] > e["them"]
    keys = sorted(groups, key=lambda k: (groups[k]["vars"], LAM_ORDER.index(k[2]), len(k)))

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(13.33, 7.5), facecolor=t["surface"])
    ax.set_facecolor(t["surface"])
    fig.subplots_adjust(left=0.055, right=0.985, top=0.75, bottom=0.215)

    xs, x, prev = [], 0.0, None
    for k in keys:
        size = k[:2]
        if prev is not None:
            x += 1.0 if size == prev else 1.6
        xs.append(x)
        prev = size
    w, gap = 0.36, 0.03
    err_kw = dict(ecolor=t["ink"], elinewidth=1.4, capsize=4, capthick=1.4, zorder=5)
    for xi, k in zip(xs, keys):
        g = groups[k]
        for side, dx, color in [("us", -(w + gap) / 2, t["us"]), ("them", (w + gap) / 2, t["other"])]:
            vals = np.array(g[side])
            if not len(vals):
                ax.bar(xi + dx, 100, w, facecolor="none", edgecolor=t["grid"], lw=1.2, ls=(0, (3, 2)), zorder=2)
                ax.text(xi + dx, 50, "no entry" if side == "them" else "not run by us", rotation=90, ha="center", va="center", fontsize=9.5,
                        color=t["muted"])
                continue
            m = vals.mean()
            yerr = [[m - vals.min()], [vals.max() - m]] if np.ptp(vals) > 0.05 else None
            ax.bar(xi + dx, m, w, color=color, yerr=yerr, error_kw=err_kw, zorder=3)
            if side == "them":
                top = vals.max() if yerr else m
                ok = len(g["us"]) and np.isclose(vals, np.array(g["us"]).max()).all() and m >= 99.995
                lab = "only entry" if not len(g["us"]) else "tie" if ok else f"{m:.2f}%" if m >= 99 else f"{m:.1f}%" if m >= 90 else f"{m:.0f}%"
                ax.text(xi + dx, top + 1.5, lab, ha="center", va="bottom", fontsize=10.5, color=t["ink"],
                        fontweight="bold" if lab not in ("tie", "only entry") else "normal")
        ns = max(len(g["us"]), len(g["them"]))
        ax.text(xi, -4, f"λ {k[2]}" + (f"\n{k[3]}" if len(k) == 4 else f"\n{ns} seeds" if ns > 1 else ""), ha="center", va="top",
                fontsize=10, color=t["ink2"], linespacing=1.25)

    # size-group headers under the λ labels
    spans = defaultdict(list)
    for xi, k in zip(xs, keys):
        spans[k[:2]].append(xi)
    for (a, tt), gx in spans.items():
        nv = groups[next(k for k in keys if k[:2] == (a, tt))]["vars"]
        lo, hi = min(gx) - 0.45, max(gx) + 0.45
        ax.plot([lo, hi], [-15, -15], color=t["muted"], lw=1, clip_on=False)
        ax.text((lo + hi) / 2, -17, f"{a}_{tt}\n{nv:,} vars", ha="center", va="top", fontsize=11.5,
                fontweight="bold", color=t["ink"], linespacing=1.25)

    ax.set_xticks([])
    ax.set_ylim(0, 110)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(colors=t["ink2"], labelsize=10.5, length=0)
    ax.grid(axis="y", color=t["grid"], lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.text(0.055, 0.915, f"{wins} wins  ·  {ties} ties  ·  {losses} losses", color=t["us"], fontsize=34,
             fontweight="bold", ha="left")
    fig.text(0.055, 0.858, "against every other team on the instances both have run; every Aquora board shown",
             color=t["ink"], fontsize=15, ha="left")
    fig.text(0.055, 0.81, "Bar: score as % of the best result known for the instance (higher is better). "
             "Seeds merged: bar = mean, whisker = min–max.", color=t["ink2"], fontsize=11.5, ha="left")
    for k, (lab, c) in enumerate([("our team", t["us"]), ("best other team", t["other"])]):
        y = 0.905 - k * 0.045
        fig.patches.append(plt.Rectangle((0.81, y - 0.012), 0.014, 0.026, color=c, transform=fig.transFigure))
        fig.text(0.83, y, lab, color=t["ink2"], fontsize=12, va="center")
    note = ("Our team: best of our Aquora entries and hand-in files. Other teams: Aquora leaderboard, "
            "22 Nov 2026.")
    fig.text(0.055, 0.025, note, color=t["muted"], fontsize=9.5, ha="left")

    out = f"handin/head_to_head_{theme}.png"
    fig.savefig(out, dpi=200, facecolor=t["surface"])
    print("wrote", out, f"({wins}W {ties}T {losses}L, {len(keys)} groups)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--light", action="store_true")
    main("light" if p.parse_args().light else "dark")
