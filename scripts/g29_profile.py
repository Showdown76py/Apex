"""Analyse offline des paliers mesurés. Aucun accès au G29 ou à BeamNG."""

import argparse
import json
from pathlib import Path

import numpy as np


def crossings(t, x, start, end):
    """First passage through the middle 70% of a signed stroke."""
    progress = np.maximum.accumulate((x - start) / (end - start))
    levels = np.linspace(0.15, 0.85, 15)
    if progress[0] >= levels[0] or progress[-1] < levels[-1]:
        return None
    indices = np.searchsorted(progress, levels)
    weight = (levels - progress[indices - 1]) / (progress[indices] - progress[indices - 1])
    return t[indices - 1] + weight * (t[indices] - t[indices - 1])


def stroke(data, start, end):
    if len(data) < 5 or abs(end - start) < 5:
        return None
    t, r, q, v, d, power, count = data.T
    tx = crossings(t, r, start, end)
    tq = crossings(t, q, start, end)
    if tx is None or tq is None:
        return None
    keep = (t >= tx[0]) & (t <= tx[-1])
    if not np.any(keep):
        return None
    distance = 0.7 * abs(end - start)
    # A speed estimated over 100 ms filters axis quantisation.
    grid = np.arange(tx[0], tx[-1], 0.1)
    rates = np.abs(np.diff(np.interp(grid, t, r))) / 0.1
    return dict(
        reference=distance / (tq[-1] - tq[0]),
        measured=distance / (tx[-1] - tx[0]),
        lag_ms=np.median(tx - tq) * 1e3,
        p95=np.percentile(abs(q - r), 95),
        spread=np.std(rates) if len(rates) > 1 else None,
        peak=max(abs(v)),
        level=np.mean(abs(power[keep])),
        idle=np.mean(abs(v[keep]) < 1) * 100,
        residual=end - r[-1],
    )


def sectors(samples):
    t, r, q, v, d, power, count = samples.T
    rows = []
    # Only include moving commands. Never bridge two disjoint visits.
    for low in range(int(r.min() // 20) * 20, int(r.max() // 20 + 1) * 20, 20):
        for sign in (-1, 1):
            valid = (r >= low) & (r < low + 20) & (d * sign >= 12.0)
            pair = valid[:-1] & valid[1:] & (np.diff(t) > 0) & (np.diff(t) < 0.035)
            duration = np.diff(t)[pair].sum()
            if duration < 0.12:
                continue
            rows.append(
                dict(
                    low=low,
                    high=low + 20,
                    direction="gauche" if sign > 0 else "droite",
                    seconds=duration,
                    measured=sign * np.diff(r)[pair].sum() / duration,
                    reference=sign * np.diff(q)[pair].sum() / duration,
                    gap=np.median(abs(q - r)[valid]),
                    level=np.mean(abs(power[valid])),
                    peak=np.percentile(abs(v[valid]), 95),
                )
            )
    return rows


def analyse(path):
    with path.open(encoding="utf-8") as f:
        config = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    steps = config["profile"]
    data = np.loadtxt(path.with_suffix(".csv"), delimiter=",", skiprows=1, ndmin=2)
    if len(data) < 2 or np.any(np.diff(data[:, 0]) <= 0) or not np.isfinite(data).all():
        raise ValueError("Mesures trop courtes ou invalides")
    report = dict(
        source=path.name,
        status=rows[-1]["message"],
        samples=len(data),
        period_ms=np.median(np.diff(data[:, 0])) * 1000,
        peak=max(abs(data[:, 3])),
        min_angle=min(data[:, 1]),
        max_angle=max(data[:, 1]),
        max_level=max(abs(data[:, 5])),
        end=data[-1, 1],
        strokes=[],
        sectors=sectors(data),
    )
    for i, (start, (end, rate)) in enumerate(zip(steps, steps[1:]), 1):
        times = [
            r["t"]
            for r in rows
            if r["section"] == i and r["message"].startswith(f"Mesure {i + 1}/")
        ]
        if len(times) < 2:
            continue
        selected = data[(data[:, 0] >= times[0]) & (data[:, 0] <= times[-1])]
        result = stroke(selected, start[0], end)
        if result is not None:
            report["strokes"].append(dict(step=i + 1, start=start[0], end=end, rate=rate, **result))
    return report


def markdown(report):
    yield "# Mesure de suivi du G29"
    yield ""
    yield f"{report['status']}. {report['samples']} lectures, intervalle médian de {report['period_ms']:.2f} ms."
    yield f"Angles mesurés de {report['min_angle']:.2f}° à {report['max_angle']:.2f}°. Vitesse filtrée maximale de {report['peak']:.2f}°/s. Commande maximale de {report['max_level']:.2f} %."
    yield ""
    yield "## Paliers"
    yield ""
    yield "Les vitesses et le retard sont mesurés entre 15 et 85 % de chaque trajet. Le retard est la médiane des écarts de temps au premier passage de 15 angles. La consigne peut ralentir pour attendre le volant. Seuls les paliers ayant traversé toute cette zone sont comptés."
    yield ""
    yield "| Étape | Course | Plafond °/s | Consigne °/s | G29 °/s | Retard ms | Écart p95 ° | Temps immobile¹ |"
    yield "|---:|:---|---:|---:|---:|---:|---:|---:|"
    for row in report["strokes"]:
        yield "| {step} | {start}° → {end}° | {rate} | {reference:.1f} | {measured:.1f} | {lag_ms:.0f} | {p95:.2f} | {idle:.1f} % |".format(
            **row
        )
    yield ""
    yield "¹ Part des lectures centrales sous 1°/s. Cet indicateur mesure les interruptions du mouvement, sans mesurer le niveau sonore."
    yield ""
    yield "## Vitesse par angle et sens de rotation"
    yield ""
    yield "Les valeurs regroupent les passages à plus de 12°/s de consigne. Elles dépendent de la trajectoire et ne représentent pas une limite mécanique. Un angle positif correspond à la gauche."
    yield ""
    yield "| Zone | Sens | Temps s | Consigne °/s | G29 °/s | Écart médian ° | Commande moyenne |"
    yield "|:---|:---|---:|---:|---:|---:|---:|"
    for row in report["sectors"]:
        yield "| {low}° à {high}° | {direction} | {seconds:.2f} | {reference:.1f} | {measured:.1f} | {gap:.2f} | {level:.1f} % |".format(
            **row
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    p = parser.parse_args().log
    report = analyse(p)
    p.with_suffix(".md").write_text("\n".join(markdown(report)) + "\n", encoding="utf-8")
    p.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(p.with_suffix(".md"))


if __name__ == "__main__":
    main()
