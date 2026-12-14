# /// script
# requires-python = ">=3.12"
# dependencies = ["physics-tenpy==1.1.1","numpy==2.5.5","scipy==1.18.1"]
# ///
"""Compare filtered predictions on single-source experiments excluded from the fit."""

import csv
import json

import numpy as np
from courier_exact import LEFT, RIGHT, finite_field, free_field, quadratic, resolvent
from courier_probe import CASES, FLIP, INDICES, OUT, PROBES, transfer_vector
from pair_ladder import PAIRS, D, hopping
from response_run import profile


def save(file, rows):
    with (OUT / file).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def modes(m):
    vals, vec = np.linalg.eigh((m + m.T) / 2)
    perm = np.argsort(-abs(vals))
    vec = vec[:, perm]
    vec[:, vec.T @ D < 0] *= -1
    return vals[perm], vec


def fit(records):
    # Left-source column -> right response. Reflect both legs, keeping the
    # measured reciprocity defect available before imposing reciprocity.
    m = np.zeros((10, 10))
    for i in INDICES:
        row = records[str(i)]
        np.testing.assert_array_equal(row["source"], np.eye(10)[i])
        col = np.array(row["response"])
        if i == FLIP[i]:
            col = (col + col[FLIP]) / 2
        m[:, i] = col
        m[:, FLIP[i]] = col[FLIP]
    return m, (m + m.T) / 2


def baseline():
    checks = []
    for u in (0.0, 8.0):
        q = resolvent(u)
        if u == 0:
            free = quadratic(hopping(4, 1.0), 3, LEFT, RIGHT)
            for key in ("K", "M", "add", "remove"):
                np.testing.assert_allclose(free[key], q[key], atol=1e-9)
        np.savez_compressed(OUT / f"small_U{int(u)}.npz", **q)
        for key in ("d", "extended_s", "test0", "test1"):
            v = PROBES[key]
            direct = finite_field(u, q["mu"], v, 0.001)
            est = v @ q["K"] @ v
            checks.append(
                dict(
                    U=u,
                    probe=key,
                    resolvent=est,
                    finite=direct,
                    error=abs(direct - est),
                )
            )
    save("small.csv", checks)


def errors(m, probes):
    rows = []
    for name, (x, y) in probes.items():
        diff = m @ x - y
        rows.append(
            dict(
                probe=name,
                y_norm=np.linalg.norm(y),
                prediction_norm=np.linalg.norm(m @ x),
                abs_error=np.linalg.norm(diff),
                squared_error=diff @ diff,
                squared_target=y @ y,
            )
        )
    return rows


def evaluate():
    archive = {}
    summaries = []
    scores = []
    details = []
    weights = []
    spectra = []
    applied = []
    with (OUT.parent / "phase/energies.csv").open() as f:
        prev = {
            (r["area"], float(r["v"])): float(r["K"])
            for r in csv.DictReader(f)
            if r["chi"] == "384" and r["eta"] == "0.06" and r["U"] == "8.0"
        }
    runs = [
        json.loads(path.read_text()) for path in sorted((OUT / "runs").glob("*.json"))
    ]
    for idx, (area, v) in enumerate(CASES):
        rows = {r["key"]: r for r in runs if r["area"] == area and r["v"] == v}
        raw, k = fit(rows)
        old = OUT.parent / "response" / f"{area}_{v:+.3f}_768_1.npz"
        with np.load(old) as z:
            M, C = z["matrix_raw"], z["matrix_cumulant"]
        h = hopping(12, 1.0) + np.diag(v * profile(area).ravel())
        f = quadratic(h, 10, [6, 7, 8, 9], [16, 17, 14, 15])
        field = free_field(h, 10, [6, 7, 8, 9], [16, 17, 14, 15], 0.06)
        archive[idx] = dict(
            free_field=field,
            raw=raw,
            K=k,
            M=M,
            C=C,
            free=f["K"],
            free_M=f["M"],
            rows=rows,
        )
    for idx, (area, v) in enumerate(CASES):
        bundle = archive[idx]
        raw, k = bundle["raw"], bundle["K"]
        eig, basis = modes(k)
        orig = archive[idx ^ 1]["K"]
        rows = bundle["rows"]
        probes = {
            name: (np.array(rows[name]["source"]), np.array(rows[name]["response"]))
            for name in ("d", "extended_s", "test0", "test1")
        }
        label = dict(area=area, v=v)
        sums = dict(
            **label,
            asymmetry=np.linalg.norm(raw - raw.T) / np.linalg.norm(raw),
            rank1=eig[0] ** 2 / np.sum(eig**2),
            rank2=np.sum(eig[:2] ** 2) / np.sum(eig**2),
            d_overlap=(D @ basis[:, 0]) ** 2,
            d_K=D @ k @ D,
            d_direct=D @ probes["d"][1],
            d_energy=prev[area, v],
            opposite_overlap=(modes(orig)[1][:, 0] @ basis[:, 0]) ** 2,
            max_discarded=max(r["discarded"] for r in rows.values()),
            max_delta_N=max(abs(r["N"] - 20.0) for r in rows.values()),
        )
        sums["lambda1"] = eig[0]
        sums["free_d2"] = (modes(bundle["free"])[1][:, 0] @ D) ** 2
        sums["free_overlap"] = (modes(bundle["free"])[1][:, 0] @ basis[:, 0]) ** 2
        sums["free_rank1"] = modes(bundle["free"])[0][0] ** 2 / np.sum(
            bundle["free"] ** 2
        )
        sums["free_d_K"] = D @ bundle["free"] @ D
        sums["free_nonlinearity"] = np.linalg.norm(
            bundle["free"] - bundle["free_field"]
        ) / np.linalg.norm(bundle["free"])
        summaries.append(sums)
        for key in ["K", "free", "free_field"]:
            for sub, ix in [
                ("all", list(range(10))),
                ("offsite", [1, 2, 3, 5, 6, 8]),
                ("nearest", [1, 2, 6, 8]),
            ]:
                block = bundle[key][np.ix_(ix, ix)]
                s = np.linalg.svd((block + block.T) / 2, compute_uv=False)
                spectra.append(
                    dict(
                        **label,
                        matrix=key,
                        channels=sub,
                        s1=s[0],
                        residual=np.linalg.norm(s[1:]),
                        rank1=s[0] ** 2 / (s @ s),
                    )
                )
        for key in ["K", "M", "C", "free"]:
            vals, w = modes(bundle[key])
            weights.append(
                dict(
                    **label,
                    basis=key,
                    value=vals[0],
                    overlap_K=(w[:, 0] @ basis[:, 0]) ** 2,
                    **{f"p{i}{j}": c for (i, j), c in zip(PAIRS, w[:, 0])},
                )
            )
        for key in ["swap", "no_diagonal"]:
            f = OUT / "transfer" / f"{area}_{v:+.2f}_{key}_0.04_288.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            x, y = np.array(r["source"]), np.array(r["response"])
            np.testing.assert_allclose(x, transfer_vector(area, v, key), atol=1e-10)
            applied.append(
                dict(
                    **label,
                    probe=key,
                    d_response=sums["d_direct"],
                    response=x @ y,
                    ratio=(x @ y) / sums["d_direct"],
                    fixed_d=(D @ y) / sums["d_direct"],
                    reverse=(x @ probes["d"][1]) / sums["d_direct"],
                    predicted=x @ k @ x,
                    shape=(x @ basis[:, 0]) ** 2,
                    vector_error=np.linalg.norm(y - k @ x) / np.linalg.norm(y),
                    max_trunc=r["discarded"],
                    N=r["N"],
                )
            )
        np.savez_compressed(
            OUT / f"{area}_{v:+.2f}.npz",
            **{s: m for s, m in bundle.items() if s != "rows"},
            eigenvalues=eig,
            vectors=basis,
        )
        # All filters use the same K for their scalar or small-matrix calibration.
        # An uncalibrated cross-endpoint prediction is also recorded separately.
        predictions = {"unsym": raw, "full": k, "other_full": orig}
        for key, m in [
            ("dynamic", k),
            ("static", bundle["M"]),
            ("cumulant", bundle["C"]),
            ("free", bundle["free"]),
            ("opposite", orig),
            ("d", np.outer(D, D)),
        ]:
            _, w = modes(m)
            for rank in [1] if key == "d" else [1, 2, 3]:
                p = w[:, :rank] @ w[:, :rank].T
                predictions[f"{key}{rank}"] = p @ k @ p
        # Same d-like calibration from a previous two-source energy experiment.
        # No entries of the target single-source K are used for these predictions.
        u = modes(orig)[1][:, 0]
        predictions["swap_energy"] = np.outer(u, u) * prev[area, v] / (D @ u) ** 2
        predictions["opposite_energy"] = orig * prev[area, v] / (D @ orig @ D)
        predictions["d_energy"] = np.outer(D, D) * prev[area, v]
        # A deliberately post hoc low-complexity description of the bond weights.
        simple = np.array([0, -3, 1, -1, 0, -1, 1, 0, -3, 0]) / np.sqrt(22)
        p = np.outer(simple, simple)
        predictions["simple"] = p @ k @ p
        for name, pred in predictions.items():
            results = errors(pred, probes)
            for row in results:
                details.append(dict(**label, model=name, **row))
            scores.append(
                dict(
                    **label,
                    model=name,
                    retained=1 - np.sum((k - pred) ** 2) / np.sum(k * k),
                    test_error=np.sqrt(
                        sum(r["squared_error"] for r in results)
                        / sum(r["squared_target"] for r in results)
                    ),
                )
            )
    save("summary.csv", summaries)
    save("weights.csv", weights)
    save("spectra.csv", spectra)
    if len(applied) == 8:
        save("transfer.csv", applied)
    save("scores.csv", scores)
    save("predictions.csv", details)
    totals = []
    for key in dict.fromkeys(r["model"] for r in details):
        group = [r for r in details if r["model"] == key]

        def score(g):
            return np.sqrt(
                sum(r["squared_error"] for r in g) / sum(r["squared_target"] for r in g)
            )

        totals.append(
            dict(
                model=key,
                relative_error=score(group),
                **{
                    name: score([r for r in group if r["probe"] == name])
                    for name in probes
                },
            )
        )
    save("pooled.csv", totals)


def sensitivity():
    checks = []
    for path in sorted((OUT / "sensitivity").glob("*.json")):
        rec = json.loads(path.read_text())
        x, y = map(np.array, (rec["source"], rec["response"]))
        checks.append(
            dict(
                area=rec["area"],
                v=rec["v"],
                eta=rec["eta"],
                chi=rec["chi"],
                probe=rec["key"],
                response=x @ y,
                d_detector=D @ y,
                discarded=rec["discarded"],
            )
        )
    if checks:
        save("sensitivity.csv", checks)


if __name__ == "__main__":
    baseline()
    evaluate()
    sensitivity()
