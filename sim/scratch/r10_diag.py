"""Round 10: per run, replica-0 forward phase (clean target, r5_phases.json Tf) vs v3.1 (phase theta compute):
binding cycle, period error, and for window-bound phases the implied in-flight bytes per TCP connection."""
import json, os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import r3_data as R
import r5_resid as RR
SS = R.SS
HERE = os.path.dirname(os.path.abspath(__file__))
PH = json.load(open(os.path.join(HERE, "r5_phases.json")))
TH = list(json.load(open(os.path.join(R.ROOT, "sim", "theta_v31_phase.json"))).values())
MiB = 1 << 20; A = SS.ACT_BYTES


def rows():
    out = []
    for dd in R.DATA:
        sp = dd["spec"]
        if sp.delay is None or sp.pp == 1:
            continue
        r0 = [r for r in RR.phase_rows(sp, TH) if r["d"] == 0 and r["ph"] == "F"][0]
        Tf = float(np.mean(PH[dd["tag"]]["Tf"]))
        Pm = (Tf - r0["fill"]) / (sp.M - 1)
        c = 2 if sp.pp <= 4 else 1
        dl = np.array(r0["dl"]) / 1e3; bw = np.array(r0["bw"]) * 1e9 / 8
        h = int(np.argmax(2 * dl / (4.5 * MiB * c)))
        w_impl = A * 2 * dl[h] / Pm / c / MiB
        out.append(dict(tag=dd["tag"], S=sp.pp, D=sp.dp, bind=r0["bind"], Pm=Pm, Pv=r0["P"], err=Pm / r0["P"] - 1,
                        d=dl[h] * 1e3, B=bw[h] * 8 / 1e9, bdp=bw[h] * 2 * dl[h] / MiB / c, w_impl=w_impl,
                        Tf=Tf, Tv=r0["T"]))
    return out


if __name__ == "__main__":
    for r in sorted(rows(), key=lambda r: (r["bind"], r["S"], r["tag"])):
        print(f"{r['tag']:32s} S{r['S']} D{r['D']} bind {r['bind']:6s} P meas {1e3*r['Pm']:6.1f} v31 {1e3*r['Pv']:6.1f} "
              f"({100*r['err']:+5.1f}%)  max-RTT hop d {r['d']:5.1f} ms B {r['B']:5.2f} BDP/conn {r['bdp']:5.1f} MiB "
              f"w_impl/conn {r['w_impl']:4.2f}  phase {r['Tf']:.2f}/{r['Tv']:.2f}")
