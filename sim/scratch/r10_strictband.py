"""Round 10: strict checks (PP8-excluded, date split; r4_cand.strict) over the r5_cand optimizer start band.
  python r10_strictband.py <variant> [orig|ph]"""
import sys, io, contextlib
import r10_cand as RC
H, C, R5 = RC.H, RC.C, RC.R5
v = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else "orig"
cand = RC.VAR[v]()
R5.retarget(mode)
v1 = list(H.V1)
for W, e, beta in ((4.0, 0.9, 0.1), (8.0, 0.9, 0.1), (12.0, 0.9, 0.1), (8.0, 0.7, 0.1), (8.0, 0.9, 0.5)):
    H.V1[8], H.V1[5] = W, beta
    th0 = H.V1 + [e]
    print(f"{cand['name']}/{mode} W{W} e{e} b{beta}:", end=" ")
    sys.stdout.flush()
    orig = H.V1 + [0.9]
    with contextlib.redirect_stderr(io.StringIO()):
        # strict() starts from H.V1 + [0.9]; set dp_eff start through V1 copy
        C.strict(cand, th0)
H.V1[:] = v1
