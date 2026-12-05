"""Copy make_solver from scratch/hubsolver.py into the given programs (between 'def make_solver' and 'def schedule')."""
import re, sys
src = open(__file__.replace("sync_solver.py", "hubsolver.py")).read()
a = src.index("def make_solver"); b = src.index('if __name__ == "__main__":')
solver = src[a:b].rstrip() + "\n"
solver = solver.replace("LP_IN_LEAF and ", "")
# drop trace hooks
solver = re.sub(r"\n            tr = TRACE is not None[^\n]*", "", solver)
solver = re.sub(r"\n                    if tr:\n                        print\([^\n]*", "", solver)
solver = re.sub(r"\n            if tr:\n                print\([^\n]*", "", solver)
assert "TRACE" not in solver and "LP_IN_LEAF" not in solver and "print(" not in solver
for p in sys.argv[1:]:
    s = open(p).read()
    i = s.index("def make_solver"); j = s.index("def schedule(")
    doc_end = s.index('"""', s.index('"""', i) + 3) + 3   # keep the program's docstring of make_solver
    head = s[i:doc_end]
    body = solver[solver.index(":\n") + 2:]
    s = s[:i] + head + "\n" + body + "\n\n" + s[j:]
    open(p, "w").write(s)
    print("synced", p)
