import sys, functools
sys.path.insert(0, ".")
from hq import cornerfilters as cf
near = float(sys.argv[1])
orig = cf.edges_at_many
cf.edges_at_many = functools.partial(orig, near=near)
import tests.corner_filters_sim as sim
print(f"===== edge must end within {near} px of the corner =====")
sim.main(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
