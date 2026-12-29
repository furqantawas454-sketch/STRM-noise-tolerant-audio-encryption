# Lyapunov spectrum at 20,000 random points of the key domain.
from common import *
from strm import *
rng = np.random.default_rng(6); n = 20000; PP = LO + (HI - LO) * rng.random((n, 5)); L = les_many(PP, rng.random((n, 6)), 2000, 200)
rows = [(rf"$\lambda_{j+1}$", *(fmt(v, 3) for v in (L[:, j].min(), L[:, j].mean(), L[:, j].max()))) for j in range(6)]
write_table("t_domain", "Lyapunov exponents at 20,000 random points of the key domain.", "tab:domain", ["Exponent", "Smallest", "Mean", "Largest"], rows, "lrrr", "2,000 steps per point after 200 warm-up steps.")
setnum(dom_n=n, dom_three=100 * (L[:, 2] > 0).mean(), dom_minl3=L[:, 2].min(), dom_sum=L[:, :3].sum(1).mean(), dom_maxsum=np.abs(L.sum(1)).max()); print(rows, L[:, 2].min(), L[:, :3].sum(1).mean())
