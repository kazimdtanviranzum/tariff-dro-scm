"""
make_assets.py — render the framework schematic (fig0) and equation PNGs used
in the manuscript. Equations are rendered with matplotlib mathtext at high DPI
on a transparent background.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RES = os.path.join(os.path.dirname(__file__), "..", "results")
EQ = os.path.join(RES, "eq")
os.makedirs(EQ, exist_ok=True)
plt.rcParams["mathtext.fontset"] = "cm"


def eq(name, latex, fontsize=18):
    fig = plt.figure(figsize=(0.01, 0.01))
    t = fig.text(0, 0, f"${latex}$", fontsize=fontsize)
    fig.canvas.draw()
    bb = t.get_window_extent()
    w, h = bb.width / fig.dpi, bb.height / fig.dpi
    plt.close(fig)
    fig = plt.figure(figsize=(w + 0.1, h + 0.1))
    fig.text(0.5, 0.5, f"${latex}$", fontsize=fontsize, ha="center", va="center")
    fig.savefig(os.path.join(EQ, name + ".png"), dpi=300, transparent=True,
                bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


EQUATIONS = {
    "ambiguity": r"\mathcal{U}(\varepsilon)=\{\,p\in\Delta_S:\ W_1(p,\hat{p})\leq\varepsilon\,\}",
    "dro_minmax": r"\min_{y,o,c,\,x\geq 0}\ \ F(y)+K(o,c)+\max_{p\in\mathcal{U}(\varepsilon)}\ \sum_{s\in\mathcal{S}} p_s\,C_s(x)",
    "cost_s": r"C_s(x)=\sum_{i\in\mathcal{I}}\sum_{k\in\mathcal{P}}\ell_{iks}\,x_{iks}+\pi\sum_{k\in\mathcal{P}}u_{ks}",
    "dual_obj": r"\min\ \ F(y)+K(o,c)+\sum_{s'\in\mathcal{S}}\hat{p}_{s'}\,\alpha_{s'}+\varepsilon\,\lambda",
    "dual_con": r"C_s(x)-\alpha_{s'}-\lambda\,d(s,s')\ \leq\ 0\qquad \forall\, s,s'\in\mathcal{S}",
    "demand": r"\sum_{i\in\mathcal{I}} x_{iks}+u_{ks}=D_k\qquad \forall\,k,s",
    "linking": r"x_{iks}\leq D_k\,y_i\qquad \forall\,i,k,s",
    "capacity": r"\sum_{k\in\mathcal{P}} x_{iks}\leq \mathrm{Cap}_i\qquad \forall\,i,s",
    "switching": r"o_i\geq y_i-y^0_i,\quad c_i\geq y^0_i-y_i,\quad o_i,c_i\geq 0",
    "fixedswitch": r"F(y)=H\sum_{i}f_i\,y_i,\qquad K(o,c)=\sum_i(\kappa^{o}_i o_i+\kappa^{c}_i c_i)",
    "entropy": r"\tilde{H}(\hat{p})=-\frac{1}{\log S}\sum_{s} \hat{p}_s\log \hat{p}_s\ \in[0,1]",
    "radius": r"\varepsilon=\varepsilon_{\min}+(\varepsilon_{\max}-\varepsilon_{\min})\,\tilde{H}(\hat{p})",
    "wasserstein": r"W_1(p,\hat{p})=\min_{\Pi\geq 0}\{\sum_{s,s'}\Pi_{ss'}d(s,s'):\ \sum_{s'}\Pi_{ss'}=p_s,\ \sum_{s}\Pi_{ss'}=\hat{p}_{s'}\}",
    "groundmetric": r"d(s,s')=\|\tau_s-\tau_{s'}\|_2",
    "evpi_vss": r"\mathrm{EVPI}=\mathrm{RP}-\mathrm{WS},\qquad \mathrm{VSS}=\mathrm{EEV}-\mathrm{RP}",
    "twostage": r"\min_{y\in\{0,1\}^{n},\,o,c\geq 0}\ \ F(y)+K(o,c)+\max_{p\in\mathcal{U}(\varepsilon)}\ \sum_{s\in\mathcal{S}} p_s\,Q_s(y)",
    "recourse": r"Q_s(y)=\min_{x,u\geq 0}\ \sum_{i\in\mathcal{I}}\sum_{k\in\mathcal{P}}\ell_{iks}\,x_{iks}+\pi\sum_{k\in\mathcal{P}}u_{ks}",
    "recourse_con": r"\mathrm{s.t.}\ \sum_{i} x_{iks}+u_{ks}=D_k,\quad x_{iks}\leq D_k\,y_i,\quad \sum_{k} x_{iks}\leq \mathrm{Cap}_i",
    "saa": r"Q^{\mathrm{SAA}}(y)=\sum_{s\in\mathcal{S}}\hat{p}_s\,Q_s(y)\quad(\varepsilon=0)",
}

for k, v in EQUATIONS.items():
    eq(k, v)


def framework():
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 66)

    def box(x, y, w, h, text, fc, fontsize=9.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2",
                                    fc=fc, ec="#33414d", lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, color="#16222b", wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=14, lw=1.4, color="#33414d"))

    # Module 1
    box(2, 44, 26, 12, "Tariff policy &\nnews text stream", "#eaf2f8")
    box(2, 26, 26, 12, "LLM / NLP extraction\n(structured signals:\nescalation, magnitude,\nbreadth, reliability)", "#d6e6f2")
    box(2, 6, 26, 14, "Belief model\n$\\hat{p}_t$ = regime distribution\n$\\varepsilon_t$ = ambiguity radius\n(radius modulation)", "#bcd6ea")
    ax.text(15, 63, "Module 1 — AI belief updating", ha="center", fontsize=10.5,
            fontweight="bold", color="#1b4965")

    # Module 2
    box(40, 34, 30, 16, "Wasserstein-DRO\nreconfiguration MILP\n$\\min\\,F(y)+K+\\max_{p\\in\\mathcal{U}(\\varepsilon_t)}\\mathbb{E}_p[C_s]$", "#f4e7d8")
    box(40, 12, 30, 14, "First-stage decision:\nactive lanes $y_t$,\nopen/close moves\n(switching costs, lead time)", "#efd9bf")
    ax.text(55, 63, "Module 2 — DRO reconfiguration", ha="center", fontsize=10.5,
            fontweight="bold", color="#9c6b1f")

    # World / rolling horizon
    box(80, 34, 18, 16, "Realized tariff\nregime $s_t$\n(true state)", "#e7efe9")
    box(80, 12, 18, 14, "Realized cost,\nservice level;\nincumbent rolls\nforward", "#d6e8dc")
    ax.text(89, 63, "Environment", ha="center", fontsize=10.5,
            fontweight="bold", color="#2a7d5f")

    arrow(15, 44, 15, 38)
    arrow(15, 26, 15, 20)
    arrow(28, 13, 40, 20)
    arrow(28, 14, 40, 40)
    arrow(55, 34, 55, 26)
    arrow(70, 42, 80, 42)
    arrow(70, 19, 80, 19)
    arrow(89, 34, 89, 26)
    # feedback loop
    ax.add_patch(FancyArrowPatch((80, 16), (28, 10), arrowstyle="-|>",
                 mutation_scale=14, lw=1.2, color="#7a6c5d",
                 connectionstyle="arc3,rad=0.25", linestyle=(0, (4, 3))))
    ax.text(54, 2.5, "rolling horizon: next period's signals update the belief",
            ha="center", fontsize=8.2, color="#7a6c5d", style="italic")

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig0_framework.png"), dpi=300,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


framework()
print("Wrote framework + %d equation images" % len(EQUATIONS))
print("eq dir:", os.path.abspath(EQ))
