import sys
import numpy as np
import matplotlib.pyplot as plt

MATERIALS = {
    "concrete": dict(E=30e9,  rho=2400, A=0.9,  I=0.15,   c=0.6, extra=0,    L=20, load=200e3, v=15, zeta=0.03),
    "steel":    dict(E=200e9, rho=7850, A=0.08, I=0.05,   c=0.5, extra=3000, L=20, load=200e3, v=15, zeta=0.01),
    "timber":   dict(E=11e9,  rho=600,  A=0.24, I=0.0128, c=0.4, extra=400,  L=8,  load=50e3,  v=8,  zeta=0.03),
}
FS = 400
STRAIN_LIMITS = {"concrete": (150, 250), "steel": (625, 825), "timber": (700, 1100)}
NAMES = ["NORMAL", "WARNING", "DANGER"]

def theory_f1(p):
    m = p["rho"] * p["A"] + p["extra"]
    return np.pi / (2 * p["L"] ** 2) * np.sqrt(p["E"] * p["I"] / m)

def simulate(p, damage, seed, T=12.0, dt=5e-4, nmodes=3):
    rng = np.random.default_rng(seed)
    EI = p["E"] * (1 - damage) * p["I"]
    m = p["rho"] * p["A"] + p["extra"]
    L, P, v, z = p["L"], p["load"], p["v"], p["zeta"]
    k = np.arange(1, nmodes + 1) * np.pi / L
    w = k ** 2 * np.sqrt(EI / m)
    q = np.zeros(nmodes)
    qd = np.zeros(nmodes)
    stride = int(round(1 / (FS * dt)))
    rec = []

    for i in range(int(T / dt)):
        t = i * dt
        F = (2 * P / (m * L)) * np.sin(k * v * t) if t < L / v else 0.0
        qdd = F - 2 * z * w * qd - w ** 2 * q
        qd += qdd * dt
        q += qd * dt
        if i % stride == 0:
            rec.append(np.concatenate([[t], q, qdd]))

    rec = np.array(rec)
    t, Q, Acc = rec[:, 0], rec[:, 1:1 + nmodes], rec[:, 1 + nmodes:]
    n = t.size

    defl = Q @ np.sin(k * L / 2) * 1e3 + rng.normal(0, 0.05, n)
    acc = Acc @ np.sin(k * 0.35 * L) + rng.normal(0, 0.005, n)
    eps = p["c"] * (Q @ (k ** 2 * np.sin(k * L / 2))) * 1e6 + rng.normal(0, 2, n)
    rot = np.degrees(Q @ k) + rng.normal(0, 0.001, n)
    return dict(t=t, defl=defl, acc=acc, eps=eps, rot=rot)

def dominant_freq(res, p, f_th):
    free = res["acc"][res["t"] > p["L"] / p["v"]]
    free = free - free.mean()
    mag = np.abs(np.fft.rfft(free * np.hanning(free.size), 2 ** 16))
    f = np.fft.rfftfreq(2 ** 16, 1 / FS)
    band = (f > 0.5 * f_th) & (f < 1.3 * f_th)
    return f[band][np.argmax(mag[band])], f, mag

def level(value, warn, danger):
    return 2 if value >= danger else 1 if value >= warn else 0

def main():
    # Interactive prompt if double-clicked without CLI arguments
    if len(sys.argv) > 1 and sys.argv[1] in MATERIALS:
        name = sys.argv[1]
    else:
        choice = input("Select bridge material [concrete | steel | timber] (default: concrete): ").strip().lower()
        name = choice if choice in MATERIALS else "concrete"

    p = MATERIALS[name]
    f_th = theory_f1(p)
    limit = p["L"] * 1000 / 800
    sw, sd = STRAIN_LIMITS[name]
    damages = [0.0, 0.1, 0.2, 0.3, 0.5]
    runs = []

    for i, d in enumerate(damages):
        r = simulate(p, d, seed=i + 1)
        r["f1"], r["freq"], r["mag"] = dominant_freq(r, p, f_th)
        r["pk_defl"], r["pk_eps"] = r["defl"].max(), r["eps"].max()
        runs.append(r)

    base = runs[0]
    print(f"\n{name.upper()}  span {p['L']} m  | beam-theory f1 = {f_th:.2f} Hz  | limit L/800 = {limit:.1f} mm")
    print("Stiffness loss | f1 (Hz) | f drop % | peak defl (mm) | defl x | peak strain (ue) | STATUS")
    for d, r in zip(damages, runs):
        r["df"] = (base["f1"] - r["f1"]) / base["f1"] * 100
        r["dr"] = r["pk_defl"] / base["pk_defl"]
        r["er"] = r["pk_eps"] / base["pk_eps"]
        r["status"] = max(
            level(r["df"], 5, 10),
            level(r["pk_defl"], 0.75 * limit, limit),
            level(r["pk_eps"], sw, sd),
        )
        print(f"{d*100:10.0f} %   | {r['f1']:7.2f} | {r['df']:8.1f} | {r['pk_defl']:14.2f} | "
              f"{r['dr']:6.2f} | {r['pk_eps']:16.0f} | {NAMES[r['status']]}")

    h, dm = runs[0], runs[3]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].plot(h["t"], h["defl"], label="healthy")
    ax[0, 0].plot(dm["t"], dm["defl"], label="30% stiffness loss")
    ax[0, 0].set_title("Midspan deflection (mm)")
    ax[0, 0].legend()

    ax[0, 1].plot(h["t"], h["acc"], lw=0.7, label="healthy")
    ax[0, 1].plot(dm["t"], dm["acc"], lw=0.7, label="30% stiffness loss")
    ax[0, 1].set_title("Acceleration (m/s²)")
    ax[0, 1].legend()

    for r, lab in ((h, "healthy"), (dm, "30% loss")):
        sel = r["freq"] < 2 * f_th
        ax[1, 0].plot(r["freq"][sel], r["mag"][sel] / r["mag"].max(), label=f"{lab}: {r['f1']:.2f} Hz")
    ax[1, 0].set_title("Spectrum: the peak moves left when stiffness drops")
    ax[1, 0].set_xlabel("Hz")
    ax[1, 0].legend()

    ax[1, 1].plot([d * 100 for d in damages], [r["df"] for r in runs], "o-", label="frequency drop %")
    ax[1, 1].plot([d * 100 for d in damages], [(r["dr"] - 1) * 100 for r in runs], "s-", label="deflection increase %")
    ax[1, 1].axhline(5, color="gold", ls="--")
    ax[1, 1].axhline(10, color="red", ls="--")
    ax[1, 1].set_title("Which indicator reacts first?")
    ax[1, 1].set_xlabel("Stiffness loss (%)")
    ax[1, 1].legend()

    plt.tight_layout()
    plt.savefig("bridge_simulation.png", dpi=120)
    print("\nSaved bridge_simulation.png")
    plt.show()

if __name__ == "__main__":
    main()
