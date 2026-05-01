import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import chi2

plt.rc('text', usetex=False)
plt.rc('font', family='serif')
plt.rc('font', size=14)


# --- Data (original Anderson et al) ---

Ggrad = (6.676e-11 - 6.672e-11) / (372.31 - 96.28)
UWup = 6.672e-11 + Ggrad * (249.17 - 96.28)
UWuperr = (316.94 - 249.17) * Ggrad

posgrad = (2015.0 - 1981.0) / (674.04 - 92.79)
positions = np.array([108.17, 365.87, 388.94, 425.48, 437.50, 452.08, 475.48, 492.79, 528.44, 552.61, 574.52, 649.52])
positions = positions - 92.79
Gs   = np.array([6.67248e-11, 6.67398e-11, 6.67228e-11, 6.674255e-11, 6.67559e-11, UWup,    6.67387e-11, 6.67234e-11, 6.674252e-11, 6.67554e-11, 6.67349e-11, 6.67191e-11])
errs = np.array([0.00043e-11, 0.00070e-11, 0.00087e-11, 0.000092e-11, 0.00027e-11, UWuperr, 0.00027e-11, 0.00014e-11, 0.000120e-11, 0.00016e-11, 0.00018e-11, 0.00099e-11])
years = positions * posgrad
N = len(Gs)


def model_sin(t, mu, A, P, phi):
    return mu + A * np.sin(phi + 2 * np.pi * t / P)


def print_metrics(label, params_dict, chi_sq, dof):
    chi_sq_red = chi_sq / dof
    p_value = 1 - chi2.cdf(chi_sq, dof)
    print(f"\n===== {label} =====")
    for k, v in params_dict.items():
        print(f"  {k:20s} = {v:.6e}")
    print(f"  {'Chi-square':20s} = {chi_sq:.4f}")
    print(f"  {'Degrees of freedom':20s} = {dof}")
    print(f"  {'Reduced chi-square':20s} = {chi_sq_red:.4f}")
    print(f"  {'p-value':20s} = {p_value:.4e}")
    return chi_sq_red, p_value


# ============================================================
# H1: Constant model  G(t) = mu
# ============================================================

w = 1.0 / errs**2
mu_h1 = np.sum(w * Gs) / np.sum(w)
chi_h1 = np.sum(((Gs - mu_h1) / errs)**2)

red_h1, p_h1 = print_metrics("CASE H1", {"mu_G": mu_h1}, chi_h1, N - 1)

fig = plt.figure(figsize=(10, 6))
plt.errorbar(years, Gs, yerr=errs, fmt='bo', capsize=4, label='Data')
plt.axhline(mu_h1, color='red', lw=2, label='Best-fit constant')
plt.xlabel("Time (years from 1981)")
plt.ylabel("G")
plt.title("Case H1: Constant Fit")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('h1_constant.svg')


# ============================================================
# H2: Constant + unknown systematic noise  G(t) = mu, var = sigma_y^2 + sigma_sys^2
# ============================================================

def neg_loglike_h2(params):
    mu, sigma_sys = params
    if sigma_sys < 0:
        return np.inf
    var = errs**2 + sigma_sys**2
    return 0.5 * np.sum(((Gs - mu)**2) / var + np.log(2 * np.pi * var))

res_h2 = minimize(neg_loglike_h2, x0=[mu_h1, 1e-14], method='Nelder-Mead')
mu_h2, sig_h2 = res_h2.x

var_h2 = errs**2 + sig_h2**2
chi_h2 = np.sum((Gs - mu_h2)**2 / var_h2)

red_h2, p_h2 = print_metrics("CASE H2", {"mu_G": mu_h2, "sigma_sys": sig_h2}, chi_h2, N - 2)

fig = plt.figure(figsize=(10, 6))
plt.errorbar(years, Gs, yerr=errs, fmt='bo', capsize=4, label='Data')
plt.axhline(mu_h2, color='orange', lw=2, label='Best-fit H2')
plt.fill_between([years.min(), years.max()], mu_h2 - sig_h2, mu_h2 + sig_h2,
                 color='gold', alpha=0.3, label='Systematic band')
plt.xlabel("Time (years from 1981)")
plt.ylabel("G")
plt.title("Case H2: Constant + Systematic Noise")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('h2_systematic.svg')


# ============================================================
# H3: Sinusoid  G(t) = mu + A sin(phi + 2pi t/P), grid search P in [3, 9]
# ============================================================

P_grid = np.linspace(3.0, 9.0, 5000)

def chisq_h3_fixedP(params, P):
    mu, A, phi = params
    pred = model_sin(years, mu, A, P, phi)
    return np.sum(((Gs - pred) / errs)**2)

best_chi_h3 = np.inf
best_params_h3 = None

for P in P_grid:
    res = minimize(chisq_h3_fixedP, x0=[np.mean(Gs), 1e-14, 0.0], args=(P,), method='Nelder-Mead')
    if res.fun < best_chi_h3:
        best_chi_h3 = res.fun
        best_params_h3 = [res.x[0], res.x[1], P, res.x[2]]

mu_h3, A_h3, P_h3, phi_h3 = best_params_h3
chi_h3 = best_chi_h3

red_h3, p_h3 = print_metrics("CASE H3",
    {"mu_G": mu_h3, "A": A_h3, "Period (yr)": P_h3, "phi0": phi_h3},
    chi_h3, N - 4)

tt = np.linspace(years.min(), years.max(), 500)

fig = plt.figure(figsize=(10, 6))
plt.errorbar(years, Gs, yerr=errs, fmt='bo', capsize=4, label='Data')
plt.plot(tt, model_sin(tt, mu_h3, A_h3, P_h3, phi_h3), 'k-', lw=2, label='H3 best-fit')
plt.xlabel("Years from 1981")
plt.ylabel("G")
plt.title("Case H3: Sinusoid (Grid Search)")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('h3_sinusoid.svg')


# ============================================================
# H4: Sinusoid + systematic noise, grid search P in [3, 9]
# var = sigma_y^2 + sigma_sys^2
# ============================================================

def nll_h4_fixedP(params, P):
    mu, A, phi, sigma_sys = params
    if sigma_sys < 0:
        return np.inf
    pred = model_sin(years, mu, A, P, phi)
    var = errs**2 + sigma_sys**2
    return 0.5 * np.sum(((Gs - pred)**2) / var + np.log(2 * np.pi * var))

best_nll_h4 = np.inf
best_params_h4 = None

for P in P_grid:
    res = minimize(nll_h4_fixedP, x0=[np.mean(Gs), 1e-14, 0.0, 1e-14], args=(P,), method='Nelder-Mead')
    if res.fun < best_nll_h4:
        best_nll_h4 = res.fun
        best_params_h4 = [res.x[0], res.x[1], P, res.x[2], res.x[3]]

mu_h4, A_h4, P_h4, phi_h4, sig_h4 = best_params_h4

pred_h4 = model_sin(years, mu_h4, A_h4, P_h4, phi_h4)
var_h4 = errs**2 + sig_h4**2
chi_h4 = np.sum((Gs - pred_h4)**2 / var_h4)

red_h4, p_h4 = print_metrics("CASE H4",
    {"mu_G": mu_h4, "A": A_h4, "Period (yr)": P_h4, "phi0": phi_h4, "sigma_sys": sig_h4},
    chi_h4, N - 5)

fig = plt.figure(figsize=(10, 6))
plt.errorbar(years, Gs, yerr=errs, fmt='bo', capsize=4, label='Data')
plt.plot(tt, model_sin(tt, mu_h4, A_h4, P_h4, phi_h4), 'r-', lw=2, label='H4 best-fit')
plt.fill_between([years.min(), years.max()], mu_h4 - sig_h4, mu_h4 + sig_h4,
                 color='gold', alpha=0.15, label='Systematic band')
plt.xlabel("Years from 1981")
plt.ylabel("G")
plt.title("Case H4: Sinusoid + Systematic Noise")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('h4_sinusoid_sys.svg')


# ============================================================
# Combined overlay plot
# ============================================================

fig = plt.figure(figsize=(12, 6))
plt.errorbar(years, Gs, yerr=errs, fmt='bo', capsize=4, label='Data')
plt.axhline(mu_h1, color='red', lw=1, ls=':', label='H1')
plt.axhline(mu_h2, color='orange', lw=1, ls='--', label='H2')
plt.plot(tt, model_sin(tt, mu_h3, A_h3, P_h3, phi_h3), 'k-', lw=2, label='H3')
plt.plot(tt, model_sin(tt, mu_h4, A_h4, P_h4, phi_h4), 'r--', lw=2, label='H4')
plt.xlabel("Years from 1981")
plt.ylabel("G")
plt.title("All Hypotheses: Original Data")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('all_hypotheses.svg')


# ============================================================
# Summary
# ============================================================

print("\n===== SUMMARY =====")
print(f"  H1 : red chi2 = {red_h1:.4f},  p = {p_h1:.4e}")
print(f"  H2 : red chi2 = {red_h2:.4f},  p = {p_h2:.4e}")
print(f"  H3 : red chi2 = {red_h3:.4f},  p = {p_h3:.4e}")
print(f"  H4 : red chi2 = {red_h4:.4f},  p = {p_h4:.4e}")


# ============================================================
# AIC / BIC model comparison
# H2 has 2 params (mu, sigma_sys), H3 has 4 params (mu, A, P, phi)
# AIC = 2k + chi2 (using NLL form), BIC = k*ln(N) + chi2
# Lower is better. If H2 wins, periodicity is not justified.
# ============================================================

nll_h1 = 0.5 * np.sum(((Gs - mu_h1) / errs)**2 + np.log(2 * np.pi * errs**2))
nll_h2 = 0.5 * np.sum((Gs - mu_h2)**2 / (errs**2 + sig_h2**2) + np.log(2 * np.pi * (errs**2 + sig_h2**2)))
nll_h3 = 0.5 * np.sum(((Gs - model_sin(years, mu_h3, A_h3, P_h3, phi_h3)) / errs)**2 + np.log(2 * np.pi * errs**2))
nll_h4 = 0.5 * np.sum((Gs - model_sin(years, mu_h4, A_h4, P_h4, phi_h4))**2 / (errs**2 + sig_h4**2) + np.log(2 * np.pi * (errs**2 + sig_h4**2)))

k_vals = {1: 1, 2: 2, 3: 4, 4: 5}
nll_vals = {1: nll_h1, 2: nll_h2, 3: nll_h3, 4: nll_h4}

print("\n===== AIC / BIC MODEL COMPARISON =====")
print(f"  {'Model':8s} {'k':>3s} {'NLL':>12s} {'AIC':>12s} {'BIC':>12s}")
for h in [1, 2, 3, 4]:
    k = k_vals[h]
    nll = nll_vals[h]
    aic = 2 * k + 2 * nll
    bic = k * np.log(N) + 2 * nll
    print(f"  H{h:1d}       {k:3d} {nll:12.2f} {aic:12.2f} {bic:12.2f}")

print("\n  Lower AIC/BIC = preferred model.")
print("  If H2 beats H3, the sinusoid is not justified over simple systematic noise.")


# ============================================================
# Permutation test: is the PERIODIC SHAPE special?
#
# The right question: given that temporal variation exists,
# does the sinusoidal fit have a sharper peak in the chi2-vs-P
# profile than you'd expect from random data?
#
# Metric: peak sharpness = chi2_median(P) - chi2_best(P)
# i.e. how much better the best period is vs typical periods.
# Shuffle G values, recompute, and compare.
# ============================================================

P_grid_perm = np.linspace(3.0, 9.0, 300)

def chi2_profile(y, e, t, P_grid):
    profile = np.zeros(len(P_grid))
    best_chi = np.inf
    best_pars = None
    for idx, P in enumerate(P_grid):
        def obj(params, P=P):
            mu, A, phi = params
            pred = mu + A * np.sin(phi + 2 * np.pi * t / P)
            return np.sum(((y - pred) / e)**2)
        res = minimize(obj, x0=[np.mean(y), 1e-14, 0.0], method='Nelder-Mead',
                       options={'maxiter': 3000})
        profile[idx] = res.fun
        if res.fun < best_chi:
            best_chi = res.fun
            best_pars = [res.x[0], res.x[1], P, res.x[2]]
    return profile, best_pars, best_chi

# Real data profile
profile_real, _, chi3_real_perm = chi2_profile(Gs, errs, years, P_grid_perm)
sharpness_real = np.median(profile_real) - chi3_real_perm

Nperm = 20
rng = np.random.default_rng(42)
sharpness_perm = []
bestP_perm = []

for i in range(Nperm):
    idx = rng.permutation(N)
    y_shuf = Gs[idx]
    e_shuf = errs[idx]

    prof_s, pars_s, chi3_s = chi2_profile(y_shuf, e_shuf, years, P_grid_perm)
    sharp_s = np.median(prof_s) - chi3_s
    sharpness_perm.append(sharp_s)
    bestP_perm.append(pars_s[2])
    print(f"  Permutation {i+1:2d}/{Nperm}: peak sharpness = {sharp_s:.4f}, best P = {pars_s[2]:.4f}")

sharpness_perm = np.array(sharpness_perm)
bestP_perm = np.array(bestP_perm)

p_emp = np.mean(sharpness_perm >= sharpness_real)

print(f"\n===== PERMUTATION TEST (PEAK SHARPNESS) =====")
print(f"  Real peak sharpness (median chi2 - best chi2)  = {sharpness_real:.4f}")
print(f"  Shuffled mean sharpness                        = {np.mean(sharpness_perm):.4f}")
print(f"  Shuffled max sharpness                         = {np.max(sharpness_perm):.4f}")
print(f"  Permutations                                   = {Nperm}")
print(f"  Empirical p-value                              = {p_emp:.4f}")
if p_emp > 0.05:
    print("  --> Periodic peak is NOT significant: shuffled data produces similar spikes.")
else:
    print("  --> Periodic peak IS significant at 5% level.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(P_grid_perm, profile_real, 'b-', lw=1.5, label='Real data')
axes[0].axhline(np.median(profile_real), color='b', ls=':', alpha=0.5)
for i in range(min(5, Nperm)):
    idx = rng.permutation(N)
    prof_ex, _, _ = chi2_profile(Gs[idx], errs[idx], years, P_grid_perm)
    axes[0].plot(P_grid_perm, prof_ex, '-', alpha=0.3, lw=0.8)
axes[0].set_xlabel('Period (years)')
axes[0].set_ylabel(r'$\chi^2$')
axes[0].set_title(r'$\chi^2$ Profile vs Period')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].hist(sharpness_perm, bins=12, alpha=0.7, edgecolor='k', label='Shuffled')
axes[1].axvline(sharpness_real, color='r', lw=2, ls='--', label=f'Real data ({sharpness_real:.1f})')
axes[1].set_xlabel('Peak sharpness (median $\\chi^2$ $-$ best $\\chi^2$)')
axes[1].set_ylabel('Count')
axes[1].set_title(f'Permutation Test (p = {p_emp:.2f})')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig('permutation_sharpness.svg')

fig = plt.figure(figsize=(10, 5))
plt.hist(bestP_perm, bins=12, alpha=0.7, edgecolor='k', label='Shuffled')
plt.axvline(P_h3, color='r', lw=2, ls='--', label=f'Real data ({P_h3:.2f} yr)')
plt.xlabel('Best-fit Period (years)')
plt.ylabel('Count')
plt.title('Best Periods Found Under Null (Shuffled Data)')
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('permutation_best_periods.svg')
