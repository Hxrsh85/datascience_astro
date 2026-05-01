import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import chi2
import calendar
import datetime

plt.rc('text', usetex=False)
plt.rc('font', family='serif')
plt.rc('font', size=14)


# --- Schlamminger et al time-corrected data ---

dates = ["19Sep1980", "9Jun1990", "15Mar1996", "9Sep1997", "29Mar2000",
         "2Nov2000", "6Mar2001", "21Aug2001", "11Jul2002", "28May2004",
         "20Apr2007", "27Oct2008", "25Oct2007", "23Oct2000", "18Apr2002",
         "26Apr2006", "8Jul2013"]

Gs = np.array([6.6726, 6.6729, 6.674, 6.6723, 6.674255,
               6.67559, 6.67422, 6.67425, 6.67387, 6.67234,
               6.67352, 6.67346, 6.67554, 6.67435, 6.67408,
               6.67455, 6.67191]) * 1e-11

errs = np.array([0.0005, 0.0005, 0.0007, 0.0009, 0.000092,
                 0.00027, 0.00098, 0.00012, 0.00027, 0.00014,
                 0.00019, 0.00021, 0.00016, 0.0001, 0.00015,
                 0.00013, 0.00099]) * 1e-11

# Time uncertainties (20% of observational window, in years)
timeserrs = np.array([8.4, 767.0, 30.2, 14.4, 7.8, 15.0, 33.6, 4.2,
                      45.0, 5.0, 12.0, 7.8, 27.6, 7.6, 9.6, 7.2, 1.4]) / 365.25

datestr = [datetime.datetime.strptime(d, "%d%b%Y") for d in dates]
utctime = np.array([calendar.timegm(d.utctimetuple()) for d in datestr])
epochstr = datetime.datetime.strptime("1Jan1981", "%d%b%Y")
utcepoch = calendar.timegm(epochstr.utctimetuple())
years = (utctime - utcepoch) / (365.25 * 86400.0)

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
plt.errorbar(years, Gs, yerr=errs, xerr=timeserrs, fmt='go', capsize=4, label='Data')
plt.axhline(mu_h1, color='red', lw=2, label='Best-fit constant')
plt.xlabel("Years since 1981")
plt.ylabel("G")
plt.title("Case H1: Constant Fit (Time-Corrected Data)")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('tc_h1_constant.svg')


# ============================================================
# H2: Constant + systematic noise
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
plt.errorbar(years, Gs, yerr=errs, xerr=timeserrs, fmt='go', capsize=4, label='Data')
plt.axhline(mu_h2, color='orange', lw=2, label='Best-fit H2')
plt.fill_between([years.min(), years.max()], mu_h2 - sig_h2, mu_h2 + sig_h2,
                 color='gold', alpha=0.3, label='Systematic band')
plt.xlabel("Years since 1981")
plt.ylabel("G")
plt.title("Case H2: Constant + Systematic (Time-Corrected Data)")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('tc_h2_systematic.svg')


# ============================================================
# H3: Sinusoid with propagated time uncertainty, grid search P in [3, 9]
# sigma_net^2 = sigma_y^2 + (dy/dt)^2 * sigma_t^2
# dy/dt = A * cos(phi + 2pi*t/P) * (2pi/P)
# ============================================================

P_grid = np.linspace(3.0, 9.0, 5000)

def chisq_h3_time(params, P):
    mu, A, phi = params
    if P <= 0:
        return np.inf
    phase = phi + 2 * np.pi * years / P
    pred = mu + A * np.sin(phase)
    dydt = A * np.cos(phase) * (2 * np.pi / P)
    sigma_net = np.sqrt(errs**2 + (dydt**2) * (timeserrs**2))
    return np.sum(((Gs - pred) / sigma_net)**2)

best_chi_h3 = np.inf
best_params_h3 = None

for P in P_grid:
    res = minimize(chisq_h3_time, x0=[np.mean(Gs), 1.5e-14, 0.0], args=(P,),
                   method='Nelder-Mead', options={'maxiter': 10000})
    if res.fun < best_chi_h3:
        best_chi_h3 = res.fun
        best_params_h3 = [res.x[0], res.x[1], P, res.x[2]]

mu_h3, A_h3, P_h3, phi_h3 = best_params_h3
chi_h3 = best_chi_h3

red_h3, p_h3 = print_metrics("CASE H3 (TIME-CORRECTED)",
    {"mu_G": mu_h3, "A": A_h3, "Period (yr)": P_h3, "phi0": phi_h3},
    chi_h3, N - 4)

tt = np.linspace(years.min() - 1, years.max() + 1, 600)

fig = plt.figure(figsize=(10, 6))
plt.errorbar(years, Gs, yerr=errs, xerr=timeserrs, fmt='go', capsize=4, label='Data')
plt.plot(tt, model_sin(tt, mu_h3, A_h3, P_h3, phi_h3), 'k-', lw=2, label='H3 best-fit')
plt.xlabel("Years since 1981")
plt.ylabel("G")
plt.title("Case H3: Sinusoid + Time Error (Grid Search)")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('tc_h3_sinusoid.svg')


# ============================================================
# H4: Sinusoid + systematic + propagated time error, grid search P in [3, 9]
# var = sigma_y^2 + (dy/dt)^2 * sigma_t^2 + sigma_sys^2
# ============================================================

def nll_h4_time(params, P):
    mu, A, phi, sigma_sys = params
    if P <= 0 or sigma_sys < 0:
        return np.inf
    phase = phi + 2 * np.pi * years / P
    pred = mu + A * np.sin(phase)
    dydt = A * np.cos(phase) * (2 * np.pi / P)
    var = errs**2 + (dydt**2) * (timeserrs**2) + sigma_sys**2
    return 0.5 * np.sum(((Gs - pred)**2) / var + np.log(2 * np.pi * var))

best_nll_h4 = np.inf
best_params_h4 = None

for P in P_grid:
    res = minimize(nll_h4_time, x0=[np.mean(Gs), 1.5e-14, 0.0, 1e-14], args=(P,),
                   method='Nelder-Mead', options={'maxiter': 15000})
    if res.fun < best_nll_h4:
        best_nll_h4 = res.fun
        best_params_h4 = [res.x[0], res.x[1], P, res.x[2], res.x[3]]

mu_h4, A_h4, P_h4, phi_h4, sig_h4 = best_params_h4

# Compute chi-square for reporting
phase_h4 = phi_h4 + 2 * np.pi * years / P_h4
pred_h4 = mu_h4 + A_h4 * np.sin(phase_h4)
dydt_h4 = A_h4 * np.cos(phase_h4) * (2 * np.pi / P_h4)
sigma_net_h4 = np.sqrt(errs**2 + (dydt_h4**2) * (timeserrs**2) + sig_h4**2)
chi_h4 = np.sum(((Gs - pred_h4) / sigma_net_h4)**2)

red_h4, p_h4 = print_metrics("CASE H4 (TIME-CORRECTED)",
    {"mu_G": mu_h4, "A": A_h4, "Period (yr)": P_h4, "phi0": phi_h4, "sigma_sys": sig_h4},
    chi_h4, N - 5)

fig = plt.figure(figsize=(10, 6))
plt.errorbar(years, Gs, yerr=errs, xerr=timeserrs, fmt='go', capsize=4, label='Data')
plt.plot(tt, model_sin(tt, mu_h4, A_h4, P_h4, phi_h4), 'r-', lw=2, label='H4 best-fit')
plt.xlabel("Years since 1981")
plt.ylabel("G")
plt.title("Case H4: Sinusoid + Systematic + Time Error")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('tc_h4_sinusoid_sys.svg')


# ============================================================
# Combined overlay plot
# ============================================================

fig = plt.figure(figsize=(12, 6))
plt.errorbar(years, Gs, yerr=errs, xerr=timeserrs, fmt='go', capsize=3, label='Data')
plt.axhline(mu_h1, color='red', lw=1, ls=':', label='H1')
plt.axhline(mu_h2, color='orange', lw=1, ls='--', label='H2')
plt.plot(tt, model_sin(tt, mu_h3, A_h3, P_h3, phi_h3), 'k-', lw=2, label='H3')
plt.plot(tt, model_sin(tt, mu_h4, A_h4, P_h4, phi_h4), 'r--', lw=2, label='H4')
plt.xlabel("Years since 1981")
plt.ylabel("G")
plt.title("All Hypotheses: Time-Corrected Data")
plt.legend()
plt.grid(True, alpha=0.3)
fig.savefig('tc_all_hypotheses.svg')


# ============================================================
# Summary
# ============================================================

print("\n===== SUMMARY =====")
print(f"  H1 : red chi2 = {red_h1:.4f},  p = {p_h1:.4e}")
print(f"  H2 : red chi2 = {red_h2:.4f},  p = {p_h2:.4e}")
print(f"  H3 : red chi2 = {red_h3:.4f},  p = {p_h3:.4e}")
print(f"  H4 : red chi2 = {red_h4:.4f},  p = {p_h4:.4e}")
