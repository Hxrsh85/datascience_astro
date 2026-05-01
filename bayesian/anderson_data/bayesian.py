import matplotlib.pyplot as pl
import numpy as np

pl.rc('text', usetex=False)
pl.rc('font', family='serif')
pl.rc('font', size=14)


def pmodel(A, P, phi0, tepoch, muG, t):
    # G(t) = muG + A * sin(2pi(t - tepoch)/P + phi0)
    return muG + A * np.sin(2.0 * np.pi * (t - tepoch) / P + phi0)


def logtrapz(logf, dx):
    # Trapezoidal integration in log-space (log-sum-exp trick)
    lmax = np.max(logf)
    f = np.exp(logf - lmax)
    return np.log(np.sum(0.5 * (f[:-1] + f[1:]) * dx)) + lmax


def logLtime(Gs, years, errs, sigmasys, timeserrs, A, P, phi0, muG, tepoch, terrsig1, terrsig2):
    # Log-likelihood marginalised over Gaussian time uncertainties
    N = len(Gs)
    total_var = errs**2 + sigmasys**2
    logL = 0.0
    ntime = 8
    for i in range(N):
        tmin = years[i] - terrsig1 * timeserrs[i]
        tmax = years[i] + terrsig2 * timeserrs[i]
        if abs(tmax - tmin) < 1e-30:
            model = muG + A * np.sin(2.0 * np.pi * (years[i] - tepoch) / P + phi0)
            logL += -0.5 * ((Gs[i] - model)**2 / total_var[i] + np.log(2.0 * np.pi * total_var[i]))
        else:
            tgrid = np.linspace(tmin, tmax, ntime)
            logprior_t = -0.5 * ((tgrid - years[i]) / timeserrs[i])**2 - np.log(timeserrs[i] * np.sqrt(2.0 * np.pi))
            loglike_t = np.zeros(ntime)
            for j in range(ntime):
                model = muG + A * np.sin(2.0 * np.pi * (tgrid[j] - tepoch) / P + phi0)
                loglike_t[j] = -0.5 * ((Gs[i] - model)**2 / total_var[i] + np.log(2.0 * np.pi * total_var[i])) + logprior_t[j]
            logL += logtrapz(loglike_t, np.diff(tgrid))
    return logL


# --- Data ---

Ggrad = (6.676e-11 - 6.672e-11) / (372.31 - 96.28)
UWup = 6.672e-11 + Ggrad * (249.17 - 96.28)
UWuperr = (316.94 - 249.17) * Ggrad

posgrad = (2015.0 - 1981.0) / (674.04 - 92.79)
positions = np.array([108.17, 365.87, 388.94, 425.48, 437.50, 452.08, 475.48, 492.79, 528.44, 552.61, 574.52, 649.52])
positions = positions - 92.79
Gs   = np.array([6.67248e-11, 6.67398e-11, 6.67228e-11, 6.674255e-11, 6.67559e-11, UWup,    6.67387e-11, 6.67234e-11, 6.674252e-11, 6.67554e-11, 6.67349e-11, 6.67191e-11])
errs = np.array([0.00043e-11, 0.00070e-11, 0.00087e-11, 0.000092e-11, 0.00027e-11, UWuperr, 0.00027e-11, 0.00014e-11, 0.000120e-11, 0.00016e-11, 0.00018e-11, 0.00099e-11])

years = positions * posgrad

pl.errorbar(years, Gs, yerr=errs, fmt='bo')
pl.xlabel('time (years from 1981)')
pl.ylabel(r'$G \mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1}$')

timeserrs = (3.0 / 12.0) * np.ones_like(errs)
timeserrs[7] = 1.0 / 52.0
timeserrs[11] = 1.0 / 52.0

terrsig1 = 2.5
terrsig2 = 0.0

# Anderson et al best fit
Pbf = 5.899
Af = 1.619e-14
tepochn = (420.83 - 92.79) * posgrad
phi0bf = 0.0
yts = np.array([np.linspace(0.0, years[-1], 250)])
smodel = pmodel(Af, Pbf, phi0bf, tepochn, 6.673899e-11, yts.T)
pl.plot(yts.T, smodel, 'k')
pl.savefig('data_and_model.svg')


# ============================================================
# Case 1: Gaussian noise + unknown offset muG
# Prior: p(muG|I) = 1/(12*sigma_meanG), uniform over mean +/- 6*sigma_meanG
# Z1 = ln int p(d|sigmasys=0,A=0,P=1,phi0=0,t0=0, H1,I) dmuG
# ============================================================

meanG = np.mean(Gs)
sigmameanG = np.std(Gs) / np.sqrt(len(Gs))
muGmin = meanG - 6.0 * sigmameanG
muGmax = meanG + 6.0 * sigmameanG
muGrange = np.linspace(muGmin, muGmax, 15)
logpriormuG = -np.log(muGmax - muGmin)

Lpost = np.zeros(len(muGrange))
for i in range(len(muGrange)):
    Lpost[i] = logLtime(Gs, years, errs, 0.0, timeserrs, 0.0, 1.0, 0.0, muGrange[i], 0.0, terrsig1, terrsig2)
    Lpost[i] += logpriormuG

Z1 = logtrapz(Lpost, np.diff(muGrange))
print(Z1)

fig = pl.figure(figsize=(6, 5), dpi=200)
muGpost_case1 = np.exp(Lpost - Z1)
pl.plot(muGrange - 6.67390e-11, muGpost_case1, 'b')
pl.xlabel(r'$\mu_{G}-6.6739\,\times\,10^{-11}$', fontsize=16)
pl.ylabel(r'$p(\mu_{G}|d,H_1,I)$', fontsize=16)
fig.savefig('case1_muG_posterior.svg')


# ============================================================
# Case 2: Gaussian noise + unknown systematic noise sigma_sys
# Jeffreys prior: p(sigma_sys|I) = 1/(ln(max/min) * sigma_sys)
# Uniform prior:  p(sigma_sys|I) = 1/(sigma_sys_max)
# Z2 = ln int int p(d|...) p(sigma_sys|I) dmuG dsigma_sys
# ============================================================

sigmasysmax = np.max(Gs) - np.min(Gs)
sigmasysmin = np.min(errs)
sysfrac = np.log(sigmasysmax / sigmasysmin)
sysrange = np.linspace(sigmasysmin, sigmasysmax, 20)

def logpriorsys(sys):
    return -np.log(sysfrac) - np.log(sys)

logpriorsysuniform = -np.log(sigmasysmax)

Lpost = np.zeros((len(sysrange), len(muGrange)))
Lpostuniform = np.zeros_like(Lpost)
for i in range(len(sysrange)):
    for j in range(len(muGrange)):
        Lposttmp = logLtime(Gs, years, errs, sysrange[i], timeserrs, 0.0, 1.0, 0.0, muGrange[j], 0.0, terrsig1, terrsig2)
        Lpost[i, j] = Lposttmp + logpriorsys(sysrange[i]) + logpriormuG
        Lpostuniform[i, j] = Lposttmp + logpriorsysuniform + logpriormuG

marg1 = np.apply_along_axis(logtrapz, 1, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 1, Lpostuniform, np.diff(muGrange))
Z2 = logtrapz(marg1, np.diff(sysrange))
Z2uniform = logtrapz(marg1uni, np.diff(sysrange))
print(Z2, Z2uniform)

fig, ax = pl.subplots(1, 2, figsize=(12, 5))

sigmasyspost_case2 = np.exp(marg1 - Z2)
sigmasyspost_uni_case2 = np.exp(marg1uni - Z2uniform)
ax[0].plot(sysrange, sigmasyspost_case2, 'b', label='Jeffreys')
ax[0].plot(sysrange, sigmasyspost_uni_case2, 'b--', label='Uniform')
ax[0].set_xlabel(r'$\sigma_{\mathrm{sys}}$', fontsize=16)
ax[0].set_ylabel(r'$p(\sigma_{\mathrm{sys}}|d,H_2,I)$', fontsize=16)
ax[0].legend(loc='best')

marg1 = np.apply_along_axis(logtrapz, 0, Lpost, np.diff(sysrange))
marg1uni = np.apply_along_axis(logtrapz, 0, Lpostuniform, np.diff(sysrange))
muGpost_case2 = np.exp(marg1 - Z2)
muGpost_uni_case2 = np.exp(marg1uni - Z2uniform)
ax[1].plot(muGrange - 6.67390e-11, muGpost_case2, 'b', label='Jeffreys')
ax[1].plot(muGrange - 6.67390e-11, muGpost_uni_case2, 'b--', label='Uniform')
ax[1].set_xlabel(r'$\mu_{G}-6.6739\,\times\,10^{-11}$', fontsize=16)
ax[1].set_ylabel(r'$p(\mu_{G}|d,H_2,I)$', fontsize=16)
fig.savefig('case2_posteriors.svg')


# ============================================================
# Case 3: Gaussian noise + sinusoid (unknown A, P, phi0) + offset muG
# Jeffreys prior on A: p(A|I) = 1/(ln(Amax/Amin) * A)
# Uniform prior on A:  p(A|I) = 1/Amax
# Prior on phi0: uniform on [0, 2pi]
# Prior on P: uniform on [Pmin, Pmax]
# Z3 = ln int int int int p(d|...) p(A) p(phi0) p(P) p(muG) dA dphi0 dP dmuG
# ============================================================

Amax = np.max(Gs) - np.min(Gs)
Amin = np.min(errs)
Afrac = sysfrac
Arange = np.linspace(Amin, Amax, 15)

phi0max = 2.0 * np.pi
phi0min = 0.0
phi0range = np.linspace(phi0min, phi0max, 15)
logpriorphi0 = -np.log(2.0 * np.pi)

def logpriorA(A):
    return -np.log(Afrac) - np.log(A)

logpriorAuniform = -np.log(Amax)

timediff = np.diff(np.sort(years)[1:])
periodmin = 2.0 * np.min(timediff)
periodmax = 2.0 * np.max(timediff)
logpriorperiod = -np.log(periodmax - periodmin)
periodrange = np.linspace(periodmin, periodmax, 25)

Lpost = np.zeros((len(Arange), len(phi0range), len(periodrange), len(muGrange)))
Lpostuniform = np.zeros_like(Lpost)
for j in range(len(Arange)):
    for k in range(len(phi0range)):
        for l in range(len(periodrange)):
            for m in range(len(muGrange)):
                Lposttmp = logLtime(Gs, years, errs, 0.0, timeserrs, Arange[j], periodrange[l], phi0range[k], muGrange[m], 0.0, terrsig1, terrsig2)
                Lpost[j, k, l, m] = Lposttmp + logpriorA(Arange[j]) + logpriorphi0 + logpriorperiod
                Lpostuniform[j, k, l, m] = Lposttmp + logpriorAuniform + logpriorphi0 + logpriorperiod

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(phi0range))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(phi0range))
Z3 = logtrapz(marg3, np.diff(Arange))
Z3uniform = logtrapz(marg3uni, np.diff(Arange))
print(Z3, Z3uniform)

f, ax = pl.subplots(2, 2, figsize=(10, 10))

Apost_case3 = np.exp(marg3 - Z3)
Apost_uni_case3 = np.exp(marg3uni - Z3uniform)
ax[0, 0].plot(Arange, Apost_case3, 'b', label='Jeffreys')
ax[0, 0].plot(Arange, Apost_uni_case3, 'b--', label='Uniform')
ax[0, 0].set_xlabel('$A (\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$')
ax[0, 0].set_ylabel('$p(A|d,H_3,I)$')
ax[0, 0].legend(loc='best')

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 1, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 1, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(Arange))

periodpost_case3 = np.exp(marg3 - Z3)
periodpost_uni_case3 = np.exp(marg3uni - Z3uniform)
ax[0, 1].plot(periodrange, periodpost_case3, 'b')
ax[0, 1].plot(periodrange, periodpost_uni_case3, 'b--')
ax[0, 1].set_xlabel('$P$ (years)')
ax[0, 1].set_ylabel('$p(P|d,H_3,I)$')
ax[0, 1].set_xlim(periodrange[0], periodrange[-1])

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(Arange))

phi0post_case3 = np.exp(marg3 - Z3)
phi0post_uni_case3 = np.exp(marg3uni - Z3uniform)
ax[1, 0].plot(phi0range, phi0post_case3, 'b')
ax[1, 0].plot(phi0range, phi0post_uni_case3, 'b--')
ax[1, 0].set_xlabel('$\phi_0$ (rads)')
ax[1, 0].set_ylabel('$p(\phi_0|d,H_3,I)$')
ax[1, 0].set_xlim(0, 2.0 * np.pi)

marg1 = np.apply_along_axis(logtrapz, 2, Lpost, np.diff(periodrange))
marg1uni = np.apply_along_axis(logtrapz, 2, Lpostuniform, np.diff(periodrange))
marg2 = np.apply_along_axis(logtrapz, 1, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 1, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(Arange))

muGpost_case3 = np.exp(marg3 - Z3)
muGpost_uni_case3 = np.exp(marg3uni - Z3uniform)
ax[1, 1].plot(muGrange - 6.67390e-11, muGpost_case3, 'b')
ax[1, 1].plot(muGrange - 6.67390e-11, muGpost_uni_case3, 'b--')
ax[1, 1].set_xlabel(r'$\mu_G-6.6739\,\times\,10^{-11} (\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$')
ax[1, 1].set_ylabel('$p(\mu_G|d,H_3,I)$')
f.savefig('case3_posteriors.svg')

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 1, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 1, marg1uni, np.diff(phi0range))

post2d = np.exp(marg2 - Z3)
post2duni = np.exp(marg2uni - Z3uniform)

fig, ax = pl.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(np.flipud(post2d), extent=[periodrange[0], periodrange[-1], Arange[0], Arange[-1]], aspect='auto')
ax[0].set_xlabel('$P$ (years)')
ax[0].set_ylabel('$A (\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$')
ax[0].set_title('Jeffreys prior')
ax[1].imshow(np.flipud(post2duni), extent=[periodrange[0], periodrange[-1], Arange[0], Arange[-1]], aspect='auto')
ax[1].set_xlabel('$P$ (years)')
ax[1].set_title('Uniform prior')
fig.savefig('case3_2d_marginal.svg')


# ============================================================
# Case 4: Gaussian noise + systematic noise + sinusoid + offset
# Z4 = ln int int int int int p(d|...) p(sigma_sys) p(A) p(phi0) p(P) p(muG) d(all)
# ============================================================

Lpost = np.zeros((len(sysrange), len(Arange), len(phi0range), len(periodrange), len(muGrange)))
Lpostuniform = np.zeros_like(Lpost)
for i in range(len(sysrange)):
    for j in range(len(Arange)):
        for k in range(len(phi0range)):
            for l in range(len(periodrange)):
                for m in range(len(muGrange)):
                    Lposttmp = logLtime(Gs, years, errs, sysrange[i], timeserrs, Arange[j], periodrange[l], phi0range[k], muGrange[m], 0.0, terrsig1, terrsig2)
                    Lpost[i, j, k, l, m] = Lposttmp + logpriorsys(sysrange[i]) + logpriorA(Arange[j]) + logpriorphi0 + logpriorperiod
                    Lpostuniform[i, j, k, l, m] = Lposttmp + logpriorsysuniform + logpriorAuniform + logpriorphi0 + logpriorperiod

marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 3, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 3, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 2, marg2, np.diff(phi0range))
marg3uni = np.apply_along_axis(logtrapz, 2, marg2uni, np.diff(phi0range))
marg4 = np.apply_along_axis(logtrapz, 1, marg3, np.diff(Arange))
marg4uni = np.apply_along_axis(logtrapz, 1, marg3uni, np.diff(Arange))
Z4 = logtrapz(marg4, np.diff(sysrange))
Z4uniform = logtrapz(marg4uni, np.diff(sysrange))
print(Z4, Z4uniform)

f, ax = pl.subplots(3, 2, figsize=(10, 15))

sigmasyspost_case4 = np.exp(marg4 - Z4)
sigmasyspost_uni_case4 = np.exp(marg4uni - Z4uniform)
ax[0, 0].plot(sysrange, sigmasyspost_case4, 'b', label='Jeffreys')
ax[0, 0].plot(sysrange, sigmasyspost_uni_case4, 'b--', label='Uniform')
ax[0, 0].set_xlabel('$\sigma_{\mathrm{sys}} (\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$')
ax[0, 0].set_ylabel('$p(\sigma_{\mathrm{sys}}|d,H_4,I)$')
ax[0, 0].legend(loc='best')

marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 3, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 3, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 2, marg2, np.diff(phi0range))
marg3uni = np.apply_along_axis(logtrapz, 2, marg2uni, np.diff(phi0range))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))

Apost_case4 = np.exp(marg4 - Z4)
Apost_uni_case4 = np.exp(marg4uni - Z4uniform)
ax[0, 1].plot(Arange, Apost_case4, 'b')
ax[0, 1].plot(Arange, Apost_uni_case4, 'b--')
ax[0, 1].set_xlabel('$A (\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$')
ax[0, 1].set_ylabel('$p(A|d,H_4,I)$')

marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(Arange))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))

periodpost_case4 = np.exp(marg4 - Z4)
periodpost_uni_case4 = np.exp(marg4uni - Z4uniform)
ax[1, 0].plot(periodrange, periodpost_case4, 'b')
ax[1, 0].plot(periodrange, periodpost_uni_case4, 'b--')
ax[1, 0].set_xlabel('$P$ (years)')
ax[1, 0].set_ylabel('$p(P|d,H_4,I)$')
ax[1, 0].set_xlim(periodrange[0], periodrange[-1])

marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 3, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 3, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(Arange))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))

phi0post_case4 = np.exp(marg4 - Z4)
phi0post_uni_case4 = np.exp(marg4uni - Z4uniform)
ax[1, 1].plot(phi0range, phi0post_case4, 'b')
ax[1, 1].plot(phi0range, phi0post_uni_case4, 'b--')
ax[1, 1].set_xlabel('$\phi_0$ (rads)')
ax[1, 1].set_ylabel('$p(\phi_0|d,H_4,I)$')
ax[1, 1].set_xlim(0, 2.0 * np.pi)

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(periodrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(periodrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(Arange))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))

muGpost_case4 = np.exp(marg4 - Z4)
muGpost_uni_case4 = np.exp(marg4uni - Z4uniform)
ax[2, 0].plot(muGrange - 6.67390e-11, muGpost_case4, 'b')
ax[2, 0].plot(muGrange - 6.67390e-11, muGpost_uni_case4, 'b--')
ax[2, 0].set_xlabel(r'$\mu_G-6.6739\,\times\,10^{-11} (\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$')
ax[2, 0].set_ylabel('$p(\mu_G|d,H_4,I)$')
ax[2, 1].axis('off')
f.savefig('case4_posteriors.svg')

marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(sysrange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(sysrange))

post2d = np.exp(marg3 - Z4)
post2duni = np.exp(marg3uni - Z4uniform)

fig, ax = pl.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(np.flipud(post2d), extent=[periodrange[0], periodrange[-1], Arange[0], Arange[-1]], aspect='auto')
ax[0].set_xlabel('$P$ (years)')
ax[0].set_ylabel('$A (\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$')
ax[0].set_title('Jeffreys prior')
ax[1].imshow(np.flipud(post2duni), extent=[periodrange[0], periodrange[-1], Arange[0], Arange[-1]], aspect='auto')
ax[1].set_xlabel('$P$ (years)')
ax[1].set_title('Uniform prior')
fig.savefig('case4_2d_marginal.svg')


# ============================================================
# Model comparison results
# ============================================================

print("For Jeffreys priors:")
print("Z1 = %.1f\nZ2 = %.1f\nZ3 = %.1f\nZ4 = %.1f\n" % (Z1, Z2, Z3, Z4))
print("exp(Z1-Z2) = exp(%.1f), exp(Z1-Z3) = exp(%.1f), exp(Z1-Z4) = exp(%.1f)" % ((Z1 - Z2), (Z1 - Z3), (Z1 - Z4)))
print("exp(Z2-Z3) = exp(%.1f), exp(Z2-Z4) = exp(%.1f)" % ((Z2 - Z3), (Z2 - Z4)))
print("exp(Z3-Z4) = exp(%.1f)\n" % (Z3 - Z4))
print("For uniform priors:")
print("Z1 = %.1f\nZ2 = %.1f\nZ3 = %.1f\nZ4 = %.1f\n" % (Z1, Z2uniform, Z3uniform, Z4uniform))
print("exp(Z1-Z2) = exp(%.1f), exp(Z1-Z3) = exp(%.1f), exp(Z1-Z4) = exp(%.1f)" % ((Z1 - Z2uniform), (Z1 - Z3uniform), (Z1 - Z4uniform)))
print("exp(Z2-Z3) = exp(%.1f), exp(Z2-Z4) = exp(%.1f)" % ((Z2uniform - Z3uniform), (Z2uniform - Z4uniform)))
print("exp(Z3-Z4) = exp(%.1f)\n" % (Z3uniform - Z4uniform))
print("Jeffreys versus uniform:")
print("exp(Z2_j-Z2_u) = %.5f\nexp(Z3_j-Z3_u) = %.5f\nexp(Z4_j-Z4_u) = %.5f" % (np.exp(Z2 - Z2uniform), np.exp(Z3 - Z3uniform), np.exp(Z4 - Z4uniform)))


# ============================================================
# Significance test: shuffle G values 20 times, re-run Case 3
# ============================================================

Nperm = 20
Lpost = np.zeros((len(Arange), len(phi0range), len(periodrange), len(muGrange)))
Zshufprev = -np.inf
Zshufs = []

for n in range(Nperm):
    f, ax = pl.subplots(1, 3, figsize=(16, 5))

    shufidx = np.random.permutation(len(Gs))
    Gsshuf = Gs[shufidx]
    errshuf = errs[shufidx]

    ax[0].errorbar(years, (Gsshuf - 6.67390e-11) / 1e-11, yerr=errshuf / 1e-11, fmt='bo')
    ax[0].plot(yts.T, (smodel - 6.67390e-11) / 1e-11, 'k')
    ax[0].set_xlabel('time (years)')
    ax[0].set_ylabel(r'$G-6.6739~(10^{-11}\,\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1}$)')
    ax[0].set_xticks([-1, 4, 9, 14, 19, 24, 29, 34])
    ax[0].set_xticklabels(['$1980$', '$1985$', '$1990$', '$1995$', '$2000$', '$2005$', '$2010$', '$2015$'])

    for j in range(len(Arange)):
        for k in range(len(phi0range)):
            for l in range(len(periodrange)):
                for m in range(len(muGrange)):
                    Lposttmp = logLtime(Gsshuf, years, errshuf, 0.0, timeserrs, Arange[j], periodrange[l], phi0range[k], muGrange[m], 0.0, terrsig1, terrsig2)
                    Lpost[j, k, l, m] = Lposttmp + logpriorA(Arange[j]) + logpriorphi0 + logpriorperiod

    marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
    marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(periodrange))
    marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(phi0range))
    Zshuf = logtrapz(marg3, np.diff(Arange))
    Zshufs.append(Zshuf)
    print(Zshuf)

    ax[1].plot(Arange, np.exp(marg3 - Zshuf), 'b')
    ax[1].set_xlabel('$A (\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$')
    ax[1].set_ylabel('$p(A|d,H,I)$')

    marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
    marg2 = np.apply_along_axis(logtrapz, 1, marg1, np.diff(phi0range))
    marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))

    ax[2].plot(periodrange, np.exp(marg3 - Zshuf), 'b')
    ax[2].set_xlabel('$P$ (years)')
    ax[2].set_ylabel('$p(P|d,H,I)$')
    ax[2].set_xlim(periodrange[0], periodrange[-1])

    if Zshuf > Zshufprev:
        f.savefig('shuffled.svg')
        Zshufprev = Zshuf

print(Z3)
f = pl.figure(figsize=(7, 5), dpi=200)
pl.plot(np.linspace(1, 20, 20), np.array(Zshufs) - Z3, '.')
pl.plot([0.0, 21.0], [0.0, 0.0], 'k-')
pl.xlim(0, 21)
pl.ylabel(r'$\ln{(Z_{\rm shuffed}/Z_3)}$', fontsize=16)
pl.xlabel(r'Run', fontsize=16)
f.savefig('ensemble.svg')
