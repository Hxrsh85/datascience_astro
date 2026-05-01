import matplotlib.pyplot as pl
import numpy as np
import calendar
import datetime

pl.rc('text', usetex=False)
pl.rc('font', family='serif')
pl.rc('font', size=14)


# --- Pure Python replacements for Cython functions ---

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


# ============================================================
# Original data (for computing baseline posteriors to overlay)
# ============================================================

Ggrad = (6.676e-11 - 6.672e-11) / (372.31 - 96.28)
UWup = 6.672e-11 + Ggrad * (249.17 - 96.28)
UWuperr = (316.94 - 249.17) * Ggrad

posgrad = (2015.0 - 1981.0) / (674.04 - 92.79)
positions = np.array([108.17, 365.87, 388.94, 425.48, 437.50, 452.08, 475.48, 492.79, 528.44, 552.61, 574.52, 649.52])
positions = positions - 92.79
Gs   = np.array([6.67248e-11, 6.67398e-11, 6.67228e-11, 6.674255e-11, 6.67559e-11, UWup,    6.67387e-11, 6.67234e-11, 6.674252e-11, 6.67554e-11, 6.67349e-11, 6.67191e-11])
errs = np.array([0.00043e-11, 0.00070e-11, 0.00087e-11, 0.000092e-11, 0.00027e-11, UWuperr, 0.00027e-11, 0.00014e-11, 0.000120e-11, 0.00016e-11, 0.00018e-11, 0.00099e-11])

years = positions * posgrad

timeserrs = (3.0 / 12.0) * np.ones_like(errs)
timeserrs[7] = 1.0 / 52.0
timeserrs[11] = 1.0 / 52.0

terrsig1_orig = 2.5
terrsig2_orig = 0.0

# --- Priors and ranges (shared between original and updated) ---

meanG = np.mean(Gs)
sigmameanG = np.std(Gs) / np.sqrt(len(Gs))
muGmin = meanG - 6.0 * sigmameanG
muGmax = meanG + 6.0 * sigmameanG
muGrange = np.linspace(muGmin, muGmax, 15)
logpriormuG = -np.log(muGmax - muGmin)

sigmasysmax = np.max(Gs) - np.min(Gs)
sigmasysmin = np.min(errs)
sysfrac = np.log(sigmasysmax / sigmasysmin)
sysrange = np.linspace(sigmasysmin, sigmasysmax, 20)

def logpriorsys(sys):
    return -np.log(sysfrac) - np.log(sys)

logpriorsysuniform = -np.log(sigmasysmax)

Amax = np.max(Gs) - np.min(Gs)
Amin = np.min(errs)
Afrac = sysfrac
Arange = np.linspace(Amin, Amax, 15)

phi0range = np.linspace(0.0, 2.0 * np.pi, 15)
logpriorphi0 = -np.log(2.0 * np.pi)

def logpriorA(A):
    return -np.log(Afrac) - np.log(A)

logpriorAuniform = -np.log(Amax)

timediff = np.diff(np.sort(years)[1:])
periodmin = 2.0 * np.min(timediff)
periodmax = 2.0 * np.max(timediff)
logpriorperiod = -np.log(periodmax - periodmin)
periodrange = np.linspace(periodmin, periodmax, 25)


# ============================================================
# Original Case 1
# ============================================================

Lpost = np.zeros(len(muGrange))
for i in range(len(muGrange)):
    Lpost[i] = logLtime(Gs, years, errs, 0.0, timeserrs, 0.0, 1.0, 0.0, muGrange[i], 0.0, terrsig1_orig, terrsig2_orig)
    Lpost[i] += logpriormuG

Z1_orig = logtrapz(Lpost, np.diff(muGrange))
muGpost_case1 = np.exp(Lpost - Z1_orig)


# ============================================================
# Original Case 2
# ============================================================

Lpost = np.zeros((len(sysrange), len(muGrange)))
Lpostuniform = np.zeros_like(Lpost)
for i in range(len(sysrange)):
    for j in range(len(muGrange)):
        Lposttmp = logLtime(Gs, years, errs, sysrange[i], timeserrs, 0.0, 1.0, 0.0, muGrange[j], 0.0, terrsig1_orig, terrsig2_orig)
        Lpost[i, j] = Lposttmp + logpriorsys(sysrange[i]) + logpriormuG
        Lpostuniform[i, j] = Lposttmp + logpriorsysuniform + logpriormuG

marg1 = np.apply_along_axis(logtrapz, 1, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 1, Lpostuniform, np.diff(muGrange))
Z2_orig = logtrapz(marg1, np.diff(sysrange))
Z2uniform_orig = logtrapz(marg1uni, np.diff(sysrange))

sigmasyspost_case2 = np.exp(marg1 - Z2_orig)
sigmasyspost_uni_case2 = np.exp(marg1uni - Z2uniform_orig)

marg1 = np.apply_along_axis(logtrapz, 0, Lpost, np.diff(sysrange))
marg1uni = np.apply_along_axis(logtrapz, 0, Lpostuniform, np.diff(sysrange))
muGpost_case2 = np.exp(marg1 - Z2_orig)
muGpost_uni_case2 = np.exp(marg1uni - Z2uniform_orig)


# ============================================================
# Original Case 3
# ============================================================

Lpost = np.zeros((len(Arange), len(phi0range), len(periodrange), len(muGrange)))
Lpostuniform = np.zeros_like(Lpost)
for j in range(len(Arange)):
    for k in range(len(phi0range)):
        for l in range(len(periodrange)):
            for m in range(len(muGrange)):
                Lposttmp = logLtime(Gs, years, errs, 0.0, timeserrs, Arange[j], periodrange[l], phi0range[k], muGrange[m], 0.0, terrsig1_orig, terrsig2_orig)
                Lpost[j, k, l, m] = Lposttmp + logpriorA(Arange[j]) + logpriorphi0 + logpriorperiod
                Lpostuniform[j, k, l, m] = Lposttmp + logpriorAuniform + logpriorphi0 + logpriorperiod

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(phi0range))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(phi0range))
Z3_orig = logtrapz(marg3, np.diff(Arange))
Z3uniform_orig = logtrapz(marg3uni, np.diff(Arange))

Apost_case3 = np.exp(marg3 - Z3_orig)
Apost_uni_case3 = np.exp(marg3uni - Z3uniform_orig)

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 1, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 1, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(Arange))
periodpost_case3 = np.exp(marg3 - Z3_orig)
periodpost_uni_case3 = np.exp(marg3uni - Z3uniform_orig)

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(Arange))
phi0post_case3 = np.exp(marg3 - Z3_orig)
phi0post_uni_case3 = np.exp(marg3uni - Z3uniform_orig)

marg1 = np.apply_along_axis(logtrapz, 2, Lpost, np.diff(periodrange))
marg1uni = np.apply_along_axis(logtrapz, 2, Lpostuniform, np.diff(periodrange))
marg2 = np.apply_along_axis(logtrapz, 1, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 1, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(Arange))
muGpost_case3 = np.exp(marg3 - Z3_orig)
muGpost_uni_case3 = np.exp(marg3uni - Z3uniform_orig)


# ============================================================
# Original Case 4
# ============================================================

Lpost = np.zeros((len(sysrange), len(Arange), len(phi0range), len(periodrange), len(muGrange)))
Lpostuniform = np.zeros_like(Lpost)
for i in range(len(sysrange)):
    for j in range(len(Arange)):
        for k in range(len(phi0range)):
            for l in range(len(periodrange)):
                for m in range(len(muGrange)):
                    Lposttmp = logLtime(Gs, years, errs, sysrange[i], timeserrs, Arange[j], periodrange[l], phi0range[k], muGrange[m], 0.0, terrsig1_orig, terrsig2_orig)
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
Z4_orig = logtrapz(marg4, np.diff(sysrange))
Z4uniform_orig = logtrapz(marg4uni, np.diff(sysrange))

sigmasyspost_case4 = np.exp(marg4 - Z4_orig)
sigmasyspost_uni_case4 = np.exp(marg4uni - Z4uniform_orig)

marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 3, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 3, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 2, marg2, np.diff(phi0range))
marg3uni = np.apply_along_axis(logtrapz, 2, marg2uni, np.diff(phi0range))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))
Apost_case4 = np.exp(marg4 - Z4_orig)
Apost_uni_case4 = np.exp(marg4uni - Z4uniform_orig)

marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(Arange))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))
periodpost_case4 = np.exp(marg4 - Z4_orig)
periodpost_uni_case4 = np.exp(marg4uni - Z4uniform_orig)

marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 3, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 3, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(Arange))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))
phi0post_case4 = np.exp(marg4 - Z4_orig)
phi0post_uni_case4 = np.exp(marg4uni - Z4uniform_orig)

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(periodrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(periodrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(Arange))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))
muGpost_case4 = np.exp(marg4 - Z4_orig)
muGpost_uni_case4 = np.exp(marg4uni - Z4uniform_orig)

print("Original analysis done.")


# ============================================================
# Schlamminger et al time-corrected data
# ============================================================

dates = ["19Sep1980", "9Jun1990", "15Mar1996", "9Sep1997", "29Mar2000",
         "2Nov2000", "6Mar2001", "21Aug2001", "11Jul2002", "28May2004",
         "20Apr2007", "27Oct2008", "25Oct2007", "23Oct2000", "18Apr2002",
         "26Apr2006", "8Jul2013"]

Gsnew = np.array([6.6726, 6.6729, 6.674, 6.6723, 6.674255,
                   6.67559, 6.67422, 6.67425, 6.67387, 6.67234,
                   6.67352, 6.67346, 6.67554, 6.67435, 6.67408,
                   6.67455, 6.67191]) * 1e-11

errsnew = np.array([0.0005, 0.0005, 0.0007, 0.0009, 0.000092,
                    0.00027, 0.00098, 0.00012, 0.00027, 0.00014,
                    0.00019, 0.00021, 0.00016, 0.0001, 0.00015,
                    0.00013, 0.00099]) * 1e-11

timeserrsnew = np.array([8.4, 767.0, 30.2, 14.4, 7.8, 15.0, 33.6, 4.2,
                         45.0, 5.0, 12.0, 7.8, 27.6, 7.6, 9.6, 7.2, 1.4]) / 365.25

# Symmetric time error extent for Schlamminger data
terrsig1 = 2.5
terrsig2 = 2.5

datestr = [datetime.datetime.strptime(d, "%d%b%Y") for d in dates]
utctime = np.array([calendar.timegm(d.utctimetuple()) for d in datestr])

epochstr = datetime.datetime.strptime("1Jan1981", "%d%b%Y")
utcepoch = calendar.timegm(epochstr.utctimetuple())

yearsnew = (utctime - utcepoch) / (365.25 * 86400.0)


# ============================================================
# Data comparison plot (original vs updated)
# ============================================================

fig = pl.figure(figsize=(12, 7), dpi=200)
pl.errorbar(years, (Gs - 6.67390e-11) / 1e-11, yerr=errs / 1e-11,
            xerr=[timeserrs, np.zeros_like(timeserrs)], fmt='o',
            markeredgecolor='b', markerfacecolor='None', label='original')
pl.errorbar(yearsnew, (Gsnew - 6.67390e-11) / 1e-11, yerr=errsnew / 1e-11,
            xerr=timeserrsnew, fmt='v', markeredgecolor='g',
            markerfacecolor='None', label='updated')
pl.xlabel('time (years)')
pl.ylabel(r'$G-6.6739~(10^{-11}\,\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$')
pl.legend(loc='best', numpoints=1)
ax = pl.gca()
ax.set_xticks([-1, 4, 9, 14, 19, 24, 29, 34])
ax.set_xticklabels(['$1980$', '$1985$', '$1990$', '$1995$', '$2000$', '$2005$', '$2010$', '$2015$'])

# Anderson et al best fit
Pbf = 5.899
Af = 1.619e-14
tepochn = (420.83 - 92.79) * posgrad
phi0bf = 0.0
yts = np.array([np.linspace(yearsnew[0] - 1.0, yearsnew[-1] + 1.0, 250)])
smodel = pmodel(Af, Pbf, phi0bf, tepochn, 6.673899e-11, yts.T)
pl.plot(yts.T, (smodel - 6.67390e-11) / 1e-11, 'k')
fig.savefig('Gdata.svg')


# ============================================================
# Case 1 (Schlamminger): Gaussian noise + offset muG
# Prior: p(muG|I) = 1/(muGmax - muGmin)
# ============================================================

Lpost = np.zeros(len(muGrange))
for i in range(len(muGrange)):
    Lpost[i] = logLtime(Gsnew, yearsnew, errsnew, 0.0, timeserrsnew, 0.0, 1.0, 0.0, muGrange[i], 0.0, terrsig1, terrsig2)
    Lpost[i] += logpriormuG

Z1 = logtrapz(Lpost, np.diff(muGrange))
print(Z1)

fig = pl.figure(figsize=(6, 5), dpi=200)
pl.plot(muGrange - 6.67390e-11, muGpost_case1, 'b', label='original')
pl.plot(muGrange - 6.67390e-11, np.exp(Lpost - Z1), 'g', label='updated')
pl.xlabel(r'$\mu_{G}-6.6739\,\times\,10^{-11}$', fontsize=16)
pl.ylabel(r'$p(\mu_{G}|d,H_1,I)$', fontsize=16)
pl.legend(loc='best')
fig.savefig('tc_case1_muG_posterior.svg')


# ============================================================
# Case 2 (Schlamminger): Gaussian noise + systematic noise
# Jeffreys prior: p(sigma_sys|I) = 1/(ln(max/min) * sigma_sys)
# Uniform prior:  p(sigma_sys|I) = 1/sigma_sys_max
# ============================================================

Lpost = np.zeros((len(sysrange), len(muGrange)))
Lpostuniform = np.zeros_like(Lpost)
for i in range(len(sysrange)):
    for j in range(len(muGrange)):
        Lposttmp = logLtime(Gsnew, yearsnew, errsnew, sysrange[i], timeserrsnew, 0.0, 1.0, 0.0, muGrange[j], 0.0, terrsig1, terrsig2)
        Lpost[i, j] = Lposttmp + logpriorsys(sysrange[i]) + logpriormuG
        Lpostuniform[i, j] = Lposttmp + logpriorsysuniform + logpriormuG

marg1 = np.apply_along_axis(logtrapz, 1, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 1, Lpostuniform, np.diff(muGrange))
Z2 = logtrapz(marg1, np.diff(sysrange))
Z2uniform = logtrapz(marg1uni, np.diff(sysrange))
print(Z2, Z2uniform)

fig, ax = pl.subplots(1, 2, figsize=(12, 5))
ax[0].plot(sysrange / 1e-14, sigmasyspost_case2, 'b', label='original')
ax[0].plot(sysrange / 1e-14, sigmasyspost_uni_case2, 'b--')
ax[0].plot(sysrange / 1e-14, np.exp(marg1 - Z2), 'g', label='updated')
ax[0].plot(sysrange / 1e-14, np.exp(marg1uni - Z2uniform), 'g--')
ax[0].set_xlabel(r'$\sigma_{\mathrm{sys}}~(10^{-14}\,\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$', fontsize=16)
ax[0].set_ylabel(r'$p(\sigma_{\mathrm{sys}}|d,H_2,I)$', fontsize=16)
ax[0].legend(loc='best')

marg1 = np.apply_along_axis(logtrapz, 0, Lpost, np.diff(sysrange))
marg1uni = np.apply_along_axis(logtrapz, 0, Lpostuniform, np.diff(sysrange))
ax[1].plot((muGrange - 6.67390e-11) / 1e-14, muGpost_case2, 'b')
ax[1].plot((muGrange - 6.67390e-11) / 1e-14, muGpost_uni_case2, 'b--')
ax[1].plot((muGrange - 6.67390e-11) / 1e-14, np.exp(marg1 - Z2), 'g')
ax[1].plot((muGrange - 6.67390e-11) / 1e-14, np.exp(marg1uni - Z2uniform), 'g--')
ax[1].set_xlabel(r'$\mu_{G}-6673.9~(10^{-14}\,\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$', fontsize=16)
ax[1].set_ylabel(r'$p(\mu_{G}|d,H_2,I)$', fontsize=16)

fig.set_dpi(200)
fig.savefig('hypothesis2.svg')


# ============================================================
# Case 3 (Schlamminger): Gaussian noise + sinusoid + offset
# Jeffreys prior on A: p(A|I) = 1/(ln(Amax/Amin) * A)
# Uniform prior on A:  p(A|I) = 1/Amax
# Prior on phi0: uniform [0, 2pi]
# Prior on P: uniform [Pmin, Pmax]
# ============================================================

Lpost = np.zeros((len(Arange), len(phi0range), len(periodrange), len(muGrange)))
Lpostuniform = np.zeros_like(Lpost)
for j in range(len(Arange)):
    for k in range(len(phi0range)):
        for l in range(len(periodrange)):
            for m in range(len(muGrange)):
                Lposttmp = logLtime(Gsnew, yearsnew, errsnew, 0.0, timeserrsnew, Arange[j], periodrange[l], phi0range[k], muGrange[m], 0.0, terrsig1, terrsig2)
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

ax[0, 0].plot(Arange / 1e-14, Apost_case3, 'b', label='original')
ax[0, 0].plot(Arange / 1e-14, Apost_uni_case3, 'b--')
ax[0, 0].plot(Arange / 1e-14, np.exp(marg3 - Z3), 'g', label='updated')
ax[0, 0].plot(Arange / 1e-14, np.exp(marg3uni - Z3uniform), 'g--')
ax[0, 0].set_xlabel('$A~(10^{-14}\,\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$', fontsize=16)
ax[0, 0].set_ylabel('$p(A|d,H_3,I)$', fontsize=16)
ax[0, 0].legend(loc='best')

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 1, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 1, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(Arange))

ax[0, 1].plot(periodrange, periodpost_case3, 'b')
ax[0, 1].plot(periodrange, periodpost_uni_case3, 'b--')
ax[0, 1].plot(periodrange, np.exp(marg3 - Z3), 'g')
ax[0, 1].plot(periodrange, np.exp(marg3uni - Z3uniform), 'g--')
ax[0, 1].set_xlabel('$P$ (years)', fontsize=16)
ax[0, 1].set_ylabel('$p(P|d,H_3,I)$', fontsize=16)
ax[0, 1].set_xlim(periodrange[0], periodrange[-1])

marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(Arange))

ax[1, 0].plot(phi0range, phi0post_case3, 'b')
ax[1, 0].plot(phi0range, phi0post_uni_case3, 'b--')
ax[1, 0].plot(phi0range, np.exp(marg3 - Z3), 'g')
ax[1, 0].plot(phi0range, np.exp(marg3uni - Z3uniform), 'g--')
ax[1, 0].set_xlabel('$\phi_0$ (rads)', fontsize=16)
ax[1, 0].set_ylabel('$p(\phi_0|d,H_3,I)$', fontsize=16)
ax[1, 0].set_xlim(0, 2.0 * np.pi)

marg1 = np.apply_along_axis(logtrapz, 2, Lpost, np.diff(periodrange))
marg1uni = np.apply_along_axis(logtrapz, 2, Lpostuniform, np.diff(periodrange))
marg2 = np.apply_along_axis(logtrapz, 1, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 1, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 0, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 0, marg2uni, np.diff(Arange))

ax[1, 1].plot((muGrange - 6.67390e-11) / 1e-14, muGpost_case3, 'b')
ax[1, 1].plot((muGrange - 6.67390e-11) / 1e-14, muGpost_uni_case3, 'b--')
ax[1, 1].plot((muGrange - 6.67390e-11) / 1e-14, np.exp(marg3 - Z3), 'g')
ax[1, 1].plot((muGrange - 6.67390e-11) / 1e-14, np.exp(marg3uni - Z3uniform), 'g--')
ax[1, 1].set_xlabel(r'$\mu_G-6673.9~(10^{-14}\,\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$', fontsize=16)
ax[1, 1].set_ylabel('$p(\mu_G|d,H_3,I)$', fontsize=16)

f.set_dpi(200)
f.savefig('hypothesis3.svg')

# 2D marginal for Case 3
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
fig.savefig('tc_case3_2d_marginal.svg')


# ============================================================
# Case 4 (Schlamminger): Gaussian noise + systematic + sinusoid + offset
# Z4 = ln int p(d|...) p(sigma_sys) p(A) p(phi0) p(P) p(muG) d(all)
# ============================================================

Lpost = np.zeros((len(sysrange), len(Arange), len(phi0range), len(periodrange), len(muGrange)))
Lpostuniform = np.zeros_like(Lpost)
for i in range(len(sysrange)):
    for j in range(len(Arange)):
        for k in range(len(phi0range)):
            for l in range(len(periodrange)):
                for m in range(len(muGrange)):
                    Lposttmp = logLtime(Gsnew, yearsnew, errsnew, sysrange[i], timeserrsnew, Arange[j], periodrange[l], phi0range[k], muGrange[m], 0.0, terrsig1, terrsig2)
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

f, ax = pl.subplots(2, 3, figsize=(15, 10))

# sigma_sys posterior
ax[0, 0].plot(sysrange / 1e-14, sigmasyspost_case4, 'b', label='original')
ax[0, 0].plot(sysrange / 1e-14, sigmasyspost_uni_case4, 'b--')
ax[0, 0].plot(sysrange / 1e-14, np.exp(marg4 - Z4), 'g', label='updated')
ax[0, 0].plot(sysrange / 1e-14, np.exp(marg4uni - Z4uniform), 'g--')
ax[0, 0].set_xlabel('$\sigma_{\mathrm{sys}}~(10^{-14}\,\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$', fontsize=16)
ax[0, 0].set_ylabel('$p(\sigma_{\mathrm{sys}}|d,H_4,I)$', fontsize=16)
ax[0, 0].legend(loc='best')

# amplitude posterior
marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 3, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 3, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 2, marg2, np.diff(phi0range))
marg3uni = np.apply_along_axis(logtrapz, 2, marg2uni, np.diff(phi0range))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))

ax[0, 1].plot(Arange / 1e-14, Apost_case4, 'b')
ax[0, 1].plot(Arange / 1e-14, Apost_uni_case4, 'b--')
ax[0, 1].plot(Arange / 1e-14, np.exp(marg4 - Z4), 'g')
ax[0, 1].plot(Arange / 1e-14, np.exp(marg4uni - Z4uniform), 'g--')
ax[0, 1].set_xlabel('$A~(10^{-14}\,\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$', fontsize=16)
ax[0, 1].set_ylabel('$p(A|d,H_4,I)$', fontsize=16)

# period posterior
marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(Arange))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))

ax[0, 2].plot(periodrange, periodpost_case4, 'b')
ax[0, 2].plot(periodrange, periodpost_uni_case4, 'b--')
ax[0, 2].plot(periodrange, np.exp(marg4 - Z4), 'g')
ax[0, 2].plot(periodrange, np.exp(marg4uni - Z4uniform), 'g--')
ax[0, 2].set_xlabel('$P$ (years)', fontsize=16)
ax[0, 2].set_ylabel('$p(P|d,H_4,I)$', fontsize=16)
ax[0, 2].set_xlim(periodrange[0], periodrange[-1])

# phi0 posterior
marg1 = np.apply_along_axis(logtrapz, 4, Lpost, np.diff(muGrange))
marg1uni = np.apply_along_axis(logtrapz, 4, Lpostuniform, np.diff(muGrange))
marg2 = np.apply_along_axis(logtrapz, 3, marg1, np.diff(periodrange))
marg2uni = np.apply_along_axis(logtrapz, 3, marg1uni, np.diff(periodrange))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(Arange))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))

ax[1, 0].plot(phi0range, phi0post_case4, 'b')
ax[1, 0].plot(phi0range, phi0post_uni_case4, 'b--')
ax[1, 0].plot(phi0range, np.exp(marg4 - Z4), 'g')
ax[1, 0].plot(phi0range, np.exp(marg4uni - Z4uniform), 'g--')
ax[1, 0].set_xlabel('$\phi_0$ (rads)', fontsize=16)
ax[1, 0].set_ylabel('$p(\phi_0|d,H_4,I)$', fontsize=16)
ax[1, 0].set_xlim(0, 2.0 * np.pi)

# muG posterior
marg1 = np.apply_along_axis(logtrapz, 3, Lpost, np.diff(periodrange))
marg1uni = np.apply_along_axis(logtrapz, 3, Lpostuniform, np.diff(periodrange))
marg2 = np.apply_along_axis(logtrapz, 2, marg1, np.diff(phi0range))
marg2uni = np.apply_along_axis(logtrapz, 2, marg1uni, np.diff(phi0range))
marg3 = np.apply_along_axis(logtrapz, 1, marg2, np.diff(Arange))
marg3uni = np.apply_along_axis(logtrapz, 1, marg2uni, np.diff(Arange))
marg4 = np.apply_along_axis(logtrapz, 0, marg3, np.diff(sysrange))
marg4uni = np.apply_along_axis(logtrapz, 0, marg3uni, np.diff(sysrange))

ax[1, 1].plot((muGrange - 6.67390e-11) / 1e-14, muGpost_case4, 'b')
ax[1, 1].plot((muGrange - 6.67390e-11) / 1e-14, muGpost_uni_case4, 'b--')
ax[1, 1].plot((muGrange - 6.67390e-11) / 1e-14, np.exp(marg4 - Z4), 'g')
ax[1, 1].plot((muGrange - 6.67390e-11) / 1e-14, np.exp(marg4uni - Z4uniform), 'g--')
ax[1, 1].set_xlabel(r'$\mu_G-6673.9~(10^{-14}\,\mathrm{m}^3\,\mathrm{s}^{-2}\,\mathrm{kg}^{-1})$', fontsize=16)
ax[1, 1].set_ylabel('$p(\mu_G|d,H_4,I)$', fontsize=16)

ax[1, 2].axis('off')

f.set_dpi(200)
f.savefig('hypothesis4.svg')

# 2D marginal for Case 4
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
fig.savefig('tc_case4_2d_marginal.svg')


# ============================================================
# Model comparison results (Schlamminger data)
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
