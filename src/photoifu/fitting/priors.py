"""Priors of the PhotoIFU production model.

Ported from the code used for Zhu et al. (PhotoIFU paper); they follow the
Parrot/Prospector-beta setup of Mathews et al. (2023). Changes from the paper
code: ``-np.infty`` (removed in NumPy 2) is written as ``-np.inf``, and the scalar
branch of ``FastTruncatedNormal`` returns ``-inf`` outside its bounds instead
of ``None``. Nested sampling only evaluates the prior inside its bounds, so
neither change affects a fit.

Adapted from the code of Mathews et al. (2023),
https://github.com/elijahmathews/MathewsEtAl2023, Copyright (c) 2023 Elijah
Mathews, MIT License (see LICENSE).
"""

import numpy as np
from prospect.models import priors
from scipy.special import erf, erfinv

from .data import data_path

massmet_file = data_path("gallazzi_05_massmet.txt")

# A faster uniform distribution. Give it a lower bound `a` and
# an upper bound `b`.
class FastUniform(priors.Prior):

    prior_params = ['a', 'b']

    def __init__(self, a=0.0, b=1.0, parnames=[], name='', ):
        if len(parnames) == 0:
            parnames = self.prior_params
        assert len(parnames) == len(self.prior_params)

        self.alias = dict(zip(self.prior_params, parnames))
        self.params = {}

        self.name = name

        self.a, self.b = a, b

        if self.b <= self.a:
            raise ValueError('b must be greater than a')

        self.diffthing = b - a
        self.pdfval = 1.0 / (b - a)
        self.logpdfval = np.log(self.pdfval)

    def __len__(self):
        return 1

    def __call__(self, x):
        if not hasattr(x, "__len__"):
            if self.a <= x <= self.b:
                return self.logpdfval
            else:
                return -np.inf
        else:
            return [self.logpdfval if (self.a <= xi <= self.b) else -np.inf for xi in x]

    def scale(self):
        return 0.5 * self.diffthing

    def loc(self):
        return 0.5 * (self.a + self.b)

    def unit_transform(self, x):
        return (x * self.diffthing) + self.a

    def sample(self):
        return self.unit_transform(np.random.rand())


# A faster truncated normal distribution. Give it a lower bound `a`,
# a upper bound `b`, a mean `mu`, and a standard deviation `sig`.
class FastTruncatedNormal(priors.Prior):

    prior_params = ['a', 'b', 'mu', 'sig']

    def __init__(self, a=-1.0, b=1.0, mu=0.0, sig=1.0, parnames=[], name='', ):
        if len(parnames) == 0:
            parnames = self.prior_params
        assert len(parnames) == len(self.prior_params)

        self.alias = dict(zip(self.prior_params, parnames))
        self.params = {}

        self.name = name

        self.a, self.b, self.mu, self.sig = a, b, mu, sig

        if self.b <= self.a:
            raise ValueError('b must be greater than a')

        self.alpha = (self.a - self.mu) / self.sig
        self.beta = (self.b - self.mu) / self.sig

        self.A = erf(self.alpha / np.sqrt(2.0))
        self.B = erf(self.beta / np.sqrt(2.0))

    def xi(self, x):
        return (x - self.mu) / self.sig

    def phi(self, x):
        return np.sqrt(2.0 / (self.sig**2.0 * np.pi)) * np.exp(-0.5 * self.xi(x)**2.0)

    def __len__(self):
        return 1

    def __call__(self, x):
        # if self.a <= x <= self.b:
        #     return np.log(self.phi(x) / (self.B - self.A))
        # else:
        #     return -np.inf
        if not hasattr(x, "__len__"):
            if self.a <= x <= self.b:
                return np.log(self.phi(x) / (self.B - self.A))
            else:
                return -np.inf
        else:
            return [np.log(self.phi(xi) / (self.B - self.A)) if (self.a <= xi <= self.b) else -np.inf for xi in x]

    def scale(self):
        return self.sig

    def loc(self):
        return self.mu

    def unit_transform(self, x):
        return self.sig * np.sqrt(2.0) * erfinv((self.B - self.A) * x + self.A) + self.mu

    def sample(self):
        return self.unit_transform(np.random.rand())


# This is a sort of Student's t-distribution that allows
# for truncation and rescaling, but it requires nu = 2 and mu = 0
# and for the truncation limits to be equidistant from mu. Give it
# the half-width of truncation (i.e. if you want it truncated to the
# domain (-5, 5), give it `hw = 5`) and the rescaled standard
# devation `sig`. Kinda hacky but it works.
class FastTruncatedEvenStudentTFreeDeg2(priors.Prior):

    prior_params = ['hw', 'sig']

    def __init__(self, hw=0.0, sig=1.0, parnames=[], name='', ):
        if len(parnames) == 0:
            parnames = self.prior_params
        assert len(parnames) == len(self.prior_params)

        self.alias = dict(zip(self.prior_params, parnames))
        self.params = {}

        self.name = name

        self.hw, self.sig = hw, sig

        if np.any(self.hw <= 0.0):
            raise ValueError('hw must be greater than 0.0')

        if np.any(self.sig <= 0.0):
            raise ValueError('sig must be greater than 0.0')

        self.const1 = np.sqrt(1.0 + 0.5*(self.hw**2.0))
        self.const2 = 2.0 * self.sig * self.hw
        self.const3 = self.const2**2.0
        self.const4 = 2.0 * (self.hw**2.0)

    def __len__(self):
        return len(self.hw)

    def __call__(self, x):
        if not hasattr(x, "__len__"):
            if np.abs(x) <= self.hw:
                return np.log(self.const1 / (self.const2 * (1 + 0.5*(x / self.sig)**2.0)**1.5))
            else:
                return -np.inf
        else:
            ret = np.log(self.const1 / (self.const2 * (1 + 0.5*(x / self.sig)**2.0)**1.5))
            bad = np.abs(x) > self.hw
            ret[bad] = -np.inf
            return ret

    def scale(self):
        return self.sig

    def loc(self):
        return 0.0

    def invcdf_numerator(self, x):
        return -1.0 * (self.const3 * x**2.0 - self.const3 * x + (self.sig * self.hw)**2.0)

    def invcdf_denominator(self, x):
        return self.const4 * x**2.0 - self.const4 * x - self.sig**2.0

    def unit_transform(self, x):
        f = (((x > 0.5) & (x <= 1.0)) * np.sqrt(self.invcdf_numerator(x) / self.invcdf_denominator(x)) -
             ((x >= 0.0) & (x <= 0.5)) * np.sqrt(self.invcdf_numerator(x) / self.invcdf_denominator(x)))
        return f

    def sample(self):
        return self.unit_transform(np.random.rand())


# A faster mass-metallicity prior, essentially combining
# the FastUniform and FastTruncatedNormal distributions above.
# Provide it the lower and upper limits for the mass prior (`a`
# and `b`) along with the filepath for the Gallazzi et al. 2005
# data table `fp`.
class FastMassMet(priors.Prior):

    prior_params = ['a', 'b']

    def __init__(self, a=6.0, b=12.5, fp=None):
        self.mass_dist = FastUniform(a=a, b=b)
        self.massmet = np.loadtxt(massmet_file if fp is None else fp)
        self.params = {}

    def __len__(self):
        return 2

    def scale(self, mass):
        upper_84 = np.interp(mass, self.massmet[:, 0], self.massmet[:, 3])
        lower_16 = np.interp(mass, self.massmet[:, 0], self.massmet[:, 2])
        return (upper_84-lower_16)

    def loc(self, mass):
        return np.interp(mass, self.massmet[:, 0], self.massmet[:, 1])

    @property
    def range(self):
        return ((self.mass_dist.a, self.mass_dist.b), (-1.98, 0.19))

    def bounds(self, **kwargs):
        if len(kwargs) > 0:
            self.update(**kwargs)
        return self.range

    def __call__(self, x, **kwargs):
        if len(kwargs) > 0:
            self.update(**kwargs)
        p = np.zeros_like(x)
        if x.shape == (2,):
            p[0] = self.mass_dist(x[0])
            met_dist = FastTruncatedNormal(a=-1.98, b=0.19, mu=self.loc(x[0]), sig=self.scale(x[0]))
            p[1] = met_dist(x[1])
        else:
            p[..., 0] = [self.mass_dist(mass_i) for mass_i in x[..., 0]]
            met_dists = [FastTruncatedNormal(a=-1.98, b=0.19, mu=self.loc(mass_i), sig=self.scale(mass_i)) for mass_i in x[..., 0]]
            p[..., 1] = [met_dists[i](met_i) for (i, met_i) in enumerate(x[..., 1])]
        return p

    def sample(self, nsample=None, **kwargs):
        if len(kwargs) > 0:
            self.update(**kwargs)
        mass = self.mass_dist.sample()
        met_dist = FastTruncatedNormal(a=-1.98, b=0.19, mu=self.loc(mass), sig=self.scale(mass))
        met = met_dist.sample()

        return np.array([mass, met])

    def unit_transform(self, x, **kwargs):
        if len(kwargs) > 0:
            self.update(**kwargs)
        mass = self.mass_dist.unit_transform(x[0])
        met_dist = FastTruncatedNormal(a=-1.98, b=0.19, mu=self.loc(mass), sig=self.scale(mass))
        met = met_dist.unit_transform(x[1])

        return np.array([mass, met])
