"""Direct-FSPS version of the PhotoIFU model, used for spectra and mfrac.

Ported from the PhotoIFU paper code; physics identical to the emulator model.

Adapted from the code of Mathews et al. (2023),
https://github.com/elijahmathews/MathewsEtAl2023, Copyright (c) 2023 Elijah
Mathews, MIT License (see LICENSE).
"""

import types

import numpy as np
from astropy.cosmology import WMAP9
from prospect.models.sedmodel import SedModel

from .emulator import massmet_to_logmass, massmet_to_logzsol
from .priors import (FastMassMet, FastTruncatedEvenStudentTFreeDeg2,
                     FastTruncatedNormal, FastUniform)


def xm(m, am=2.5*np.log10(np.exp(1.0)), m0=0.0):
    return np.exp(-1.0 * (m-m0)/am)

def ux(x, au=2.5*np.log10(np.exp(1.0)), u0=35.0):
    return -1.0 * au * np.arcsinh(0.5*x*np.exp(u0/au)) + u0

# Modify SedModel's predict method, since we need to convert the
# predicted fluxes to arsinh mags, assume they are log10 mags, and
# then convert back to linear flux.
def _predict(self, theta, obs=None, sps=None, **extras):
    s, p, x = self.sed(theta, obs, sps=sps, **extras)
    self._speccal = self.spec_calibration(obs=obs, **extras)
    if obs.get('logify_spectrum', False):
        s = np.log(s) + np.log(self._speccal)
    else:
        s *= self._speccal
    return s, xm(ux(p)), x

def to_dust1(dust1_fraction=None, dust1=None, dust2=None, **extras):
    return dust1_fraction*dust2

def zred_to_agebins(zred=None,agebins=None,amin=7.1295,nbins_sfh=7,**extras):
    tuniv = WMAP9.age(zred).value[0]*1e9
    tbinmax = (tuniv*0.9)
    if (zred[0] <= 3.):
        agelims = np.concatenate((
            np.array([0.0,7.47712]),
            np.linspace(8.0,np.log10(tbinmax),nbins_sfh-2),
            np.array([np.log10(tuniv)]),
        ))
    else:
        agelims = np.concatenate((
            np.linspace(amin,np.log10(tbinmax),nbins_sfh),
            np.array([np.log10(tuniv)]),
        ))
        agelims[0] = 0.0
        
    agebins = np.array([agelims[:-1], agelims[1:]])
    return agebins.T

def logmass_to_masses(massmet=None, logsfr_ratios=None, zred=None, **extras): 
    agebins = zred_to_agebins(zred=zred)
    logsfr_ratios = np.clip(logsfr_ratios,-10,10) # numerical issues...
    nbins = agebins.shape[0]
    sratios = np.exp(logsfr_ratios * np.log(10.0))
    dt = (10.0**agebins[:,1]-10.0**agebins[:,0])
    coeffs = np.array([ (1./np.prod(sratios[:i])) * (np.prod(dt[1:(i+1)]) / np.prod(dt[:i])) for i in range(nbins)])
    m1 = (np.exp(massmet[0] * np.log(10.0))) / coeffs.sum()
    return m1 * coeffs

def to_duste_gamma(log_duste_gamma=None, **extras):
    return 10.0**(log_duste_gamma)

def to_fagn(log_fagn=None, **extras):
    return 10.0**(log_fagn)

def to_agn_tau(log_agn_tau=None, **extras):
    return 10.0**(log_agn_tau)

def build_model_fsps(obs=None, sps=None, df=2, sigma=0.3, nbins_sfh=7, **extras):
    fit_order = ['massmet',
                 'logsfr_ratios',
                 'dust2',
                 'dust_index',
                 'dust1_fraction',
                 'log_fagn',
                 'log_agn_tau',
                 'gas_logz',
                 'zred',
                 'duste_qpah',
                 'duste_umin',
                 'log_duste_gamma']

    # -------------
    # MODEL_PARAMS
    model_params = {}

    # --- BASIC PARAMETERS ---
    model_params['zred'] = {'N': 1, 'isfree': False,
                            'init': obs["zred"],
                            'prior': FastUniform(a=1e-3, b=12.0)}
    
    model_params['add_igm_absorption'] = {'N': 1, 'isfree': False,
                                          'init': 1}
    
    model_params['add_agb_dust_model'] = {'N': 1, 'isfree': False,
                                          'init': True}
    
    model_params['pmetals'] = {'N': 1, 'isfree': False,
                               'init': -99}

    model_params['logmass'] = {'N': 1, 'isfree': False,
                              'depends_on': massmet_to_logmass,
                              'init': 10.0,
                              'units': 'Msun',
                              'prior': FastUniform(a=7.0, b=12.5)}

    model_params['logzsol'] = {'N': 1, 'isfree': False,
                               'init': -0.5,
                               'depends_on': massmet_to_logzsol,
                               'units': r'$\log (Z/Z_\odot)$',
                               'prior': FastUniform(a=-1.98, b=0.19)}

    model_params['massmet'] = {'N': 2, 'isfree': True,
                               'init': np.array([10, -0.5]),
                               'prior': FastMassMet(a=6.0, b=12.5)}

    # --- SFH ---
    model_params['sfh'] = {'N': 1, 'isfree': False,
                           'init': 0}
    
    model_params['mass'] = {'N': 1, 'isfree': False,
                            'init': 1.0,
                            'depends_on': logmass_to_masses}
    
    model_params['agebins'] = {'N': 1, 'isfree': False,
                               'init': [],
                               'depends_on': zred_to_agebins}
    
    model_params['logsfr_ratios'] = {'N': 6, 'isfree': True,
                                     'init': np.zeros(nbins_sfh - 1),
                                     'prior': FastTruncatedEvenStudentTFreeDeg2(hw=np.ones(6)*5.0,
                                                                                sig=np.ones(6)*0.3)}
    
    # --- IMF ---
    model_params['imf_type'] = {'N': 1, 'isfree': False,
                                'init': 1}

    # --- Dust Absorption ---
    model_params['dust_type'] = {'N': 1, 'isfree': False,
                                 'init': 4}
    
    model_params['dust1'] = {'N': 1, 'isfree': False,
                             'init': 1.0,
                             'depends_on': to_dust1}
    
    model_params['dust1_fraction'] = {'N': 1, 'isfree': True,
                                      'init': 1.0,
                                      'prior': FastTruncatedNormal(a=0.0, b=2.0, mu=1.0, sig=0.3)}

    model_params['dust2'] = {'N': 1, 'isfree': True,
                             'init': 0.0,
                             'units': '',
                             'prior': FastTruncatedNormal(a=0.0, b=4.0, mu=0.3, sig=1.0)}

    model_params['dust_index'] = {'N': 1, 'isfree': True,
                                  'init': 0.7,
                                  'units': '',
                                  'prior': FastUniform(a=-1.2, b=0.4)}
    
    model_params['dust1_index'] = {'N': 1, 'isfree': False,
                                   'init': -1.0}
    
    model_params['dust_tesc'] = {'N': 1, 'isfree': False,
                                 'init': 7.0}
    
    # --- Dust Emission ---
    model_params['add_dust_emission'] = {'N': 1, 'isfree': False,
                                         'init': 1}
    
    model_params['duste_qpah'] = {'N':1, 'isfree':True,
                                  'init': 2.0,
                                  'prior': FastTruncatedNormal(a=0.0, b=7.0, mu=2.0, sig=2.0)}

    model_params['duste_umin'] = {'N':1, 'isfree':True,
                                  'init': 1.0,
                                  'prior': FastTruncatedNormal(a=0.1, b=25.0, mu=1.0, sig=10.0)}
    
    model_params['duste_gamma'] = {'N': 1, 'isfree': False,
                                   'init': 0.01,
                                   'depends_on': to_duste_gamma}

    model_params['log_duste_gamma'] = {'N':1, 'isfree':True,
                                       'init': -2.0,
                                       'prior': FastTruncatedNormal(a=-4.0, b=0.0, mu=-2.0, sig=1.0)}

    # --- Nebular Emission ---
    model_params['add_neb_emission'] = {'N': 1, 'isfree': False,
                                        'init': True}
    
    model_params['add_neb_continuum'] = {'N': 1, 'isfree': False,
                                         'init': True}
    
    model_params['nebemlineinspec'] = {'N': 1, 'isfree': False,
                                       'init': True}
    
    model_params['gas_logz'] = {'N': 1, 'isfree': True,
                                'init': -0.5,
                                'units': r'log Z/Z_\odot',
                                'prior': FastUniform(a=-2.0, b=0.5)}
    
    model_params['gas_logu'] = {'N': 1, 'isfree': False,
                                'init': -1.0}

    # --- AGN dust ---
    model_params['add_agn_dust'] = {'N': 1, 'isfree': False,
                                    'init': True}
    
    model_params['fagn'] = {'N': 1, 'isfree': False,
                            'init': 0.01,
                            'depends_on': to_fagn}
    
    model_params['agn_tau'] = {'N': 1, 'isfree': False,
                               'init': 10.0,
                               'depends_on': to_agn_tau}
    
    model_params['log_fagn'] = {'N': 1, 'isfree': True,
                                'init': -7.0e-5,
                                'prior': FastUniform(a=-5.0, b=np.log10(3.0))}

    model_params['log_agn_tau'] = {'N': 1, 'isfree': True,
                                   'init': np.log10(20.0),
                                   'prior': FastUniform(a=np.log10(5.0), b=np.log10(150.0))}
    
    # --- Calibration ---
    model_params['phot_jitter'] = {'N': 1, 'isfree': False,
                                   'init': 0.0}
    
    # --- Smoothing ---
    model_params['sigma_smooth'] = {'N': 1, 'isfree': False,
                                    'init': 0.0}

    #---- Units ----
    model_params['peraa'] = {'N': 1, 'isfree': False, 'init': False}

    model_params['mass_units'] = {'N': 1, 'isfree': False, 'init': 'mformed'}

    agebins = zred_to_agebins(
        zred = [model_params['zred']['init']],
        nbins_sfh = nbins_sfh,
    )
    
    model_params['agebins']['N'] = 7
    model_params['agebins']['init'] = agebins
    
    model_params['mass']['N'] = nbins_sfh
    
    model_params['logsfr_ratios']['N'] = nbins_sfh - 1
    model_params['logsfr_ratios']['init'] = np.zeros(nbins_sfh-1)
    
    extra = [k for k in model_params.keys() if k not in fit_order]
    fit_order = fit_order + list(extra)
    
    new_model_params = [model_params[par] for par in fit_order]
    for (i, m) in enumerate(new_model_params):
        new_model_params[i]['name'] = fit_order[i]
        
    model_params = new_model_params
    
    model = SedModel(
        model_params,
        obs=obs,
        sps=sps,
    )

    model.predict = types.MethodType(_predict, model)

    return model
