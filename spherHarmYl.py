# Copyright (c) Lund University, 2026.
#
# This file is subject to the terms and conditions defined in file 'LICENSE.txt', which
# is part of this source code package. No part of the package, including
# this file, may be copied, modified, propagated, or distributed except according to
# the terms contained in the file 'LICENSE.txt'.

# Authors: Lennart Lindegren and David Hobbs, Lund University, Sweden.

#######################################################################################

import numpy as np
from scipy.special import lpmv, gammaln


def spherHarmYl(l, alpha, delta):
    """For given order l (= 0, 1, 2, ...) returns the 2*l+1 real spherical
    harmonics Y_{l,m}(alpha,delta) for m = -l, -l+1, ..., l-1, l as an
    array of length 2*l+1.
    LL 2022-01-01 allowed alpha and delta to be arrays of many positions,
    returning one column of length 2*l+1 for each position
    """

    alpha = np.atleast_1d(np.asarray(alpha, dtype=float))
    delta = np.atleast_1d(np.asarray(delta, dtype=float))
    ns = len(alpha)  # number of positions

    Yl = np.zeros((2*l+1, ns))

    factor = np.sqrt((2*l+1) / (4*np.pi))

    # associated Legendre with Schmidt semi-normalisation:
    # plm[m, :] = Schmidt semi-normalized P_l^m(sin(delta))
    x = np.sin(delta)
    plm = np.zeros((l+1, ns))
    plm[0, :] = lpmv(0, l, x)
    for m in range(1, l+1):
        # Schmidt semi-normalisation factor: sqrt(2*(l-m)!/(l+m)!)
        # scipy lpmv does NOT include the Condon-Shortley phase (-1)^m,
        # but MATLAB's legendre(...,'sch') does, so we add it explicitly:
        log_norm = 0.5 * (np.log(2) + gammaln(l - m + 1) - gammaln(l + m + 1))
        plm[m, :] = ((-1)**m) * np.exp(log_norm) * lpmv(m, l, x)

    Yl[l, :] = factor * plm[0, :]

    a = alpha.reshape(1, ns)
    s1 = np.sin(a)
    c1 = np.cos(a)

    sm = s1.copy()
    cm = c1.copy()
    for m in range(1, l+1):
        Yl[l+m, :] = factor * plm[m, :] * cm
        Yl[l-m, :] = factor * plm[m, :] * sm
        tmp = sm * c1 + cm * s1
        cm = cm * c1 - sm * s1
        sm = tmp

    return Yl
