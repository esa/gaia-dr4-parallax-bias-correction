# Copyright (c) Lund University, 2026.
#
# This file is subject to the terms and conditions defined in file 'LICENSE.txt', which
# is part of this source code package. No part of the package, including
# this file, may be copied, modified, propagated, or distributed except according to
# the terms contained in the file 'LICENSE.txt'.

# Authors: Lennart Lindegren and David Hobbs, Lund University, Sweden.

#######################################################################################

import numpy as np
from spherHarmYl import spherHarmYl


def spherHarmY(lmax, alpha, delta):
    """Returns an array with all (lmax+1)^2 real spherical harmonics Ylm
    of degree l <= lmax at point (alpha,delta). The order of Ylm is:
    (l,m) = (0,0), (1,-1), (1,0), (1,1), (2,-2), (2,-1), ..., (lmax,lmax).

    If k = 0, 1, 2, ..., (lmax+1)^2-1 is the index (base 0) of Ylm in Y,
    we have the following mapping k <-> (l,m):
    k = l*(l+1) + m
    l = floor(sqrt(k1))
    m = k - l*(l+1)
    For given l, the range of k is l^2 <= k <= (l+1)^2 - 1.

    The SH are normalised so that their RMS value on the sphere is
    1/sqrt(4*pi) = 0.282094791773878 (integral of square = 1)

    LL 2022-01-01 allowed alpha and delta to be arrays of many positions,
    returning one column of length (lmax+1)^2 for each position
    """

    ns = len(np.atleast_1d(alpha))  # number of positions

    Y = np.zeros(((lmax+1)**2, ns))
    k = 0
    for l in range(lmax+1):
        Y[k:k+2*l+1, :] = spherHarmYl(l, alpha, delta)
        k += 2*l + 1

    return Y
