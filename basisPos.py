# Copyright (c) Lund University, 2026.
#
# This file is subject to the terms and conditions defined in file 'LICENSE.txt', which
# is part of this source code package. No part of the package, including
# this file, may be copied, modified, propagated, or distributed except according to
# the terms contained in the file 'LICENSE.txt'.

# Authors: Lennart Lindegren and David Hobbs, Lund University, Sweden.

#######################################################################################

import numpy as np
from spherHarmY import spherHarmY


def basisPos(lMax, alpha, delta):
    """Basis functions for positional dependence, using spherical harmonics.
    Calculate spherical harmonics (SH) y_lm(alpha,delta) for l=0...lMax.
    y_lm is a matrix of dimension [ny,ns] where ny = (lMax+1)^2 is the number
    of SH and ns = number of sources (length of alpha, delta).
    lm is a matrix of dimension [ny,2] containing l and m for each harmonic.
    LL 2022-10-09
    """

    # create a table giving the degree (l) and order (m) of each SH as
    # provided by spherHarmY:
    ny = (lMax + 1)**2  # number of SH
    lm = np.zeros((ny, 2), dtype=int)
    iy = 0
    for l in range(lMax+1):
        for m in range(-l, l+1):
            lm[iy, :] = [l, m]
            iy += 1

    # normalisation sqrt(4*pi) gives RMS = 1 on the sphere:
    y_lm = np.sqrt(4*np.pi) * spherHarmY(lMax, alpha, delta)

    return y_lm, lm
