import jax.numpy as jnp
from .utils import (PI2, _SRECTG, _blank_where, _dummy_where, _length_scale,
                    _is_edge, _on_fault_edge, _snap_offset)


def SPOINT(ALP, X, Y, D, SD, CD, DISL1, DISL2, DISL3, compute_strain=True,
           return_iret=False):
    """
    Surface displacement, strain, tilt due to buried point source 
    in a semi-infinite medium.

    Parameters
    ----------
    ALP : float or JAX array
        Medium constant. myu/(lambda+myu)
    X, Y : JAX array
        Coordinate of station.
    D : float or JAX array
        Source depth.
    SD, CD : float or JAX array
        Sine, cosine of dip-angle. 
        (Unlike the FORTRAN, no exact CD=0.0, SD=+/-1.0 is needed for a
        vertical fault: the formulae hold at and next to cos(dip) = 0.)
    DISL1, DISL2, DISL3 : float or JAX array
        Strike-, dip- and tensile-dislocation.
    compute_strain : bool, default True
        Option to calculate the spatial derivative of the displacement. 
        New in the JAX implementation.
    return_iret : bool, default False
        Return the singularity flag. New in the JAX implementation.

    Returns
    -------
    U : list of JAX array
        If `compute_strain` is `True`, 
        U is a list of 3 displacements and 6 spatial derivatives:
        [U1, U2, U3, U11, U12, U21, U22, U31, U32]
        If `False`, U is a list of 3 displacements only:
        [U1, U2, U3]
        Stations flagged by `IRET` are returned as exactly zero.

        U1, U2, U3 : JAX array
            Displacement. unit = (unit of dislocation) / area
        U11, U12, U21, U22 : JAX array
            Strain. unit = (unit of dislocation) / (unit of X,Y,D) / area
        U31, U32 : JAX array
            Tilt. unit = (unit of dislocation) / (unit of X,Y,D) / area

    Notes
    -----
    Original FORTRAN code was written by Y.Okada in Jan. 1985.
    JAX implementation by M.Someya in 2026.
    """

    # The only singularity of the point-source solution.  The original FORTRAN
    # has no test for it and returns NaN; DC3D0 does flag it, so the same rule
    # is applied here.
    singular = (X**2 + Y**2 + D**2) == 0.0
    IRET = jnp.where(singular, 1, jnp.zeros_like(X, dtype=jnp.int32))
    X, Y = _dummy_where(singular, X, Y)

    # Initialization
    if compute_strain:
        U1, U2, U3, U11, U12, U21, U22, U31, U32 = [jnp.zeros_like(X) for _ in range(9)]
    else:
        U1, U2, U3 = [jnp.zeros_like(X) for _ in range(3)]


    P = Y * CD + D * SD
    Q = Y * SD - D * CD
    X2 = X**2
    Y2 = Y**2
    XY = X * Y
    D2 = D**2
    R2 = X2 + Y2 + D2
    R = jnp.sqrt(R2)
    R3 = R**3
    R5 = R**5
    QR = 3.0 * Q / R5
    RD = R + D
    R12 = 1.0 / (R * RD**2)
    R32 = R12 * (2.0 * R + D) / R2
    R33 = R12 * (3.0 * R + D) / (R2 * RD)

    A1 =  ALP * Y * (R12 - X2 * R33)
    A2 =  ALP * X * (R12 - Y2 * R33)
    A3 =  ALP * X / R3 - A2
    A4 = -ALP * XY * R32
    A5 =  ALP * (1.0 / (R * RD) - X2 * R32)


    if compute_strain:
        R4 = R**4
        S = P * SD + Q * CD
        XR  = 5.0 * X2 / R2
        YR  = 5.0 * Y2 / R2
        XYR = 5.0 * XY / R2
        DR  = 5.0 * D / R2
        R53 = R12 * (8.0 * R2 + 9.0 * R * D + 3.0 * D2) / (R4 * RD)
        R54 = R12 * (5.0 * R2 + 4.0 * R * D +       D2) / R3 * R12

        B1 =  ALP * (-3.0 * XY * R33      + 3.0 * X2 * XY * R54)
        B2 =  ALP * (1.0 / R3 - 3.0 * R12 + 3.0 * X2 * Y2 * R54)
        B3 =  ALP * (1.0 / R3 - 3.0 * X2 / R5) - B2
        B4 = -ALP * 3.0 * XY / R5 - B1
        C1 = -ALP * Y * (R32 - X2 * R53)
        C2 = -ALP * X * (R32 - Y2 * R53)
        C3 = -ALP * 3.0 * X * D / R5 - C2



    # STRIKE-SLIP CONTRIBUTION
    UN = DISL1 / PI2
    QRX = QR * X
    U1 = U1 - UN * (QRX * X + A1 * SD)
    U2 = U2 - UN * (QRX * Y + A2 * SD)
    U3 = U3 - UN * (QRX * D + A4 * SD)

    if compute_strain:
        FX = 3.0 * X / R5 * SD
        U11 = U11 - UN * ( QRX *    (2.0 - XR)          + B1 * SD)
        U12 = U12 - UN * (-QRX * XYR           + FX * X + B2 * SD)
        U21 = U21 - UN * ( QR * Y * (1.0 - XR)          + B2 * SD)
        U22 = U22 - UN * ( QRX *    (1.0 - YR) + FX * Y + B4 * SD)
        U31 = U31 - UN * ( QR * D * (1.0 - XR)          + C1 * SD)
        U32 = U32 - UN * (-QRX * DR * Y        + FX * D + C2 * SD)


    # DIP-SLIP CONTRIBUTION
    UN = DISL2 / PI2
    SDCD = SD * CD
    QRP = QR * P
    U1 = U1 - UN * (QRP * X - A3 * SDCD)
    U2 = U2 - UN * (QRP * Y - A1 * SDCD)
    U3 = U3 - UN * (QRP * D - A5 * SDCD)

    if compute_strain:
        FS = 3.0 * S / R5
        U11 = U11 - UN * ( QRP * (1.0 - XR)          - B3 * SDCD)
        U12 = U12 - UN * (-QRP * XYR        + FS * X - B1 * SDCD)
        U21 = U21 - UN * (-QRP * XYR                 - B1 * SDCD)
        U22 = U22 - UN * ( QRP * (1.0 - YR) + FS * Y - B2 * SDCD)
        U31 = U31 - UN * (-QRP * DR * X              - C3 * SDCD)
        U32 = U32 - UN * (-QRP * DR * Y     + FS * D - C1 * SDCD)


    # TENSILE-FAULT CONTRIBUTION
    UN = DISL3 / PI2
    SDSD = SD**2
    QRQ = QR * Q
    U1 = U1 + UN * (QRQ * X - A3 * SDSD)
    U2 = U2 + UN * (QRQ * Y - A1 * SDSD)
    U3 = U3 + UN * (QRQ * D - A5 * SDSD)

    if compute_strain:
        FQ = 2.0 * QR * SD
        U11 = U11 + UN * ( QRQ * (1.0 - XR)          - B3 * SDSD)
        U12 = U12 + UN * (-QRQ * XYR        + FQ * X - B1 * SDSD)
        U21 = U21 + UN * (-QRQ * XYR                 - B1 * SDSD)
        U22 = U22 + UN * ( QRQ * (1.0 - YR) + FQ * Y - B2 * SDSD)
        U31 = U31 + UN * (-QRQ * DR * X              - C3 * SDSD)
        U32 = U32 + UN * (-QRQ * DR * Y     + FQ * D - C1 * SDSD)


    if compute_strain:
        U = [U1, U2, U3, U11, U12, U21, U22, U31, U32]
    else:
        U = [U1, U2, U3]
    U = _blank_where(singular, U)

    return (U, IRET) if return_iret else U




def SRECTF(ALP, X, Y, DEP, AL, AW, SD, CD, DISL1, DISL2, DISL3, compute_strain=True,
           return_iret=False):
    """
    Surface displacements, strains and tilts due to rectangular fault in a half-space.

    Parameters
    ----------
    ALP : float or JAX array
        Medium constant. myu/(lambda+myu)
    X, Y : JAX array
        Coordinate of station.
    D : float or JAX array
        Source depth.
    AL, AW : float or JAX array
        Length and width of fault.
    SD, CD : float or JAX array
        Sin, Cosine of dip-angle. 
        (Unlike the FORTRAN, no exact CD=0.0, SD=+/-1.0 is needed for a
        vertical fault: the formulae hold at and next to cos(dip) = 0.)
    DISL1, DISL2, DISL3 : float or JAX array
        Strike-, dip- and tensile-dislocation.
    compute_strain : bool, default True
        Option to calculate the spatial derivative of the displacement. 
        New in the JAX implementation.
    return_iret : bool, default False
        Return the singularity flag. New in the JAX implementation.

    Returns
    -------
    U : list of JAX array
        If `compute_strain` is `True`, 
        U is a list of 3 displacements and 6 spatial derivatives:
        [U1, U2, U3, U11, U12, U21, U22, U31, U32]
        If `False`, U is a list of 3 displacements only:
        [U1, U2, U3]
        Stations flagged by `IRET` are returned as exactly zero.

        U1, U2, U3 : JAX array
            Displacement. unit = (unit of dislocation) 
        U11, U12, U21, U22 : JAX array
            Strain. unit = (unit of dislocation) / (unit of X,Y, ... , AW)
        U31, U32 : JAX array
            Tilt. unit = (unit of dislocation) / (unit of X,Y, ... , AW)

    Notes
    -----
    Original FORTRAN code was written by Y.Okada in Jan. 1985.
    JAX implementation by M.Someya in 2026.

    Subfunction used ... _SRECTG
    """
        
    # Initialization
    N_variable = 9 if compute_strain else 3
    U = [jnp.zeros_like(X) for _ in range(N_variable)]


    P = Y * CD + DEP * SD
    Q = Y * SD - DEP * CD

    # Same singular-case test that DC3D uses, so the surface and the depth
    # formulation agree on which stations are unusable.
    scale = _length_scale(AL, AW, reference=X)
    xi, et = [X, X - AL], [P, P - AW]
    dxi, det = [[_snap_offset(v, scale) for v in w] for w in (xi, et)]
    dq = _snap_offset(Q, scale)
    singular = _is_edge(*[v + d for v, d in zip(xi, dxi)],
                        *[v + d for v, d in zip(et, det)], Q + dq)

    # XI, ET and Q are snapped, as DC3D does.  A rounding error away from the line
    # XI = Q = 0 or ET = Q = 0 the derivatives at one corner are ~1/distance, and
    # their cancellation between the corners leaves no digits.
    Q = Q + dq
    IRET = jnp.where(singular, 1, jnp.zeros_like(X, dtype=jnp.int32))


    # How close to the extension of a fault edge counts as on it, from the nearer
    # corner and shared, so that all corners take the same branch in `_SRECTG`.
    # Zero (guard off) between the two ends of the edge.
    eps = jnp.finfo(jnp.asarray(X).dtype).eps
    xi_line = eps * jnp.where(X < 0.0, X, jnp.maximum(X - AL, 0.0))**2
    et_line = eps * jnp.minimum(jnp.maximum(P, P - AW), 0.0)**2

    for K in [1, 2]:
        ET = (P if (K == 1) else P - AW) + det[K - 1]
        for J in [1, 2]:
            XI = (X if (J == 1) else X - AL) + dxi[J - 1]
            SIGN = (1.0 if (J + K != 3) else -1.0)

            # Dummy geometry for the singular stations; see `_dummy_where`.
            XI_s, ET_s, Q_s = _dummy_where(singular, XI, ET, Q)

            DU = _SRECTG(
                ALP, XI_s, ET_s, Q_s, SD, CD, DISL1, DISL2, DISL3, compute_strain,
                xi_line, et_line
            )

            for I in range(N_variable):
                U[I] = U[I] + SIGN * DU[I]

    U = _blank_where(singular, U)

    return (U, IRET) if return_iret else U
    

