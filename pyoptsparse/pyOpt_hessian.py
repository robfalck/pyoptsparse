"""
Finite-difference approximations of the Hessian of the Lagrangian, and helpers shared by the
Hessian evaluations in the Optimizer class.
"""

# Standard Python modules
from typing import Any

# External modules
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix


def unpackUserReturn(args: Any, funcName: str, returnName: str) -> tuple[Any, int]:
    """
    Split the return value of a user function into its value and fail flag.

    User functions may return either ``value`` or ``(value, fail)``.
    """
    if isinstance(args, tuple):
        if len(args) != 2:
            raise ValueError(f"The {funcName} function must return '{returnName}' or '{returnName}, fail'.")
        return args[0], int(args[1])
    if args is None:
        raise ValueError(
            f"No return values from user supplied {funcName} function. "
            + f"The function must return '{returnName}' or '{returnName}, fail'."
        )
    return args, 0


class FDHessian:
    """
    Finite-difference approximations of the Hessian of the Lagrangian and of Hessian-vector products.

    These use forward differences of the gradient of the Lagrangian, computed with the sensitivity
    function of the optimizer (``sens``). All quantities are in optimizer space, so the step is taken
    in the scaled design variables. The user functions are evaluated at the perturbed points directly,
    bypassing the optimizer cache and the history file.
    """

    def __init__(self, optimizer, step: float = 1e-7):
        """
        Parameters
        ----------
        optimizer : Optimizer
            The optimizer whose problem and sensitivity function are used.

        step : float
            Relative finite-difference step size.
        """
        self.optimizer = optimizer
        self.step = step

    def _lagrangianGradient(
        self, funcsSens: dict, sigma: float, lamNatural: npt.NDArray[np.floating]
    ) -> npt.NDArray[np.floating]:
        """
        Gradient of the optimizer-space Lagrangian, sigma*f + lam^T c, from a sensitivity dictionary.
        """
        optProb = self.optimizer.optProb
        grad = sigma * np.atleast_1d(optProb.processObjectiveGradient(funcsSens))
        if optProb.nCon > 0:
            gcon = optProb.processConstraintJacobian(funcsSens)
            rowp, colind, data = gcon["csr"]
            jac = csr_matrix((data, colind, rowp), shape=gcon["shape"])
            grad = grad + jac.T @ lamNatural
        return grad

    def _evalSens(self, x: npt.NDArray[np.floating]) -> tuple[dict, int]:
        """
        Evaluate the user functions and sensitivities at the optimizer-space point x.
        """
        optProb = self.optimizer.optProb
        xuser = optProb.processXtoDict(optProb._mapXtoUser(x))
        funcs, fail = unpackUserReturn(optProb.objFun(xuser), "objective", "funcs")
        for key, val in funcs.items():
            funcs[key] = np.real(val)
        funcsSens, sensFail = unpackUserReturn(self.optimizer.sens(xuser, funcs), "sensitivity", "funcsSens")
        return funcsSens, max(fail, sensFail)

    def hessvec(
        self,
        x: npt.NDArray[np.floating],
        sigma: float,
        lam: npt.NDArray[np.floating],
        v: npt.NDArray[np.floating],
        funcsSens: dict,
    ) -> tuple[npt.NDArray[np.floating], int]:
        """
        Approximate the optimizer-space Hessian-vector product H(x) v.

        Parameters
        ----------
        x : array
            Optimizer-space design variables.
        sigma : float
            Objective multiplier.
        lam : array
            Optimizer constraint multipliers, with the convention L = sigma*f + lam^T c.
        v : array
            Optimizer-space vector.
        funcsSens : dict
            User sensitivities at x.
        """
        vNorm = np.linalg.norm(v)
        if vNorm == 0.0:
            return np.zeros_like(x), 0
        lamNatural = self.optimizer.optProb._mapNaturalMultipliers(lam)
        grad0 = self._lagrangianGradient(funcsSens, sigma, lamNatural)
        h = self.step * (1.0 + np.linalg.norm(x)) / vNorm
        funcsSensPert, fail = self._evalSens(x + h * v)
        grad1 = self._lagrangianGradient(funcsSensPert, sigma, lamNatural)
        return (grad1 - grad0) / h, fail

    def hessian(
        self,
        x: npt.NDArray[np.floating],
        sigma: float,
        lam: npt.NDArray[np.floating],
        funcsSens: dict,
    ) -> tuple[npt.NDArray[np.floating], int]:
        """
        Approximate the optimizer-space Hessian in the lower-triangle structure (hessRows, hessCols),
        one column at a time. Each entry is the average of the two symmetric finite-difference estimates.
        """
        optProb = self.optimizer.optProb
        rows = optProb.hessRows
        cols = optProb.hessCols
        values = np.zeros(len(rows))
        lamNatural = optProb._mapNaturalMultipliers(lam)
        grad0 = self._lagrangianGradient(funcsSens, sigma, lamNatural)
        masterFail = 0
        for j in range(optProb.ndvs):
            inCol = np.nonzero(cols == j)[0]
            inRow = np.nonzero(rows == j)[0]
            if len(inCol) == 0 and len(inRow) == 0:
                continue
            h = self.step * (1.0 + abs(x[j]))
            xPert = x.copy()
            xPert[j] += h
            funcsSensPert, fail = self._evalSens(xPert)
            masterFail = max(masterFail, fail)
            column = (self._lagrangianGradient(funcsSensPert, sigma, lamNatural) - grad0) / h
            values[inCol] += 0.5 * column[rows[inCol]]
            values[inRow] += 0.5 * column[cols[inRow]]
        return values, masterFail
