# Standard Python modules
import argparse

# External modules
import numpy as np

# First party modules
from pyoptsparse import OPT, Optimization

parser = argparse.ArgumentParser()
parser.add_argument("--opt", help="optimizer", type=str, default="SLSQP")
parser.add_argument(
    "--hess", help="use Hessians (IPOPT, Uno) or Hessian-vector products (Uno)", type=str, choices=["hess", "hessvec"]
)
args = parser.parse_args()
optOptions = {}


def objfunc(xdict):
    x = xdict["xvars"]
    funcs = {}
    funcs["obj"] = x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
    funcs["con1"] = x[0] * x[1] * x[2] * x[3]
    funcs["con2"] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]
    fail = False
    return funcs, fail


def sens(xdict, funcs):
    x = xdict["xvars"]
    funcsSens = {}
    funcsSens["obj"] = {
        "xvars": np.array(
            [x[0] * x[3] + x[3] * (x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1.0, x[0] * (x[0] + x[1] + x[2])]
        )
    }
    jac = [[x[1] * x[2] * x[3], x[0] * x[2] * x[3], x[0] * x[1] * x[3], x[0] * x[1] * x[2]]]
    funcsSens["con1"] = {"xvars": jac}
    jac = [[2.0 * x[0], 2.0 * x[1], 2.0 * x[2], 2.0 * x[3]]]
    funcsSens["con2"] = {"xvars": jac}
    fail = False
    return funcsSens, fail


def hess(xdict, funcs, sigma, lambdas):
    """Hessian of the Lagrangian, sigma * obj + lambdas["con1"] * con1 + lambdas["con2"] * con2"""
    x = xdict["xvars"]
    # Only the lower triangle is used
    H = np.zeros((4, 4))
    H[0, 0] = sigma * 2.0 * x[3]
    H[1, 0] = sigma * x[3]
    H[2, 0] = sigma * x[3]
    H[3, 0] = sigma * (2.0 * x[0] + x[1] + x[2])
    H[3, 1] = sigma * x[0]
    H[3, 2] = sigma * x[0]
    for i in range(4):
        H[i, i] += lambdas["con2"][0] * 2.0
        for j in range(i):
            k, m = {0, 1, 2, 3} - {i, j}
            H[i, j] += lambdas["con1"][0] * x[k] * x[m]
    fail = False
    return {"xvars": {"xvars": H}}, fail


def hessvec(xdict, funcs, sigma, lambdas, vdict):
    """Product of the Hessian of the Lagrangian and the vector in vdict"""
    H = hess(xdict, funcs, sigma, lambdas)[0]["xvars"]["xvars"]
    # Fill in the upper triangle
    H = H + np.tril(H, -1).T
    fail = False
    return {"xvars": H @ vdict["xvars"]}, fail


# Optimization Object
optProb = Optimization(
    "HS071 Constraint Problem",
    objfunc,
    hess=hess if args.hess == "hess" else None,
    hessvec=hessvec if args.hess == "hessvec" else None,
)

# Design Variables
x0 = [1.0, 5.0, 5.0, 1.0]
optProb.addVarGroup("xvars", 4, lower=1, upper=5, value=x0)

# Constraints
# optProb.addCon('con1', lower=25, upper=1e19)
optProb.addCon("con1", lower=25)
# optProb.addCon('con2', lower=40, upper=40)
optProb.addCon("con2", lower=40, upper=40)

# Objective
optProb.addObj("obj")

# Check optimization problem:
print(optProb)

# Optimizer
opt = OPT(args.opt, options=optOptions)

# Solution
sol = opt(optProb, sens=sens)

# Check Solution
print(sol)
