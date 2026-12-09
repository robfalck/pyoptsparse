"""Tests for the Hessian of the Lagrangian and Hessian-vector products"""

# Standard Python modules
import contextlib
import io
import os
import tempfile
import time
import unittest

# External modules
import numpy as np
from numpy.testing import assert_allclose
from parameterized import parameterized

# First party modules
from pyoptsparse import OPT, History, Optimization, Optimizer
from pyoptsparse.pyOpt_MPI import MPI

# HS071 with the design variables split into a group "a" (x0, x1, x2) and a scalar "b" (x3),
# so that the Hessian has off-diagonal blocks. Two constraints are added that are inactive at
# the optimum: a nonlinear two-sided constraint and a linear constraint.
fStar = 17.0140172
xStar = {"a": (1.0, 4.743, 3.82115), "b": 1.37941}


def toVec(xdict):
    return np.concatenate([np.atleast_1d(xdict["a"]), np.atleast_1d(xdict["b"])])


def objfunc(xdict):
    x = toVec(xdict)
    funcs = {
        "obj": x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
        "con": [x[0] * x[1] * x[2] * x[3], x @ x],
        "con2": x[0] * x[3] + x[1] ** 2,
    }
    return funcs, False


def sens(xdict, funcs):
    x = toVec(xdict)
    gobj = [x[0] * x[3] + x[3] * (x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1.0, x[0] * (x[0] + x[1] + x[2])]
    jcon = np.array([[x[1] * x[2] * x[3], x[0] * x[2] * x[3], x[0] * x[1] * x[3], x[0] * x[1] * x[2]], 2.0 * x])
    jcon2 = np.array([[x[3], 2.0 * x[1], 0.0, x[0]]])
    funcsSens = {
        "obj": {"a": gobj[:3], "b": gobj[3]},
        "con": {"a": jcon[:, :3], "b": jcon[:, 3:]},
        "con2": {"a": jcon2[:, :3], "b": jcon2[:, 3:]},
    }
    return funcsSens, False


def fullHessian(x, sigma, lambdas):
    """User-space Hessian of sigma*f + lam^T c as a dense 4x4 matrix."""
    lam = lambdas["con"]
    lam2 = np.atleast_1d(lambdas["con2"])[0]
    s = 2 * x[0] + x[1] + x[2]
    H = sigma * np.array(
        [
            [2 * x[3], x[3], x[3], s],
            [x[3], 0, 0, x[0]],
            [x[3], 0, 0, x[0]],
            [s, x[0], x[0], 0],
        ]
    )
    H += lam[0] * np.array(
        [
            [0, x[2] * x[3], x[1] * x[3], x[1] * x[2]],
            [x[2] * x[3], 0, x[0] * x[3], x[0] * x[2]],
            [x[1] * x[3], x[0] * x[3], 0, x[0] * x[1]],
            [x[1] * x[2], x[0] * x[2], x[0] * x[1], 0],
        ]
    )
    H += lam[1] * 2.0 * np.eye(4)
    H += lam2 * np.array([[0, 0, 0, 1], [0, 2, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
    return H


def hess(xdict, funcs, sigma, lambdas):
    H = fullHessian(toVec(xdict), sigma, lambdas)
    return {"a": {"a": H[:3, :3]}, "b": {"a": H[3:, :3], "b": H[3, 3]}}, False


def hessvec(xdict, funcs, sigma, lambdas, vdict):
    Hv = fullHessian(toVec(xdict), sigma, lambdas) @ toVec(vdict)
    return {"a": Hv[:3], "b": Hv[3]}, False


def setupOptProb(objFun=objfunc, hess=None, comm=None, declareBlocks=True):
    optProb = Optimization("HS071 split", objFun, comm=comm, sens=sens, hess=hess)
    optProb.addVarGroup("a", 3, lower=1, upper=5, value=[1.0, 5.0, 5.0], scale=[0.5, 2.0, 1.0], offset=[0.1, 0.0, -0.2])
    optProb.addVar("b", lower=1, upper=5, value=1.0, scale=3.0, offset=0.3)
    optProb.addConGroup("con", 2, lower=[25, 40], upper=[None, 40], scale=[0.1, 2.0])
    optProb.addConGroup("con2", 1, lower=1.0, upper=100.0, scale=0.5)
    optProb.addObj("obj", scale=0.3)
    optProb.addConGroup(
        "lin", 1, upper=20.0, linear=True, wrt=["a", "b"], jac={"a": np.ones((1, 3)), "b": np.ones((1, 1))}
    )
    if declareBlocks:
        optProb.addHessianBlock("a", "a")
        optProb.addHessianBlock("b", "a")
        optProb.addHessianBlock("b", "b")
    return optProb


def setupOptimizer(optProb, oneSided=False, hess=None, hessvec=None, supports=True):
    """
    Set up a bare Optimizer the same way the optimizer wrappers do, so that the Hessian
    machinery can be tested independently of any optimizer.
    """
    opt = Optimizer("Test", "Local Optimizer")
    opt.supportsHess = supports
    opt.supportsHessvec = supports
    opt.jacType = "dense2d"
    opt.startTime = time.time()
    opt.optProb = optProb
    optProb.finalize()
    opt._setHistory(None, None)
    opt._setInitialCacheValues()
    opt._setSens(sens, None, None)
    indices, _, _, fact = optProb.getOrdering(["ne", "ni", "le", "li"], oneSided=oneSided)
    optProb.jacIndices = indices
    optProb.fact = fact
    optProb.offset = np.zeros(len(indices))
    opt._setHess(hess, hessvec)
    return opt


def lowerToDense(optProb, values):
    H = np.zeros((optProb.ndvs, optProb.ndvs))
    H[optProb.hessRows, optProb.hessCols] = values
    H[optProb.hessCols, optProb.hessRows] = values
    return H


def fdHessianOfLagrangian(opt, x, sigma, lam, h=1e-6):
    """Central differences of the optimizer-space gradient of the Lagrangian, from _masterFunc."""

    def grad(xp):
        gobj, gcon, _ = opt._masterFunc(xp, ["gobj", "gcon"])
        return sigma * gobj + gcon.T @ lam

    n = len(x)
    H = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        H[:, j] = (grad(x + e) - grad(x - e)) / (2 * h)
    return H


class TestHessianMapping(unittest.TestCase):
    """Check the scaling, ordering, and sign handling of the Hessian independently of any optimizer."""

    def setUp(self):
        self.xUser = np.array([1.5, 4.0, 3.5, 1.2])
        self.sigma = 0.7

    def getPoint(self, opt):
        optProb = opt.optProb
        x = optProb._mapXtoOpt(self.xUser)
        lam = np.random.default_rng(42).uniform(-2.0, 2.0, len(optProb.jacIndices))
        return x, lam

    @parameterized.expand([("twoSided", False), ("oneSided", True)])
    def test_hessian(self, _, oneSided):
        opt = setupOptimizer(setupOptProb(), oneSided=oneSided, hess=hess, hessvec=hessvec)
        x, lam = self.getPoint(opt)
        Hfd = fdHessianOfLagrangian(opt, x, self.sigma, lam)
        vals, fail = opt._masterHess(x, self.sigma, lam)
        self.assertEqual(fail, 0)
        # 4 design variables, so 10 entries in the lower triangle
        self.assertEqual(len(vals), 10)
        assert_allclose(lowerToDense(opt.optProb, vals), Hfd, rtol=1e-6, atol=1e-6)
        v = np.array([0.3, -1.2, 0.7, 2.0])
        hv, fail = opt._masterHess(x, self.sigma, lam, v=v)
        self.assertEqual(fail, 0)
        assert_allclose(hv, Hfd @ v, rtol=1e-6, atol=1e-6)

    def test_hessian_calls_not_counted(self):
        """Hessian evaluations at a new point evaluate the functions, but are not counted as calls"""
        opt = setupOptimizer(setupOptProb(), hess=hess)
        x, lam = self.getPoint(opt)
        opt._masterHess(x, self.sigma, lam)
        self.assertEqual(opt.callCounter, 0)
        self.assertEqual(opt.userObjCalls, 1)
        self.assertEqual(opt.userHessCalls, 1)
        # Evaluating at the same point again uses the cached functions
        opt._masterHess(x, self.sigma, lam)
        self.assertEqual(opt.userObjCalls, 1)

    def test_cached_fail(self):
        """A function failure at a point is also reported by the Hessian at that point"""
        optProb = setupOptProb()
        optProb.objFun = lambda xdict: (objfunc(xdict)[0], True)
        opt = setupOptimizer(optProb, hess=hess)
        x, lam = self.getPoint(opt)
        _, fail = opt._masterFunc(x, ["fobj"])
        self.assertEqual(fail, 1)
        _, fail = opt._masterHess(x, self.sigma, lam)
        self.assertEqual(opt.userObjCalls, 1)
        self.assertEqual(fail, 1)

    def test_return_formats(self):
        """The fail flag is optional, but the Hessian function must return something"""
        opt = setupOptimizer(setupOptProb(), hess=hess, hessvec=lambda *args: None)
        x, lam = self.getPoint(opt)
        expected, _ = opt._masterHess(x, self.sigma, lam)
        opt.hess = lambda *args: hess(*args)[0]
        vals, fail = opt._masterHess(x, self.sigma, lam)
        self.assertEqual(fail, 0)
        assert_allclose(vals, expected)
        with self.assertRaises(ValueError):
            opt._masterHess(x, self.sigma, lam, v=np.ones(4))

    def test_linear_multipliers(self):
        """The user does not receive multipliers for the linear constraints"""
        received = []
        opt = setupOptimizer(setupOptProb(), hess=lambda *args: received.append(args[3]) or hess(*args))
        x, lam = self.getPoint(opt)
        opt._masterHess(x, self.sigma, lam)
        self.assertEqual(set(received[0]), {"con", "con2"})


class TestHessianStructure(unittest.TestCase):
    """Check the declaration of the Hessian sparsity and the processing of the user blocks"""

    def finalize(self, optProb):
        optProb.finalize()
        optProb._finalizeHessian()
        return optProb

    def test_dense_default(self):
        optProb = self.finalize(setupOptProb(declareBlocks=False))
        assert_allclose(optProb.hessRows, [0, 1, 1, 2, 2, 2, 3, 3, 3, 3])
        assert_allclose(optProb.hessCols, [0, 0, 1, 0, 1, 2, 0, 1, 2, 3])
        # The row group is the one that was added later
        self.assertEqual(list(optProb._hessBlockMaps), [("a", "a"), ("b", "a"), ("b", "b")])

    def test_sparse_blocks(self):
        """Sparse blocks, with and without the unused upper triangle"""
        H = np.arange(1.0, 17.0).reshape(4, 4)
        H = H + H.T
        expected = H.copy()
        expected[3, 3] = 0.0
        # Lower triangle in a scrambled order, followed by the upper triangle
        allRows = np.array([2, 0, 1, 2, 1, 2, 0, 0, 1])
        allCols = np.array([0, 0, 1, 2, 0, 1, 1, 2, 2])
        for n in (6, 9):
            rows, cols = allRows[:n], allCols[:n]
            block = {"coo": [rows, cols, H[rows, cols]], "shape": [3, 3]}
            optProb = setupOptProb(declareBlocks=False)
            optProb.addHessianBlock("a", "a", sparsity=block)
            optProb.addHessianBlock("a", "b", sparsity=np.ones((3, 1)))
            self.finalize(optProb)
            self.assertEqual(len(optProb.hessRows), 9)
            vals = optProb._processHessian({"a": {"a": block, "b": H[:3, 3:]}})
            assert_allclose(lowerToDense(optProb, vals), expected)

    @parameterized.expand(
        [
            ("unknown_dv", "c", None, KeyError, "does not exist"),
            ("shape", "b", ([0], [0], [1, 3]), ValueError, "has shape"),
            ("one_based", "a", ([1, 2, 3], [1, 2, 3], [3, 3]), ValueError, "outside of its shape"),
            ("negative", "a", ([0, -1], [0, 1], [3, 3]), ValueError, "outside of its shape"),
            ("repeated", "a", ([0, 0, 1], [0, 0, 1], [3, 3]), ValueError, "repeated entries"),
            ("upper_only", "a", ([0, 0, 1], [0, 1, 1], [3, 3]), ValueError, "lower triangle"),
        ]
    )
    def test_bad_declarations(self, _, dvCol, pattern, error, message):
        optProb = setupOptProb(declareBlocks=False)
        if pattern is not None:
            rows, cols, shape = pattern
            pattern = {"coo": [rows, cols, np.ones(len(rows))], "shape": shape}
        optProb.addHessianBlock("a", dvCol, sparsity=pattern)
        with self.assertRaises(KeyError):
            optProb.addHessianBlock(dvCol, "a")
        with self.assertRaisesRegex(error, message):
            self.finalize(optProb)

    def test_bad_calls(self):
        optProb = setupOptProb(declareBlocks=False)
        with self.assertRaisesRegex(ValueError, "Unknown matrix format"):
            optProb.addHessianBlock("a", "a", sparsity={"COO": [[0], [0], [1.0]], "shape": [3, 3]})
        optProb.finalize()
        with self.assertRaisesRegex(RuntimeError, "finalized"):
            optProb.addHessianBlock("a", "a")

    def test_bad_returns(self):
        optProb = setupOptProb(declareBlocks=False)
        optProb.addHessianBlock("a", "b")
        optProb.addHessianBlock("a", "a", sparsity={"coo": [[0, 1, 2], [0, 1, 2], np.ones(3)], "shape": [3, 3]})
        self.finalize(optProb)
        ab = np.ones((3, 1))
        for H, error in (
            ({"a": {"b": ab}}, KeyError),  # Missing block
            ({"b": {"a": ab.T}}, KeyError),  # Transpose of a declared block
            ({"a": {"b": np.ones((2, 1))}}, ValueError),  # Wrong shape
            ({"a": {"b": ab, "a": np.ones((3, 3))}}, ValueError),  # Dense return of a sparse block
            # The declared entries in a different order
            ({"a": {"b": {"coo": [[1, 0, 2], [0, 0, 0], np.ones(3)], "shape": [3, 1]}}}, ValueError),
            (np.ones((4, 4)), TypeError),  # Not a dictionary
        ):
            with self.assertRaises(error):
                optProb._processHessian(H)

    def test_undeclared_block(self):
        optProb = setupOptProb(declareBlocks=False)
        optProb.addHessianBlock("a", "a")
        optProb.addHessianBlock("b", "a")
        self.finalize(optProb)
        # The transpose of a declared block may be returned too
        H = {"a": {"a": np.eye(3), "b": np.ones((3, 1))}, "b": {"a": np.ones((1, 3))}}
        optProb._processHessian(H)
        H["b"]["b"] = np.ones((1, 1))
        with self.assertRaisesRegex(KeyError, "not declared"):
            optProb._processHessian(H)

    def test_setHess_errors(self):
        # Finite differences are not supported, unlike for sens
        with self.assertRaises(ValueError):
            setupOptimizer(setupOptProb(), hess="FD")
        with self.assertRaises(ValueError):
            setupOptimizer(setupOptProb(), hessvec="FD")

    def test_unsupported_optimizer_warns(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            opt = setupOptimizer(setupOptProb(), hess=hess, supports=False)
        self.assertIn("cannot use second-order information", stdout.getvalue())
        self.assertIsNone(opt.hess)

    def test_unsupported_optimizer_warns_optProb(self):
        """Optimizers without Hessian support never call _setHess, so the warning comes from _setSens"""
        optProb = setupOptProb(hess=hess)
        optProb.finalize()
        opt = Optimizer("Test", "Local Optimizer")
        opt.optProb = optProb
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            opt._setSens(sens, None, None)
        self.assertIn("cannot use second-order information", stdout.getvalue())


class OptimizerTestCase(unittest.TestCase):
    """Common setup for the tests that run IPOPT and Uno"""

    def setUp(self):
        self.tmpDir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpDir.cleanup()

    def getOptimizer(self, optName, **options):
        if optName == "IPOPT":
            options.setdefault("output_file", os.path.join(self.tmpDir.name, "IPOPT.out"))
        elif optName == "Uno":
            options.setdefault("logger", "SILENT")
        try:
            return OPT(optName, options=options)
        except ImportError as e:
            raise unittest.SkipTest(f"Optimizer not available: {optName}") from e


class TestHessianOptimizers(OptimizerTestCase):
    """Solve the problem with the optimizers that can use second-order information"""

    def assertSolution(self, sol, tol=1e-5):
        self.assertEqual(sol.optInform.value, 0)
        assert_allclose(sol.fStar, fStar, rtol=tol)
        assert_allclose(sol.xStar["a"], xStar["a"], rtol=tol * 10)
        assert_allclose(sol.xStar["b"], xStar["b"], rtol=tol * 10)

    @parameterized.expand(
        [
            ("IPOPT_hess", "IPOPT", {"hess": hess}),
            ("Uno_hess", "Uno", {"hess": hess}),
            ("Uno_hessvec", "Uno", {"hessvec": hessvec}),
            ("Uno_both", "Uno", {"hess": hess, "hessvec": hessvec}),
        ]
    )
    def test_optimize(self, _, optName, kwargs):
        sol = self.getOptimizer(optName)(setupOptProb(), **kwargs)
        self.assertSolution(sol)
        self.assertGreater(sol.userHessCalls, 0)

    @parameterized.expand([("IPOPT", {"hessian_approximation": "limited-memory"}), ("Uno", {"hessian_model": "LBFGS"})])
    def test_quasi_newton_option(self, optName, options):
        """The Hessian is not used if the options ask for a quasi-Newton approximation"""
        sol = self.getOptimizer(optName, **options)(setupOptProb(), hess=hess)
        self.assertSolution(sol)
        self.assertEqual(sol.userHessCalls, 0)

    @parameterized.expand([("IPOPT", {"hessian_approximation": "exact"}), ("Uno", {"hessian_model": "exact"})])
    def test_exact_without_hess(self, optName, options):
        """The optimizers fall back to a quasi-Newton approximation if no Hessian is given"""
        sol = self.getOptimizer(optName, **options)(setupOptProb())
        self.assertSolution(sol)

    @parameterized.expand([("IPOPT",), ("Uno",)])
    def test_unconstrained(self, optName):
        """Rosenbrock, which uses the dummy constraint added for unconstrained problems"""

        def objRosen(xdict):
            x = xdict["x"]
            return {"obj": 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2}, False

        def sensRosen(xdict, funcs):
            x = xdict["x"]
            return {"obj": {"x": [-400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]), 200 * (x[1] - x[0] ** 2)]}}, False

        def hessRosen(xdict, funcs, sigma, lambdas):
            x = xdict["x"]
            H = np.array([[1200 * x[0] ** 2 - 400 * x[1] + 2, -400 * x[0]], [-400 * x[0], 200]])
            return {"x": {"x": sigma * H}}, False

        optProb = Optimization("Rosenbrock", objRosen, sens=sensRosen)
        optProb.addVarGroup("x", 2, lower=-5, upper=5, value=[-1.2, 1.0])
        optProb.addObj("obj")
        opt = self.getOptimizer(optName)
        sol = opt(optProb, hess=hessRosen)
        self.assertEqual(sol.optInform.value, 0)
        assert_allclose(sol.xStar["x"], [1.0, 1.0], atol=1e-5)
        self.assertGreater(sol.userHessCalls, 0)

    @parameterized.expand([("IPOPT", "hess", hess), ("Uno", "hess", hess), ("Uno", "hessvec", hessvec)])
    def test_user_termination(self, optName, mode, func):
        calls = [0]

        def terminate(*args):
            calls[0] += 1
            return func(*args)[0], (2 if calls[0] > 2 else 0)

        opt = self.getOptimizer(optName)
        sol = opt(setupOptProb(), **{mode: terminate})
        self.assertEqual(sol.optInform.value, 5)
        self.assertEqual(calls[0], 3)

    @parameterized.expand([("IPOPT", {}), ("Uno", {"preset": "ipopt"})])
    def test_error_keeps_history(self, optName, options):
        """Invalid Hessian input does not overwrite an existing history file"""
        histFile = os.path.join(self.tmpDir.name, "keep.hst")
        # Also check that the hess function given to the Optimization object is used
        sol = self.getOptimizer(optName, **options)(setupOptProb(hess=hess), storeHistory=histFile)
        self.assertSolution(sol)
        self.assertGreater(sol.userHessCalls, 0)
        nCalls = len(History(histFile).getCallCounters())
        self.assertGreater(nCalls, 0)
        with self.assertRaises(ValueError):
            self.getOptimizer(optName, **options)(setupOptProb(), hessvec=hessvec, storeHistory=histFile)
        self.assertEqual(len(History(histFile).getCallCounters()), nCalls)

    def test_ipopt_hess_error(self):
        """An error raised while evaluating the Hessian reaches the user"""
        opt = self.getOptimizer("IPOPT")
        with self.assertRaisesRegex(ValueError, "shape"):
            opt(setupOptProb(), hess=lambda *args: {"a": {"a": np.ones((2, 2))}})

    def test_hotstart(self):
        """Hessian calls are not stored in the history file, so hot starts replay the same calls"""
        histFile = os.path.join(self.tmpDir.name, "hess.hst")
        opt = self.getOptimizer("IPOPT")
        sol1 = opt(setupOptProb(), hess=hess, storeHistory=histFile)
        nCalls = len(History(histFile).getCallCounters())
        # The Hessian structure is not stored either
        optProb = History(histFile).getOptProb()
        self.assertEqual(len(optProb.hessBlocks), 0)
        self.assertIsNone(optProb.hessRows)
        self.assertIsNone(optProb._hessBlockMaps)
        # The stored problem can still be used
        self.assertEqual(set(optProb.getDVs()), {"a", "b"})

        histFile2 = os.path.join(self.tmpDir.name, "hess2.hst")
        opt = self.getOptimizer("IPOPT")
        sol2 = opt(setupOptProb(), hess=hess, storeHistory=histFile2, hotStart=histFile)
        self.assertSolution(sol2)
        assert_allclose(sol2.fStar, sol1.fStar, rtol=1e-12)
        self.assertEqual(len(History(histFile2).getCallCounters()), nCalls)
        self.assertEqual(sol2.userHessCalls, sol1.userHessCalls)


class TestHessianMPI(OptimizerTestCase):
    """
    Run the optimizers on two procs. Only the root proc runs the optimizer, and the others wait for the
    broadcast evaluations, so every proc must call the user functions the same number of times, with
    the same arguments. The user functions do not use collective calls, so a mismatch shows up as a
    test failure instead of a deadlock.
    """

    N_PROCS = 2

    def setUp(self):
        comm = MPI.COMM_WORLD
        if not hasattr(comm, "allgather") or comm.size != self.N_PROCS:
            raise unittest.SkipTest(f"Not running with {self.N_PROCS} MPI procs, skipping test.")
        self.comm = comm
        super().setUp()

    def recorded(self, calls, name, func):
        """Wrap a user function to record the arguments of each call on this proc."""

        def wrapper(xdict, *args):
            numbers = [toVec(xdict)]
            for arg in args:
                if isinstance(arg, dict) and name != "sens":
                    numbers.extend(np.atleast_1d(np.asarray(v, dtype=float)) for k, v in sorted(arg.items()))
                elif np.isscalar(arg):
                    numbers.append(np.atleast_1d(float(arg)))
            calls.append((name, np.round(np.concatenate(numbers), 10).tolist()))
            return func(xdict, *args)

        return wrapper

    @parameterized.expand(
        [
            ("IPOPT_hess", "IPOPT", "hess"),
            ("Uno_hess", "Uno", "hess"),
            ("Uno_hessvec", "Uno", "hessvec"),
        ]
    )
    def test_optimize(self, _, optName, mode):
        calls = []
        optProb = setupOptProb(self.recorded(calls, "obj", objfunc), comm=self.comm, declareBlocks=False)
        kwargs = {
            "hess": {"hess": self.recorded(calls, "hess", hess)},
            "hessvec": {"hessvec": self.recorded(calls, "hessvec", hessvec)},
        }[mode]

        opt = self.getOptimizer(optName)
        sol = opt(optProb, sens=self.recorded(calls, "sens", sens), **kwargs)

        self.assertEqual(sol.optInform.value, 0)
        assert_allclose(sol.fStar, fStar, rtol=1e-5)
        allCalls = self.comm.allgather(calls)
        self.assertGreater(len(allCalls[0]), 0)
        self.assertEqual(allCalls[0], allCalls[1])
        self.assertTrue(any(name == mode for name, _ in calls))

    @parameterized.expand(
        [
            ("IPOPT", "IPOPT", ValueError),
            ("Uno", "Uno", ValueError),
            ("Uno_arithmetic", "Uno", ZeroDivisionError),
        ]
    )
    def test_hess_error(self, _, optName, error):
        """After an error in the Hessian, the procs either all stop (IPOPT) or all carry on (Uno)"""
        calls = []
        optProb = setupOptProb(self.recorded(calls, "obj", objfunc), comm=self.comm)
        opt = self.getOptimizer(optName)

        def badHess(*args):
            raise error("Error in the user function")

        badHess = self.recorded(calls, "hess", badHess)
        with self.assertRaises(error) if optName == "IPOPT" else contextlib.nullcontext():
            opt(optProb, hess=badHess)
        allCalls = self.comm.allgather(calls)
        self.assertEqual(allCalls[0], allCalls[1])

    def test_hotstart_cache(self):
        """All procs evaluate the functions after a hot start, even if the Hessian cached them at that point"""
        histFile = os.path.join(self.tmpDir.name, "hess.hst")
        x0, x1 = np.full(4, 2.0), np.full(4, 3.0)
        for hotStart in (None, histFile):
            calls = []
            optProb = setupOptProb(self.recorded(calls, "obj", objfunc), comm=self.comm)
            opt = setupOptimizer(optProb, hess=hess)
            opt._setHistory(None if hotStart else histFile, hotStart)
            if self.comm.rank == 0:
                opt._masterFunc(x0, ["fobj"])
                opt._masterHess(x0, 1.0, np.zeros(len(optProb.jacIndices)))
                opt._masterFunc(x1, ["fobj"])
                if hotStart is None:
                    opt.hist.close()
                else:
                    opt._masterFunc(x0, ["fobj"])
                self.comm.bcast(-1, root=0)
            else:
                opt._waitLoop()
        allCalls = self.comm.allgather(calls)
        self.assertEqual(len(allCalls[0]), 2)
        self.assertEqual(allCalls[0], allCalls[1])

    def test_blocks_on_different_procs(self):
        """Blocks can be declared on different procs, like the design variables and constraints"""
        optProb = Optimization("blocks", objfunc, comm=self.comm)
        optProb.addVarGroup("a", 3)
        optProb.addVar("b")
        optProb.addObj("obj")
        optProb.addHessianBlock(*[("a", "a"), ("b", "a")][self.comm.rank])
        optProb.finalize()
        optProb._finalizeHessian()
        for blocks in self.comm.allgather(list(optProb.hessBlocks)):
            self.assertEqual(blocks, [("a", "a"), ("b", "a")])
        for rows, cols in self.comm.allgather((optProb.hessRows.tolist(), optProb.hessCols.tolist())):
            self.assertEqual(rows, [0, 1, 1, 2, 2, 2, 3, 3, 3])
            self.assertEqual(cols, [0, 0, 1, 0, 1, 2, 0, 1, 2])


if __name__ == "__main__":
    unittest.main()
