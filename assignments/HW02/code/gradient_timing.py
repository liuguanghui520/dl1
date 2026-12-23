"""HW02 第五题。按课程第 5、6 章接口自写两层网络，每种方法只计时一次。

在项目根目录运行
    .venv/Scripts/python.exe -B -X utf8 -u assignments/HW02/code/gradient_timing.py
    .venv/Scripts/python.exe -B -X utf8 -m unittest discover -s tests -p test_hw02_gradient_timing.py -v
"""

from decimal import Decimal
import platform
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


SEED = 2026
BATCH_SIZE = 131_072
INPUT, HIDDEN, OUTPUT = 8, 8, 10
STEP = 1e-4
ATOL = 1e-7


class TwoLayerNet:
    def __init__(self, inputs, hidden, outputs, rng):
        self.params = {
            "W1": rng.normal(0, 0.1, (inputs, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 0.1, (hidden, outputs)),
            "b2": np.zeros(outputs),
        }

    def _forward(self, x):
        p = self.params
        hidden = np.tanh(x @ p["W1"] + p["b1"])
        scores = hidden @ p["W2"] + p["b2"]
        scores -= scores.max(axis=1, keepdims=True)
        log_probs = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
        return hidden, log_probs

    def loss(self, x, t):
        _, log_probs = self._forward(x)
        return -log_probs[np.arange(len(x)), t].mean()

    def numerical_gradient(self, x, t):
        """中心差分遍历所有权重和偏置，每次扰动后恢复原值。"""
        grads = {}
        for name, param in self.params.items():
            grad = np.empty_like(param)
            for index in np.ndindex(param.shape):
                original = param[index]
                try:
                    param[index] = original + STEP
                    plus = self.loss(x, t)
                    param[index] = original - STEP
                    minus = self.loss(x, t)
                finally:
                    param[index] = original
                grad[index] = (plus - minus) / (2 * STEP)
            grads[name] = grad
        return grads

    def gradient(self, x, t):
        """一次前向后，从平均交叉熵对输出得分的偏导开始反向传播。"""
        hidden, log_probs = self._forward(x)
        ds = np.exp(log_probs)
        ds[np.arange(len(x)), t] -= 1
        ds /= len(x)
        dh = (ds @ self.params["W2"].T) * (1 - hidden**2)
        return {
            "W1": x.T @ dh,
            "b1": dh.sum(axis=0),
            "W2": hidden.T @ ds,
            "b2": ds.sum(axis=0),
        }


def print_time(name, start, end):
    # 展开 time.time() 返回的二进制浮点读数，保留全部小数位。
    elapsed = end - start
    print(f"{name}  elapsed={elapsed:.12f} s  ({elapsed * 1000:.9f} ms)")
    print(f"  start={Decimal.from_float(start)}  end={Decimal.from_float(end)}")
    return elapsed


def compare_gradients(network, x, t):
    x, t = x.view(), t.view()
    x.flags.writeable = t.flags.writeable = False
    initial = {k: v.copy() for k, v in network.params.items()}

    def check_parameters():
        for key, value in initial.items():
            if not np.array_equal(network.params[key], value):
                raise RuntimeError(f"Parameter {key} changed")

    start = time.time()
    numerical = network.numerical_gradient(x, t)
    end = time.time()
    num_sec = print_time("numerical_gradient", start, end)
    check_parameters()

    start = time.time()
    analytical = network.gradient(x, t)
    end = time.time()
    bp_sec = print_time("network.gradient", start, end)
    check_parameters()

    print("Parameters unchanged after each call. Same read-only x and t.")
    print(f"Max absolute gradient errors (tolerance={ATOL:g})")
    passed = True
    for key in initial:
        error = np.max(np.abs(numerical[key] - analytical[key]))
        print(f"  {key}  {error:.6e}")
        if not error <= ATOL:
            passed = False
    if not passed:
        raise RuntimeError("Gradients disagree")
    if num_sec <= 0 or bp_sec <= 0:
        raise RuntimeError("Nonpositive elapsed time. Ratio unavailable.")
    if min(num_sec, bp_sec) < time.get_clock_info("time").resolution:
        print("WARNING: Measured interval below reported clock resolution.")
    print(f"Time ratio (numerical / backprop) = {num_sec / bp_sec:.6f}x")
    print("PASS")


def main():
    # 一批固定的合成样本。较大的批次有助于避免单次反向传播读到零耗时。
    rng = np.random.default_rng(SEED)
    network = TwoLayerNet(INPUT, HIDDEN, OUTPUT, rng)
    x = rng.standard_normal((BATCH_SIZE, INPUT))
    t = rng.integers(OUTPUT, size=BATCH_SIZE, dtype=np.int64)
    count = sum(p.size for p in network.params.values())
    clock = time.get_clock_info("time")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | CPU | "
          f"{platform.system()} {platform.release()} {platform.machine()}")
    print(f"time.time() | {clock.implementation} | resolution={clock.resolution:g} s")
    print(f"Synthetic batch | seed={SEED} | x={x.shape} {x.dtype} | t={t.shape} {t.dtype}")
    print(f"Network {INPUT} -> {HIDDEN} -> {OUTPUT} | tanh | mean softmax cross-entropy")
    print(f"Parameters={count} | central difference h={STEP:g} | one call per method")
    with threadpool_limits(limits=1, user_api="blas"):
        pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
        for p in pools:
            print(f"BLAS: {p['internal_api']} {p['version']} | threads={p['num_threads']}")
        if not pools or any(p["num_threads"] != 1 for p in pools):
            raise RuntimeError("Single-threaded BLAS not verified")
        compare_gradients(network, x, t)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"FAIL: {exc}")
        raise SystemExit(1)
