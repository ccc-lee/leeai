#!/usr/bin/env python3
"""gym_bridge.py: a Gymnasium environment for leeai's `Leeai.World.Gym` (closed loop).

`Gym.make` starts it with `IO.Process.spawn` (`python3 -u scripts/gym_bridge.py`) and sends one JSON request
per line on stdin; every request gets one JSON line back on stdout.

  {"op": "make",  "id": "Walker2d-v5", "options": {...}, "seed": 1}
  {"op": "reset", "seed": null}
  {"op": "step",  "action": 3}                 (discrete) or [0.1, -0.4, ...] (continuous)
  {"op": "close"}
Answers: {"ok": true, ...} or {"ok": false, "error": "..."}.

The bridge exits after "close" or when stdin ends. ALE and MuJoCo print to fd 1, which would corrupt the
protocol: the protocol keeps a copy of fd 1 and fd 1 itself goes to stderr.
Needs gymnasium; mujoco for Walker2d/Humanoid, ale-py for Pong.
"""
import json
import os
import sys

BIG = 1e30  # JSON has no infinity: bounds are clipped to ±1e30

PROTO = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)

ERR = None
try:
    import numpy as np
    import gymnasium as gym
    try:
        import ale_py  # noqa: F401  registers the Atari environments (Pong)
        gym.register_envs(ale_py)
    except Exception:
        pass
except Exception as e:  # reported on every request instead of dying silently
    ERR = f"{type(e).__name__}: {e}"


def send(obj):
    PROTO.write(json.dumps(obj) + "\n")
    PROTO.flush()


def space_json(sp):
    if isinstance(sp, gym.spaces.Discrete):
        return {"type": "discrete", "n": int(sp.n)}
    if isinstance(sp, gym.spaces.Box):
        return {"type": "box", "shape": [int(d) for d in sp.shape],
                "low": np.clip(sp.low, -BIG, BIG).astype(float).ravel().tolist(),
                "high": np.clip(sp.high, -BIG, BIG).astype(float).ravel().tolist()}
    raise ValueError(f"unsupported action space: {sp}")


def flat(x):
    return np.nan_to_num(np.asarray(x, dtype=np.float64), posinf=BIG, neginf=-BIG).ravel().tolist()


class Bridge:
    def __init__(self):
        self.env = None
        self.discrete = False

    def handle(self, req):
        op = req["op"]
        if op == "make":
            if self.env is not None:
                self.env.close()
            self.env = gym.make(req["id"], **req.get("options", {}))
            self.discrete = isinstance(self.env.action_space, gym.spaces.Discrete)
            obs, _ = self.env.reset(seed=req.get("seed"))
            return {"ok": True, "action_space": space_json(self.env.action_space),
                    "obs_shape": [int(d) for d in np.shape(obs)], "obs": flat(obs)}
        if self.env is None:
            raise RuntimeError("no environment yet (send make first)")
        if op == "reset":
            obs, _ = self.env.reset(seed=req.get("seed"))
            return {"ok": True, "obs": flat(obs)}
        if op == "step":
            a = req["action"]
            if self.discrete:
                act = int(a)
            else:
                sp = self.env.action_space
                act = np.clip(np.asarray(a, dtype=sp.dtype).reshape(sp.shape), sp.low, sp.high)
            obs, reward, terminated, truncated, _ = self.env.step(act)
            return {"ok": True, "obs": flat(obs), "reward": float(reward),
                    "terminated": bool(terminated), "truncated": bool(truncated)}
        if op == "close":
            if self.env is not None:
                self.env.close()
                self.env = None
            return {"ok": True}
        raise ValueError(f"unknown op: {op}")


def main():
    b = Bridge()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        op = None
        try:
            req = json.loads(line)
            op = req.get("op")
            if ERR is not None:
                raise RuntimeError(ERR)
            resp = b.handle(req)
        except Exception as e:  # the error goes back to Lee; the bridge keeps serving
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        send(resp)
        if op == "close":
            break
    if b.env is not None:
        b.env.close()


if __name__ == "__main__":
    main()
