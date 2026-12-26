#!/usr/bin/env python3
"""gym_bridge.py: a Gymnasium environment served over TCP to leeai's `Leeai.World.Gym` (closed loop).

Lee cannot talk to a child process through pipes (lee-requests #13), so the bridge listens on a local TCP
port instead: `Gym.make` starts it in the background, reads the port from the file given by `--port-file`,
connects with `Std.Net` and sends one JSON request per line; every request gets one JSON line back.

  {"op": "make",  "id": "Walker2d-v5", "options": {...}, "seed": 1}
  {"op": "reset", "seed": null}
  {"op": "step",  "action": 3}                 (discrete) or [0.1, -0.4, ...] (continuous)
  {"op": "close"}
Answers: {"ok": true, ...} or {"ok": false, "error": "..."}.

The bridge serves one connection and exits when it closes (or after "close"); it also exits if nobody
connects within --wait seconds. ALE and MuJoCo print to fd 1: it is redirected to stderr.
Needs gymnasium; mujoco for Walker2d/Humanoid, ale-py for Pong.
"""
import argparse
import json
import os
import socket
import sys

BIG = 1e30  # JSON has no infinity: bounds are clipped to ±1e30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port-file", required=True)
    ap.add_argument("--wait", type=float, default=60.0)
    args = ap.parse_args()
    os.dup2(2, 1)
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(args.wait)
    # the port is written only after the imports below succeed or fail, so Lee waits for them
    err = None
    try:
        global np, gym
        import numpy as np
        import gymnasium as gym
        try:
            import ale_py  # noqa: F401  registers the Atari environments (Pong)
            gym.register_envs(ale_py)
        except Exception:
            pass
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    tmp = args.port_file + ".tmp"
    with open(tmp, "w") as f:
        f.write(str(srv.getsockname()[1]))
    os.rename(tmp, args.port_file)
    try:
        conn, _ = srv.accept()
    except socket.timeout:
        return
    srv.close()
    serve(conn, err)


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


def serve(conn, err):
    f = conn.makefile("rwb", buffering=0)
    b = Bridge()
    for line in f:
        line = line.strip()
        if not line:
            continue
        op = None
        try:
            req = json.loads(line)
            op = req.get("op")
            if err is not None:
                raise RuntimeError(err)
            resp = b.handle(req)
        except Exception as e:  # the error goes back to Lee; the bridge keeps serving
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        f.write((json.dumps(resp) + "\n").encode())
        if op == "close":
            break
    if b.env is not None:
        b.env.close()
    conn.close()


if __name__ == "__main__":
    main()
    sys.exit(0)
