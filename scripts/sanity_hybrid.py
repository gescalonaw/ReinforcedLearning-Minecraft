"""Prueba de cordura de los agentes híbridos en un problema de juguete (sin Minecraft).

En cada paso la imagen es negra o blanca (al azar). Según el color, hay un combo de
teclas correcto y una cámara correcta:
    negra  -> teclas 5, cámara (+0.5, -0.3)
    blanca -> teclas 2, cámara (-0.4, +0.6)
recompensa = 1[teclas correctas] + 1 - |cámara - cámara correcta|_1 / 2     (máximo 2)

Un agente al azar obtiene ~0.66 por paso. Si la implementación está bien, la acción
determinista debe tener las teclas correctas y la cámara cerca de la correcta en ambos
colores: así se comprueba que aprende la parte discreta y la continua a la vez.

Nota PPO: su Gaussiana no está acotada y el entorno recorta a [-1, 1]. Mientras σ es
grande (~0,6), el recorte sesga la media hacia el borde (p. ej. 0,7 en vez de 0,5):
es un efecto conocido del recorte (Chou et al., 2017), no un error, y baja al bajar σ.
Por eso la tolerancia de cámara es 0,3 (SAC, con tanh, llega a < 0,05).

    python scripts/sanity_hybrid.py --algo ppo     (~2-3 min en CPU)
    python scripts/sanity_hybrid.py --algo sac     (~5 min en CPU)
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tianshou.data import Collector, VectorReplayBuffer  # noqa: E402
from tianshou.env import DummyVectorEnv  # noqa: E402
from tianshou.trainer import offpolicy_trainer, onpolicy_trainer  # noqa: E402

from mrl.agents import build  # noqa: E402

TARGETS = {0: (5, np.array([0.5, -0.3])), 1: (2, np.array([-0.4, 0.6]))}


class ToyHybrid(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (12, 64, 64), np.uint8)
    action_space = gym.spaces.Box(np.array([0, -1, -1], np.float32),
                                  np.array([8, 1, 1], np.float32), dtype=np.float32)

    def __init__(self, ep_len=10):
        self.ep_len = ep_len

    def _obs(self):
        self.ctx = np.random.randint(2)
        return np.full((12, 64, 64), 255 * self.ctx, np.uint8)

    def reset(self):
        self.t = 0
        return self._obs()

    def step(self, act):
        key = int(np.clip(np.floor(act[0]), 0, 7))
        cam = np.clip(act[1:3], -1, 1)
        k_star, c_star = TARGETS[self.ctx]
        rew = float(key == k_star) + 1.0 - np.abs(cam - c_star).sum() / 2
        self.t += 1
        return self._obs(), rew, self.t >= self.ep_len, {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo", "sac"], required=True)
    p.add_argument("--steps", type=int, default=None)
    args = p.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(4)

    env = ToyHybrid()
    if args.algo == "ppo":
        steps = args.steps or 25_000
        policy, cfg = build("ppo", "hybrid", env.observation_space.shape, env.action_space,
                            gamma=0.0, step_per_collect=1024, batch_size=256)
        buf = VectorReplayBuffer(cfg["step_per_collect"], 1)
    else:
        steps = args.steps or 6_000
        policy, cfg = build("sac", "hybrid", env.observation_space.shape, env.action_space,
                            gamma=0.0, update_per_step=1.0, batch_size=64, start_steps=500,
                            buffer_size=10_000, alpha_min=0.005, alpha_max=0.2,
                            target_entropy_scale=0.5)
        buf = VectorReplayBuffer(cfg["buffer_size"], 1, ignore_obs_next=True)
    collector = Collector(policy, DummyVectorEnv([lambda: ToyHybrid()]), buf)
    common = dict(policy=policy, train_collector=collector, test_collector=None,
                  max_epoch=2, step_per_epoch=steps, episode_per_test=0,
                  batch_size=cfg["batch_size"], step_per_collect=cfg["step_per_collect"],
                  test_in_train=False, verbose=False)
    if args.algo == "ppo":
        onpolicy_trainer(repeat_per_collect=cfg["repeat_per_collect"], **common)
    else:
        collector.collect(n_step=cfg["start_steps"], random=True)
        offpolicy_trainer(update_per_step=cfg["update_per_step"], **common)

    policy.eval()
    ok = True
    for ctx, (k_star, c_star) in TARGETS.items():
        obs = np.full((12, 64, 64), 255 * ctx, np.uint8)
        a = policy.act(obs)
        rew = float(int(a[0]) == k_star) + 1 - np.abs(a[1:] - c_star).sum() / 2
        good = int(a[0]) == k_star and np.abs(a[1:] - c_star).max() < 0.3
        ok &= good
        print(f"imagen {'blanca' if ctx else 'negra '}: teclas {int(a[0])} (correcta {k_star}), "
              f"cámara {np.round(a[1:], 2)} (correcta {c_star}), recompensa {rew:.2f}/2  "
              f"{'OK' if good else 'MAL'}")
    print("RESULTADO:", "aprende la parte discreta y la continua" if ok else "no converge")


if __name__ == "__main__":
    main()
