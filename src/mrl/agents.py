"""PPO y SAC discretos, tomados de Tianshou 0.4.8 (no los implementamos nosotros).

Los agentes híbridos (teclas discretas + cámara continua) sí son implementación
propia y están en mrl/hybrid.py; build() elige entre ambos.

    PPO:          tianshou.policy.PPOPolicy           (Schulman et al., 2017)
    SAC discreto: tianshou.policy.DiscreteSACPolicy   (Christodoulou, 2019)

Aquí solo se arman: la red (NatureCNN) + las cabezas actor/crítico de Tianshou +
los hiperparámetros. Ambos usan el mismo entorno (Discrete(72)) y el mismo codificador.

Los hiperparámetros por defecto siguen los ejemplos de Atari de Tianshou y CleanRL
(ver docs/ENTRENAMIENTO.md); se pueden cambiar desde scripts/train.py.
"""
import math

import torch
from tianshou.policy import DiscreteSACPolicy, PPOPolicy
from tianshou.utils.net.common import ActorCritic
from tianshou.utils.net.discrete import Actor, Critic

from .networks import NatureCNN

PPO_DEFAULTS = dict(
    lr=2.5e-4,
    gamma=0.99,
    gae_lambda=0.95,
    eps_clip=0.2,
    vf_coef=0.5,
    ent_coef=0.01,
    max_grad_norm=0.5,
    step_per_collect=1024,   # pasos que junta antes de cada actualización
    repeat_per_collect=4,    # épocas de PPO sobre esos datos
    batch_size=256,
)

SAC_DEFAULTS = dict(
    actor_lr=3e-4,
    critic_lr=3e-4,
    alpha_lr=3e-4,
    gamma=0.99,
    tau=0.005,
    target_entropy_scale=0.89,  # entropía objetivo = 0.89 * ln(72)  (CleanRL)
    buffer_size=50_000,         # ~2.4 GB con observaciones 12x64x64 uint8
    start_steps=5_000,          # pasos con acciones al azar antes de aprender
    step_per_collect=4,
    update_per_step=0.25,       # 1 actualización cada 4 pasos del entorno
    batch_size=64,
    target_update_steps=0,      # 0 = actualización suave de la red objetivo con tau en cada paso
    n_step=1,                   # retornos de n pasos (1 = SAC estándar)
    alpha_min=0.0,              # límites para α automático (0 = sin límite)
    alpha_max=0.0,
    prioritized=0,   # 1 = buffer con prioridad (PER)
    per_alpha=0.6,
    per_beta=0.4,
)

# Configuraciones alternativas, elegibles con --preset en scripts/train.py.
PRESETS = {
    "sac": {
        # "estable": más cercano a CleanRL (sac_atari.py) y con menos entropía objetivo.
        #   - entropía objetivo 0.5·ln(72) ≈ 2.1 (en vez de 3.8, casi al azar)
        #   - 20 000 pasos al azar antes de aprender (CleanRL: learning_starts=20000)
        #   - red objetivo copiada completa cada 8000 pasos (CleanRL: target_network_frequency=8000)
        "estable": dict(target_entropy_scale=0.5, start_steps=20_000, target_update_steps=8_000),
        # "robusto": "estable" + dos protecciones contra las fallas que vimos en Treechop.
        #   - retornos de 3 pasos: la recompensa escasa (+1 por tronco) llega más rápido a
        #     los valores Q, para que los críticos distingan acciones (falla de la semilla 0)
        #   - α acotado a [0,005; 0,5]: no puede irse a 0 ni explotar (falla de la semilla 1)
        "robusto": dict(target_entropy_scale=0.5, start_steps=20_000, target_update_steps=8_000,
                        n_step=3, alpha_min=0.005, alpha_max=0.5),               
        "denso": dict(target_entropy_scale=0.5, start_steps=20_000, target_update_steps=8_000,
                n_step=5, alpha_min=0.005, alpha_max=0.2,
                update_per_step=0.5, prioritized=1),
        # "denso_cam": solo para SAC híbrido. Es "denso" sin cambios en todo lo que comparte
        #   con el discreto; cambia solo cómo parte la cámara (algo que el discreto no tiene).
        #   Con "denso" la política de la cámara se quedó casi al azar todo el entrenamiento
        #   (σ ≈ 0,86, α en el mínimo): la vista salta ~10° en cada paso, el agente no logra
        #   mantener la mira en un tronco, casi no ve recompensa y los críticos no aprenden.
        #   - camera_init_std=0.2: la cámara parte centrada (sin giro) con σ = 0,2 (≈ 3°)
        #   - warmup_policy=1: los 20 000 pasos iniciales usan esa política, no giros al azar
        #   - alpha_camera_init=0.005: α_cámara parte en el mínimo. Si parte en 0,2, mientras
        #     los críticos aún no saben nada el bono de entropía domina y vuelve a abrir σ
        #     a ~0,9 en pocos miles de pasos (lo vimos en la prueba).
        #   - camera_max_std=0.3: σ de la cámara no puede pasar de 0,3 (≈ 4,5°). Aun con α
        #     mínimo, el gradiente de críticos que todavía no saben nada abría σ; el tope
        #     limita el temblor de la vista (como el ruido acotado de TD3).
        "denso_cam": dict(target_entropy_scale=0.5, start_steps=20_000, target_update_steps=8_000,
                          n_step=5, alpha_min=0.005, alpha_max=0.2,
                          update_per_step=0.5, prioritized=1,
                          camera_init_std=0.2, warmup_policy=1, alpha_camera_init=0.005,
                          camera_max_std=0.3),
        # "denso_ancla": solo para SAC híbrido (último intento). Igual que "denso" en todo lo
        #   compartido con el discreto. Con "denso_cam" (170k pasos) no aprendió: la cámara no
        #   se controla y el agente casi nunca logra cortar. En pruebas de juguete la media de
        #   la cámara se va al borde (±1 = girar 15° siempre) y tanh se satura.
        #   Aquí la cámara queda "anclada" cerca de no girar salvo que Q muestre claramente que
        #   girar conviene, así el agente puede mantener la mira y las teclas reciben recompensa:
        #   - camera_init_std=0.1, camera_max_std=0.15  (ruido de ≈1,5° a ≈2°)
        #   - camera_mean_reg=0.05: penalización L2 a la media antes de tanh (evita la saturación)
        #   - pasos iniciales al azar (como el discreto), α_cámara parte en el mínimo
        "denso_ancla": dict(target_entropy_scale=0.5, start_steps=20_000, target_update_steps=8_000,
                            n_step=5, alpha_min=0.005, alpha_max=0.2,
                            update_per_step=0.5, prioritized=1,
                            camera_init_std=0.1, camera_max_std=0.15, camera_mean_reg=0.05,
                            alpha_camera_init=0.005),
    },
    "ppo": {},
}


class HardTargetDiscreteSAC(DiscreteSACPolicy):
    """DiscreteSACPolicy de Tianshou, con opción de copiar la red objetivo cada N actualizaciones.

    Tianshou 0.4.8 solo hace la actualización suave (tau). CleanRL, en cambio, copia
    los críticos completos a la red objetivo cada 8000 pasos del entorno, lo que suele
    ser más estable en SAC discreto. Con target_update_freq=0 se comporta igual que el
    original. El algoritmo no cambia en nada más.
    """

    def __init__(self, *args, target_update_freq=0, alpha_min=0.0, alpha_max=0.0, **kwargs):
        self._target_update_freq = int(target_update_freq)
        self._n_updates = 0
        super().__init__(*args, **kwargs)
        # Límites opcionales para α automático (en log). 0 = sin límite.
        self._log_alpha_bounds = None
        if self._is_auto_alpha and alpha_min > 0 and alpha_max > 0:
            self._log_alpha_bounds = (math.log(alpha_min), math.log(alpha_max))
            self._clamp_alpha()

    def _clamp_alpha(self):
        with torch.no_grad():
            self._log_alpha.clamp_(*self._log_alpha_bounds)
        self._alpha = self._log_alpha.detach().exp()

    def learn(self, batch, **kwargs):
        result = super().learn(batch, **kwargs)
        if self._log_alpha_bounds is not None:
            self._clamp_alpha()
            result["alpha"] = self._alpha.item()
        return result

    def sync_weight(self):
        if self._target_update_freq <= 0:
            return super().sync_weight()
        self._n_updates += 1
        if self._n_updates % self._target_update_freq == 0:
            self.critic1_old.load_state_dict(self.critic1.state_dict())
            self.critic2_old.load_state_dict(self.critic2.state_dict())


def _logits_categorical(logits):
    return torch.distributions.Categorical(logits=logits)


def build_ppo(obs_shape, n_actions, action_space, device="cpu", **hp):
    cfg = {**PPO_DEFAULTS, **hp}
    encoder = NatureCNN(obs_shape[0], device=device).to(device)  # compartido actor/crítico
    actor = Actor(encoder, n_actions, softmax_output=False, device=device).to(device)
    critic = Critic(encoder, device=device).to(device)
    optim = torch.optim.Adam(ActorCritic(actor, critic).parameters(), lr=cfg["lr"], eps=1e-5)
    policy = PPOPolicy(
        actor, critic, optim, _logits_categorical,
        discount_factor=cfg["gamma"],
        gae_lambda=cfg["gae_lambda"],
        eps_clip=cfg["eps_clip"],
        vf_coef=cfg["vf_coef"],
        ent_coef=cfg["ent_coef"],
        max_grad_norm=cfg["max_grad_norm"],
        reward_normalization=False,
        advantage_normalization=True,
        value_clip=False,
        deterministic_eval=True,   # en evaluación elige la acción más probable
        action_space=action_space,
    )
    return policy, cfg


def build_sac(obs_shape, n_actions, action_space, device="cpu", **hp):
    cfg = {**SAC_DEFAULTS, **hp}
    c = obs_shape[0]
    # Actor y críticos con codificadores separados (como el ejemplo Atari de Tianshou).
    actor = Actor(NatureCNN(c, device=device), n_actions,
                  softmax_output=False, device=device).to(device)
    critic1 = Critic(NatureCNN(c, device=device), last_size=n_actions, device=device).to(device)
    critic2 = Critic(NatureCNN(c, device=device), last_size=n_actions, device=device).to(device)
    actor_optim = torch.optim.Adam(actor.parameters(), lr=cfg["actor_lr"])
    critic1_optim = torch.optim.Adam(critic1.parameters(), lr=cfg["critic_lr"])
    critic2_optim = torch.optim.Adam(critic2.parameters(), lr=cfg["critic_lr"])

    # α (temperatura) ajustado automáticamente hacia una entropía objetivo.
    target_entropy = cfg["target_entropy_scale"] * math.log(n_actions)
    log_alpha = torch.zeros(1, requires_grad=True, device=device)
    alpha_optim = torch.optim.Adam([log_alpha], lr=cfg["alpha_lr"])

    # target_update_steps está en pasos del entorno; se pasa a actualizaciones de la red.
    target_update_freq = round(cfg["target_update_steps"] * cfg["update_per_step"]) \
        if cfg["target_update_steps"] else 0
    policy = HardTargetDiscreteSAC(
        actor, actor_optim, critic1, critic1_optim, critic2, critic2_optim,
        target_update_freq=target_update_freq,
        alpha_min=cfg["alpha_min"],
        alpha_max=cfg["alpha_max"],
        tau=cfg["tau"],
        gamma=cfg["gamma"],
        alpha=(target_entropy, log_alpha, alpha_optim),
        reward_normalization=False,
        estimation_step=cfg["n_step"],
        action_space=action_space,
    )
    return policy, cfg


def optimizers(policy):
    """Diccionario nombre -> optimizador, para guardar y retomar checkpoints."""
    if hasattr(policy, "optim_dict"):  # agentes híbridos (mrl/hybrid.py)
        return policy.optim_dict()
    if isinstance(policy, DiscreteSACPolicy):
        return {
            "actor_optim": policy.actor_optim,
            "critic1_optim": policy.critic1_optim,
            "critic2_optim": policy.critic2_optim,
            "alpha_optim": policy._alpha_optim,
        }
    return {"optim": policy.optim}


def save_checkpoint(policy, path, **extra):
    data = {"policy": policy.state_dict(),
            "optims": {k: o.state_dict() for k, o in optimizers(policy).items()}, **extra}
    if isinstance(policy, DiscreteSACPolicy):
        data["log_alpha"] = policy._log_alpha.detach().cpu()
    torch.save(data, path)


def load_checkpoint(policy, path, device="cpu", with_optims=True):
    data = torch.load(path, map_location=device)
    state = data["policy"] if "policy" in data else data
    policy.load_state_dict(state)
    if with_optims and "optims" in data:
        for k, o in optimizers(policy).items():
            if k in data["optims"]:
                o.load_state_dict(data["optims"][k])
    if isinstance(policy, DiscreteSACPolicy) and "log_alpha" in data:
        with torch.no_grad():
            policy._log_alpha.copy_(data["log_alpha"].to(device))
        policy._alpha = policy._log_alpha.detach().exp()
    return data


@torch.no_grad()
def greedy_action(policy, obs):
    """Acción determinista (la más probable del actor) para una sola observación."""
    policy.eval()
    if getattr(policy, "is_hybrid", False):  # híbridos: devuelve [k, cámara_pitch, cámara_yaw]
        return policy.act(obs, stochastic=False)
    logits, _ = policy.actor(obs[None])
    return int(logits.argmax(-1)[0])


@torch.no_grad()
def sample_action(policy, obs):
    """Acción estocástica: se sortea según las probabilidades del actor (como al entrenar)."""
    policy.eval()
    if getattr(policy, "is_hybrid", False):
        return policy.act(obs, stochastic=True)
    logits, _ = policy.actor(obs[None])
    return int(torch.distributions.Categorical(logits=logits).sample()[0])


BUILDERS = {"ppo": build_ppo, "sac": build_sac}


def build(algo, mode, obs_shape, action_space, device="cpu", **hp):
    """Arma el agente: mode="discrete" (Tianshou, Discrete(72)) o "hybrid" (mrl/hybrid.py)."""
    if mode == "hybrid":
        from .envs.wrappers import N_KEY_COMBOS
        from .hybrid import HYBRID_BUILDERS
        return HYBRID_BUILDERS[algo](obs_shape, N_KEY_COMBOS, action_space, device=device, **hp)
    return BUILDERS[algo](obs_shape, action_space.n, action_space, device=device, **hp)
