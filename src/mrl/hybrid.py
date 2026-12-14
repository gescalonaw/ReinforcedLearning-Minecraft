"""PPO y SAC con política híbrida (teclas discretas + cámara continua), implementados por nosotros.

A diferencia de mrl/agents.py (que arma PPOPolicy y DiscreteSACPolicy de Tianshou), aquí
la red, las distribuciones, las funciones de pérdida y el ajuste de α están escritos a
mano. De Tianshou solo se reutiliza la infraestructura común a los cuatro agentes, para
que la comparación discreto vs. híbrido cambie únicamente la representación de la acción:
    - Collector, buffers (incluido el priorizado) y los trainers on/off-policy
    - BasePolicy.compute_nstep_return (índices del buffer para retornos de n pasos;
      es la misma función que usa el SAC discreto de Tianshou)

Acción híbrida (ver mrl/envs/wrappers.py, FlatHybridAction):
    a = (k, c)   k ∈ {0..7} combo de teclas (forward/jump/attack),  c ∈ [-1, 1]^2 cámara
    se guarda en el buffer como vector de 3 números [k, c_pitch, c_yaw].

Política factorizada:  π(k, c | s) = π_K(k | s) · π_C(c | s)
    π_K: Categorical(8)
    π_C: Gaussiana diagonal 2D
          - PPO: sin acotar; el entorno recorta a [-1, 1] (como en PPO continuo estándar)
          - SAC: aplastada con tanh (Haarnoja et al., 2018, apéndice C)
Como son independientes:  log π(k, c) = log π_K(k) + log π_C(c)   y   H(π) = H(π_K) + H(π_C).

Referencias del diseño:
    Schulman et al. (2017) PPO.  Haarnoja et al. (2018) SAC.  Christodoulou (2019) SAC discreto.
    Neunert et al. (2020) "Continuous-Discrete RL for Hybrid Control in Robotics"
    (política híbrida factorizada y un α por cada parte de la acción).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from tianshou.data import Batch
from tianshou.policy import BasePolicy
from torch import nn

from .envs.wrappers import N_KEY_COMBOS
from .networks import NatureCNN

CAM_DIM = 2
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0

PPO_HYBRID_DEFAULTS = dict(
    camera_log_std_init=-0.5,   # σ inicial de la cámara ≈ 0,6 (≈ 9° de 15°); se aprende
)

SAC_HYBRID_DEFAULTS = dict(
    target_entropy_camera=-2.0,  # entropía objetivo de la cámara = -dim(cámara) (SAC continuo)
    critic_hidden=256,           # capa oculta del crítico Q(s, c) -> 8 valores
    camera_init_std=0.0,         # >0: la cámara parte centrada (media 0) con este σ (antes de tanh);
                                 # 0 = inicialización por defecto de PyTorch (σ ≈ 0,9: casi al azar)
    warmup_policy=0,             # 1: los pasos iniciales se juntan con la política inicial
                                 # (no con acciones uniformes al azar)
    alpha_camera_init=0.0,       # >0: α_cámara inicial (0 = parte en 1, recortado a alpha_max)
    camera_max_std=0.0,          # >0: tope para σ de la cámara (0 = tope estándar e^2)
    camera_mean_reg=0.0,         # >0: penalización L2 a la media de la cámara antes de tanh
                                 # (como en la implementación original de SAC: mean_reg = 1e-3)
)


# ---------------------------------------------------------------------------
# Utilidades comunes
# ---------------------------------------------------------------------------

def split_action(act, n_keys, device):
    """Vector guardado [k, c_pitch, c_yaw] -> (índice de teclas long, cámara float)."""
    act = torch.as_tensor(act, device=device, dtype=torch.float32)
    keys = act[:, 0].floor().clamp(0, n_keys - 1).long()
    return keys, act[:, 1:1 + CAM_DIM]


def join_action(keys, camera):
    return torch.cat([keys.float().unsqueeze(-1), camera], dim=-1)


def gaussian_log_prob(x, mean, log_std):
    """log N(x; mean, diag(exp(log_std)^2)), sumado sobre las dimensiones de la cámara."""
    var = torch.exp(2 * log_std)
    return (-(x - mean) ** 2 / (2 * var) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def gaussian_entropy(log_std):
    return (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(-1)


def sample_tanh_gaussian(mean, log_std):
    """Muestra c = tanh(u), u ~ N(mean, σ) con reparametrización, y su log-probabilidad.

    Cambio de variable: log π(c) = log N(u) - Σ log(1 - tanh(u)^2)
    usando log(1 - tanh(u)^2) = 2·(log 2 - u - softplus(-2u)), que es estable numéricamente.
    """
    u = mean + torch.exp(log_std) * torch.randn_like(mean)
    log_prob = gaussian_log_prob(u, mean, log_std)
    log_prob = log_prob - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
    return torch.tanh(u), log_prob


# ---------------------------------------------------------------------------
# PPO híbrido
# ---------------------------------------------------------------------------

class HybridActorCriticNet(nn.Module):
    """Codificador compartido + 3 cabezas lineales (igual estructura que el PPO discreto,
    donde Tianshou pone una capa lineal de actor y una de crítico sobre la CNN).

        teclas:  Linear(512 -> 8)   logits de π_K
        cámara:  Linear(512 -> 2)   media de π_C;  log σ es un parámetro aprendido (no depende de s)
        valor:   Linear(512 -> 1)   V(s)
    """

    def __init__(self, in_channels, n_keys=N_KEY_COMBOS, log_std_init=-0.5, device="cpu"):
        super().__init__()
        self.encoder = NatureCNN(in_channels, device=device)
        d = self.encoder.output_dim
        self.key_head = nn.Linear(d, n_keys)
        self.cam_mean = nn.Linear(d, CAM_DIM)
        self.cam_log_std = nn.Parameter(torch.full((CAM_DIM,), float(log_std_init)))
        self.value_head = nn.Linear(d, 1)

    def forward(self, obs):
        h, _ = self.encoder(obs)
        log_std = self.cam_log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).expand(h.shape[0], CAM_DIM)
        return self.key_head(h), self.cam_mean(h), log_std, self.value_head(h).squeeze(-1)


class HybridPPOPolicy(BasePolicy):
    """PPO con recorte (Schulman et al., 2017) sobre la política híbrida factorizada.

    Pérdida por minibatch (la misma forma que el PPO discreto que usamos):
        r      = exp(log π(k,c|s) - log π_old(k,c|s))
        L_clip = -E[min(r·Â, clip(r, 1-ε, 1+ε)·Â)]          Â normalizada por minibatch
        L_V    = E[(V(s) - R)^2]
        L      = L_clip + vf_coef·L_V - ent_coef·(H(π_K) + H(π_C))
    Ventajas con GAE(λ).
    """
    is_hybrid = True

    def __init__(self, net, optim, n_keys=N_KEY_COMBOS, gamma=0.99, gae_lambda=0.95,
                 eps_clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
                 action_space=None, **kwargs):
        super().__init__(action_space=action_space, **kwargs)
        self.net, self.optim = net, optim
        self.n_keys = n_keys
        self.gamma, self.lam = gamma, gae_lambda
        self.eps_clip, self.vf_coef, self.ent_coef = eps_clip, vf_coef, ent_coef
        self.max_grad_norm = max_grad_norm

    @property
    def device(self):
        return next(self.net.parameters()).device

    def optim_dict(self):
        return {"optim": self.optim}

    # --- distribución -------------------------------------------------------
    def _dist(self, obs):
        logits, mean, log_std, value = self.net(obs)
        return logits, mean, log_std, value

    def _log_prob(self, logits, mean, log_std, keys, camera):
        logp_k = F.log_softmax(logits, -1).gather(1, keys[:, None]).squeeze(1)
        return logp_k + gaussian_log_prob(camera, mean, log_std)

    def forward(self, batch, state=None, **kwargs):
        logits, mean, log_std, _ = self._dist(batch.obs)
        if self.training:
            keys = torch.distributions.Categorical(logits=logits).sample()
            camera = mean + torch.exp(log_std) * torch.randn_like(mean)  # el entorno recorta
        else:  # evaluación determinista: la acción más probable
            keys, camera = logits.argmax(-1), mean.clamp(-1, 1)
        return Batch(act=join_action(keys, camera), state=state)

    @torch.no_grad()
    def act(self, obs, stochastic=False):
        """Acción para una sola observación (evaluate.py). Devuelve np.array [k, cp, cy]."""
        logits, mean, log_std, _ = self._dist(torch.as_tensor(obs)[None])
        if stochastic:
            keys = torch.distributions.Categorical(logits=logits).sample()
            camera = (mean + torch.exp(log_std) * torch.randn_like(mean)).clamp(-1, 1)
        else:
            keys, camera = logits.argmax(-1), mean.clamp(-1, 1)
        return join_action(keys, camera)[0].cpu().numpy()

    # --- ventajas (GAE) -----------------------------------------------------
    def process_fn(self, batch, buffer, indices):
        """Calcula V(s), V(s'), log π_old de la acción tomada y las ventajas GAE(λ).

        Los datos vienen en el orden del buffer (cada entorno en su tramo); un episodio
        "se corta" en done o en el último paso juntado de cada entorno, donde se
        usa V(s') como cola (bootstrap).
        """
        dev = self.device
        keys, camera = split_action(batch.act, self.n_keys, dev)
        v_s, v_next, logp_old = [], [], []
        with torch.no_grad():
            for sl in _chunks(len(batch), 256):
                logits, mean, log_std, v = self._dist(batch.obs[sl])
                v_s.append(v)
                logp_old.append(self._log_prob(logits, mean, log_std, keys[sl], camera[sl]))
                v_next.append(self.net(batch.obs_next[sl])[3])
        v_s = torch.cat(v_s).cpu().numpy()
        v_next = torch.cat(v_next).cpu().numpy()

        rew = np.asarray(batch.rew, dtype=np.float32)
        done = np.asarray(batch.done, dtype=bool)
        cut = done.copy()                                   # dónde se corta la recursión
        cut[np.isin(indices, buffer.unfinished_index())] = True
        delta = rew + self.gamma * v_next * (1.0 - done) - v_s
        adv = np.zeros_like(rew)
        last = 0.0
        for t in range(len(rew) - 1, -1, -1):
            last = delta[t] + self.gamma * self.lam * (1.0 - cut[t]) * last
            adv[t] = last

        batch.adv = torch.as_tensor(adv, device=dev)
        batch.returns = torch.as_tensor(adv + v_s, device=dev)
        batch.logp_old = torch.cat(logp_old)
        batch.act_keys, batch.act_cam = keys, camera
        return batch

    # --- actualización ------------------------------------------------------
    def learn(self, batch, batch_size, repeat, **kwargs):
        stats = {k: [] for k in ("loss", "loss/clip", "loss/vf", "loss/ent",
                                 "ent/keys", "ent/camera", "camera_std")}
        for _ in range(repeat):
            for mb in batch.split(batch_size, merge_last=True):
                logits, mean, log_std, value = self._dist(mb.obs)
                logp = self._log_prob(logits, mean, log_std, mb.act_keys, mb.act_cam)
                adv = (mb.adv - mb.adv.mean()) / (mb.adv.std() + 1e-8)
                ratio = torch.exp(logp - mb.logp_old)
                clip_loss = -torch.min(ratio * adv,
                                       ratio.clamp(1 - self.eps_clip, 1 + self.eps_clip) * adv).mean()
                vf_loss = (mb.returns - value).pow(2).mean()
                ent_k = torch.distributions.Categorical(logits=logits).entropy().mean()
                ent_c = gaussian_entropy(log_std).mean()
                loss = clip_loss + self.vf_coef * vf_loss - self.ent_coef * (ent_k + ent_c)

                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optim.step()

                for k, v in (("loss", loss), ("loss/clip", clip_loss), ("loss/vf", vf_loss),
                             ("loss/ent", ent_k + ent_c), ("ent/keys", ent_k),
                             ("ent/camera", ent_c), ("camera_std", log_std.exp().mean())):
                    stats[k].append(v.item())
        return stats


def build_ppo_hybrid(obs_shape, n_keys, action_space, device="cpu", **hp):
    from .agents import PPO_DEFAULTS
    cfg = {**PPO_DEFAULTS, **PPO_HYBRID_DEFAULTS, **hp}
    net = HybridActorCriticNet(obs_shape[0], n_keys, cfg["camera_log_std_init"], device).to(device)
    optim = torch.optim.Adam(net.parameters(), lr=cfg["lr"], eps=1e-5)
    policy = HybridPPOPolicy(
        net, optim, n_keys=n_keys, gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
        eps_clip=cfg["eps_clip"], vf_coef=cfg["vf_coef"], ent_coef=cfg["ent_coef"],
        max_grad_norm=cfg["max_grad_norm"], action_space=action_space)
    return policy, cfg


# ---------------------------------------------------------------------------
# SAC híbrido
# ---------------------------------------------------------------------------

class HybridActor(nn.Module):
    """CNN propia + teclas Linear(512 -> 8) + cámara Linear(512 -> 2 medias + 2 log σ)."""

    def __init__(self, in_channels, n_keys=N_KEY_COMBOS, camera_init_std=0.0,
                 camera_max_std=0.0, device="cpu"):
        super().__init__()
        self.log_std_max = math.log(camera_max_std) if camera_max_std > 0 else LOG_STD_MAX
        self.encoder = NatureCNN(in_channels, device=device)
        d = self.encoder.output_dim
        self.key_head = nn.Linear(d, n_keys)
        self.cam_head = nn.Linear(d, 2 * CAM_DIM)
        if camera_init_std > 0:
            # Cámara "quieta" al inicio: media ≈ 0 (sin giro) y σ = camera_init_std.
            # Con la inicialización por defecto σ ≈ 0,9 y la cámara salta ~10° en cada paso,
            # lo que impide mantener la mira en un tronco el tiempo necesario para romperlo.
            with torch.no_grad():
                self.cam_head.weight.mul_(0.01)
                self.cam_head.bias.zero_()
                self.cam_head.bias[CAM_DIM:] = math.log(camera_init_std)

    def forward(self, obs):
        h, _ = self.encoder(obs)
        mean, log_std = self.cam_head(h).chunk(2, dim=-1)
        return self.key_head(h), mean, log_std.clamp(LOG_STD_MIN, self.log_std_max)


class HybridCritic(nn.Module):
    """Q(s, k, c) para los 8 combos de teclas a la vez: recibe la cámara y devuelve 8 valores.

    Es la extensión natural del crítico de SAC discreto (que da un Q por acción): las
    teclas siguen siendo una salida por combo, y la cámara (continua) entra como input.
    La capa oculta es necesaria: con una capa lineal Q sería lineal en c y el actor
    llevaría la cámara siempre a un extremo.
    """

    def __init__(self, in_channels, n_keys=N_KEY_COMBOS, hidden=256, device="cpu"):
        super().__init__()
        self.encoder = NatureCNN(in_channels, device=device)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.output_dim + CAM_DIM, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, n_keys))

    def forward(self, obs, camera):
        h, _ = self.encoder(obs)
        return self.head(torch.cat([h, camera.to(h.device)], dim=-1))


class HybridSACPolicy(BasePolicy):
    """SAC para la acción híbrida, con dos temperaturas: α_K (teclas) y α_C (cámara).

    Valor suave del estado (para el objetivo de los críticos), con c' ~ π_C(·|s'):
        V(s') = Σ_k π_K(k|s') · [min_j Q̄_j(s', k, c') - α_K·log π_K(k|s')] - α_C·log π_C(c'|s')
    La suma sobre las teclas es exacta (como en SAC discreto); la cámara se muestrea (como
    en SAC continuo). Objetivo con n pasos:  y = Σ γ^i r_{t+i} + γ^n (1-d) V(s_{t+n}).

    Pérdidas:
        críticos:  E[w · (Q_j(s, k, c) - y)^2]          (w = pesos de importancia del PER)
        actor:     E_s[ Σ_k π_K(k|s)(α_K log π_K(k|s) - min_j Q_j(s, k, c̃)) + α_C log π_C(c̃|s) ]
                   con c̃ = tanh(μ + σ·ε) (reparametrización: el gradiente pasa por Q)
        α_K:       log α_K · (H(π_K) - H̄_K)            H̄_K = target_entropy_scale · ln 8
        α_C:       log α_C · (H(π_C) - H̄_C)            H̄_C = -2 (= -dim de la cámara)
    Red objetivo: copia completa cada target_update_freq actualizaciones, o suave con τ.
    """
    is_hybrid = True

    def __init__(self, actor, critic1, critic2, actor_optim, critic_optim, alpha_optim,
                 log_alpha_keys, log_alpha_cam, target_entropy_keys, target_entropy_cam,
                 n_keys=N_KEY_COMBOS, gamma=0.99, tau=0.005, n_step=1, target_update_freq=0,
                 alpha_min=0.0, alpha_max=0.0, camera_mean_reg=0.0, action_space=None, **kwargs):
        super().__init__(action_space=action_space, **kwargs)
        import copy
        self.actor, self.critic1, self.critic2 = actor, critic1, critic2
        self.critic1_old, self.critic2_old = copy.deepcopy(critic1), copy.deepcopy(critic2)
        self.critic1_old.eval(), self.critic2_old.eval()
        self.actor_optim, self.critic_optim, self.alpha_optim = actor_optim, critic_optim, alpha_optim
        self.log_alpha_keys, self.log_alpha_cam = log_alpha_keys, log_alpha_cam
        self.target_entropy_keys, self.target_entropy_cam = target_entropy_keys, target_entropy_cam
        self.n_keys, self.gamma, self.tau, self.n_step = n_keys, gamma, tau, int(n_step)
        self.target_update_freq = int(target_update_freq)
        self.camera_mean_reg = float(camera_mean_reg)
        self._n_updates = 0
        self._log_alpha_bounds = None
        if alpha_min > 0 and alpha_max > 0:
            self._log_alpha_bounds = (math.log(alpha_min), math.log(alpha_max))
            self._clamp_alpha()

    @property
    def device(self):
        return next(self.actor.parameters()).device

    def optim_dict(self):
        return {"actor_optim": self.actor_optim, "critic_optim": self.critic_optim,
                "alpha_optim": self.alpha_optim}

    def train(self, mode=True):
        self.training = mode
        self.actor.train(mode), self.critic1.train(mode), self.critic2.train(mode)
        return self

    def _alphas(self):
        return self.log_alpha_keys.detach().exp(), self.log_alpha_cam.detach().exp()

    def _clamp_alpha(self):
        if self._log_alpha_bounds is not None:
            with torch.no_grad():
                self.log_alpha_keys.clamp_(*self._log_alpha_bounds)
                self.log_alpha_cam.clamp_(*self._log_alpha_bounds)

    # --- actuar -------------------------------------------------------------
    def forward(self, batch, state=None, input="obs", **kwargs):
        logits, mean, log_std = self.actor(batch[input])
        if self.training:
            keys = torch.distributions.Categorical(logits=logits).sample()
            camera, _ = sample_tanh_gaussian(mean, log_std)
        else:
            keys, camera = logits.argmax(-1), torch.tanh(mean)
        return Batch(act=join_action(keys, camera), state=state)

    @torch.no_grad()
    def act(self, obs, stochastic=False):
        logits, mean, log_std = self.actor(torch.as_tensor(obs)[None])
        if stochastic:
            keys = torch.distributions.Categorical(logits=logits).sample()
            camera, _ = sample_tanh_gaussian(mean, log_std)
        else:
            keys, camera = logits.argmax(-1), torch.tanh(mean)
        return join_action(keys, camera)[0].cpu().numpy()

    # --- objetivo de los críticos -------------------------------------------
    @torch.no_grad()
    def _soft_value(self, buffer, indices):
        obs_next = buffer[indices].obs_next
        logits, mean, log_std = self.actor(obs_next)
        logp_k = F.log_softmax(logits, -1)
        camera, logp_c = sample_tanh_gaussian(mean, log_std)
        q = torch.min(self.critic1_old(obs_next, camera), self.critic2_old(obs_next, camera))
        a_k, a_c = self._alphas()
        return (logp_k.exp() * (q - a_k * logp_k)).sum(-1) - a_c * logp_c

    def process_fn(self, batch, buffer, indices):
        return self.compute_nstep_return(batch, buffer, indices, self._soft_value,
                                         self.gamma, self.n_step)

    # --- actualización ------------------------------------------------------
    def learn(self, batch, **kwargs):
        dev = self.device
        weight = batch.pop("weight", 1.0)
        if isinstance(weight, torch.Tensor):
            weight = weight.to(dev).flatten()
        y = batch.returns.to(dev).flatten()
        keys, camera = split_action(batch.act, self.n_keys, dev)
        camera = camera.clamp(-1, 1)

        # críticos
        q1 = self.critic1(batch.obs, camera).gather(1, keys[:, None]).squeeze(1)
        q2 = self.critic2(batch.obs, camera).gather(1, keys[:, None]).squeeze(1)
        td1, td2 = q1 - y, q2 - y
        critic_loss = (td1.pow(2) * weight).mean() + (td2.pow(2) * weight).mean()
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()
        batch.weight = ((td1.abs() + td2.abs()) / 2).detach()  # nuevas prioridades del PER

        # actor
        a_k, a_c = self._alphas()
        logits, mean, log_std = self.actor(batch.obs)
        logp_k = F.log_softmax(logits, -1)
        p_k = logp_k.exp()
        cam_new, logp_c = sample_tanh_gaussian(mean, log_std)
        q = torch.min(self.critic1(batch.obs, cam_new), self.critic2(batch.obs, cam_new))
        actor_loss = ((p_k * (a_k * logp_k - q)).sum(-1) + a_c * logp_c).mean()
        if self.camera_mean_reg > 0:
            # Sin esto, si la media antes de tanh crece mucho, tanh se satura (gradiente ≈ 0)
            # y la cámara queda pegada girando al máximo aunque Q diga que es malo.
            actor_loss = actor_loss + self.camera_mean_reg * mean.pow(2).sum(-1).mean()
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # temperaturas
        ent_k = -(p_k * logp_k).sum(-1).detach()
        ent_c = -logp_c.detach()
        alpha_loss = (self.log_alpha_keys * (ent_k - self.target_entropy_keys)).mean() + \
                     (self.log_alpha_cam * (ent_c - self.target_entropy_cam)).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()
        self._clamp_alpha()

        self._sync_target()
        a_k, a_c = self._alphas()
        return {
            "loss/actor": actor_loss.item(),
            "loss/critic": critic_loss.item(),
            "loss/alpha": alpha_loss.item(),
            "alpha/keys": a_k.item(),
            "alpha/camera": a_c.item(),
            "ent/keys": ent_k.mean().item(),
            "ent/camera": ent_c.mean().item(),
            "camera_std": log_std.exp().mean().item(),
            "camera_abs_mean": torch.tanh(mean).abs().mean().item(),
        }

    def _sync_target(self):
        self._n_updates += 1
        pairs = ((self.critic1_old, self.critic1), (self.critic2_old, self.critic2))
        if self.target_update_freq > 0:
            if self._n_updates % self.target_update_freq == 0:
                for old, new in pairs:
                    old.load_state_dict(new.state_dict())
        else:
            for old, new in pairs:
                for o, n in zip(old.parameters(), new.parameters()):
                    o.data.mul_(1 - self.tau).add_(self.tau * n.data)


def build_sac_hybrid(obs_shape, n_keys, action_space, device="cpu", **hp):
    from .agents import SAC_DEFAULTS
    cfg = {**SAC_DEFAULTS, **SAC_HYBRID_DEFAULTS, **hp}
    c = obs_shape[0]
    actor = HybridActor(c, n_keys, float(cfg["camera_init_std"]), float(cfg["camera_max_std"]),
                        device).to(device)
    critic1 = HybridCritic(c, n_keys, int(cfg["critic_hidden"]), device).to(device)
    critic2 = HybridCritic(c, n_keys, int(cfg["critic_hidden"]), device).to(device)
    log_alpha_keys = nn.Parameter(torch.zeros(1, device=device))
    a_cam0 = float(cfg["alpha_camera_init"])
    log_alpha_cam = nn.Parameter(torch.full((1,), math.log(a_cam0) if a_cam0 > 0 else 0.0,
                                            device=device))
    target_update_freq = round(cfg["target_update_steps"] * cfg["update_per_step"]) \
        if cfg["target_update_steps"] else 0
    policy = HybridSACPolicy(
        actor, critic1, critic2,
        actor_optim=torch.optim.Adam(actor.parameters(), lr=cfg["actor_lr"]),
        critic_optim=torch.optim.Adam(list(critic1.parameters()) + list(critic2.parameters()),
                                      lr=cfg["critic_lr"]),
        alpha_optim=torch.optim.Adam([log_alpha_keys, log_alpha_cam], lr=cfg["alpha_lr"]),
        log_alpha_keys=log_alpha_keys, log_alpha_cam=log_alpha_cam,
        target_entropy_keys=cfg["target_entropy_scale"] * math.log(n_keys),
        target_entropy_cam=cfg["target_entropy_camera"],
        n_keys=n_keys, gamma=cfg["gamma"], tau=cfg["tau"], n_step=cfg["n_step"],
        target_update_freq=target_update_freq,
        alpha_min=cfg["alpha_min"], alpha_max=cfg["alpha_max"],
        camera_mean_reg=cfg["camera_mean_reg"], action_space=action_space)
    return policy, cfg


def _chunks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(n, i + size))


HYBRID_BUILDERS = {"ppo": build_ppo_hybrid, "sac": build_sac_hybrid}
