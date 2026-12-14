# Agentes híbridos: PPO y SAC con teclas discretas + cámara continua

Implementación propia en `src/mrl/hybrid.py` (los discretos usan las clases de Tianshou; los híbridos no).

## Qué cambia respecto a los discretos

Lo único que cambia es la **representación de la acción**. Todo lo demás queda igual para que la comparación discreto → híbrido sea justa: mismo entorno (repetición de acción 4, 4 frames de 64×64), misma CNN, mismos hiperparámetros de cada algoritmo, mismo Collector, buffers y trainers de Tianshou, y los mismos 20 mundos de evaluación.

| | Discreto | Híbrido |
|---|---|---|
| Acción | `Discrete(72)` = 8 combos de teclas × 9 giros fijos de ±15° | `(k, c)`: combo de teclas `k ∈ {0..7}` + cámara `c ∈ [-1, 1]²` (× 15° → giro de hasta ±15°) |
| Política | Categorical(72) | Categorical(8) para las teclas × Gaussiana 2D para la cámara, **independientes** |
| En el buffer | un entero | vector `[k, c_pitch, c_yaw]` (wrapper `FlatHybridAction`) |

Con la política factorizada `π(k, c | s) = π_K(k | s) · π_C(c | s)`:

- `log π(k, c) = log π_K(k) + log π_C(c)`
- `H(π) = H(π_K) + H(π_C)`

## PPO híbrido (`HybridPPOPolicy`)

- Red: CNN compartida + 3 capas lineales: logits de teclas (8), media de la cámara (2) y valor V(s). El log σ de la cámara es un parámetro aprendido que no depende del estado (como en PPO continuo estándar), y parte en σ ≈ 0,6.
- La Gaussiana no está acotada. Se guarda la muestra sin recortar (para calcular bien log π) y el entorno recorta a [-1, 1].
- Pérdida: `L = -min(r·Â, clip(r, 0,8, 1,2)·Â) + 0,5·(V - R)² - 0,01·(H_teclas + H_cámara)`, con `r = exp(log π - log π_old)` usando el log π conjunto.
- Ventajas: GAE(λ = 0,95), escrito a mano, normalizadas por minibatch.
- Hiperparámetros: los mismos `PPO_DEFAULTS` del PPO discreto, más `camera_log_std_init = -0.5`.

## SAC híbrido (`HybridSACPolicy`)

- Actor: CNN + logits de teclas (8) + media y log σ de la cámara (2 + 2). La cámara se aplasta con tanh (`c = tanh(u)`), con la corrección del cambio de variable en log π.
- Críticos (2, más sus copias objetivo): `Q(s, c)` devuelve 8 valores, uno por combo de teclas. Es como en SAC discreto (un Q por acción), pero con la cámara como entrada. Usa una capa oculta de 256 porque, si Q fuera lineal en c, el actor empujaría la cámara siempre a un extremo.
- Hay dos temperaturas, cada una con su entropía objetivo:
  - α_K (teclas): `0,5 · ln 8 ≈ 1,04` con el preset denso.
  - α_C (cámara): `-2`, es decir `-dim`, como en SAC continuo.
- Valor objetivo: `V(s') = Σ_k π_K(k|s')·[min Q̄(s',k,c') - α_K log π_K(k|s')] - α_C log π_C(c'|s')`, con `c' ~ π_C`. La suma sobre las teclas es exacta y la cámara se muestrea.
- Actor: `Σ_k π_K(k|s)(α_K log π_K(k|s) - min Q(s,k,c̃)) + α_C log π_C(c̃|s)`, donde `c̃` se reparametriza para que el gradiente pase por Q.
- Usa todo lo del preset **denso**:
  - retornos de 5 pasos
  - PER
  - α en [0,005; 0,2]
  - 0,5 actualizaciones por paso
  - copia de la red objetivo cada 8000 pasos
  - 20 000 pasos al azar al inicio

## Qué viene de Tianshou y qué es nuestro

- **Nuestro:** redes, distribuciones, muestreo y log π (incluida la corrección de tanh), GAE, todas las pérdidas, el ajuste de las dos α, la actualización de la red objetivo, el armado del objetivo suave V(s') y la elección de acción al evaluar.
- **De Tianshou** (lo mismo que usan los discretos): `BasePolicy` (la interfaz), `Collector`, los buffers (también el priorizado), `onpolicy_trainer` / `offpolicy_trainer`, el logger y `compute_nstep_return`. Esta última solo recorre los índices del buffer para sumar las n recompensas; el valor que se le suma al final lo calcula nuestra función.

## Prueba de cordura (sin Minecraft)

`scripts/sanity_hybrid.py` es un problema de juguete. La imagen es negra o blanca, y según el color hay un combo de teclas correcto y una cámara correcta. Verifica que el agente aprende las dos partes a la vez.

```bash
python scripts/sanity_hybrid.py --algo sac   # ~10 min CPU: teclas OK, cámara a < 0,05 del objetivo
python scripts/sanity_hybrid.py --algo ppo   # ~3 min CPU:  teclas OK, cámara a < 0,3
```

En PPO la cámara determinista queda corrida hacia el borde (por ejemplo 0,76 en vez de 0,5). Es un efecto conocido de recortar una Gaussiana ancha (Chou et al., 2017): el recorte hace que la media óptima se mueva hacia afuera, y el sesgo se achica a medida que σ baja. En MineRL conviene reportar también la evaluación `--stochastic` de PPO híbrido.

## Entrenar

```bash
# Prueba rápida
python scripts/train.py --algo ppo --mode hybrid --dry-run
python scripts/train.py --algo sac --mode hybrid --preset denso --dry-run

# Real (misma cantidad de pasos que su versión discreta)
python scripts/train.py --algo ppo --mode hybrid --task treechop --seed 0 --steps 500000 --threads 14
python scripts/train.py --algo sac --mode hybrid --preset denso --task treechop --seed 0 --steps 500000 --threads 14
```

Los resultados quedan en `runs/treechop/ppo_hybrid/seed<N>/` y `runs/treechop/sac_hybrid_denso/seed<N>/`. Se retoma igual que los discretos, con `--resume`.

Qué mirar en TensorBoard (`update/...`):

- PPO: `ent/keys` (máximo ln 8 = 2,08), `ent/camera` y `camera_std`. `camera_std` debería bajar de 0,6 a medida que la cámara se vuelve precisa.
- SAC: `alpha/keys` y `alpha/camera` deberían moverse dentro de [0,005; 0,2]. `ent/keys` debería ir hacia 1,04 y `ent/camera` hacia -2.

### Si SAC híbrido no aprende: `--preset denso_cam`

**Qué pasó con `denso` (3 semillas, Bastián):**

- **La cámara nunca dejó de ser casi aleatoria.** `camera_std` se quedó en ~0,86 todo el entrenamiento y `ent/camera` en ~1,3, cerca del máximo de 1,39.
- **Las teclas también siguieron casi al azar.** `ent/keys` quedó en ~2,0, con máximo 2,08.
- **α_teclas y α_cámara se fueron al mínimo (0,005).** El problema no fue un exceso de entropía forzada: la política no tenía de dónde aprender.
- **No aprendió.** La recompensa final fue de 1 a 3 troncos, como un agente al azar.

**Explicación:** con σ ≈ 0,9 la vista salta ~10° en cada paso. Para romper un tronco hay que mantener la mira en él varios pasos seguidos, así que el agente casi nunca recibe recompensa, los críticos no distinguen acciones y la política sigue al azar. En el discreto, una de las 9 opciones de cámara es "no girar", y basta aprender a elegirla. En el híbrido, quedarse quieto exige achicar σ, y para eso hace falta una señal que no llega. PPO híbrido tuvo el mismo síntoma: `camera_std` se quedó en 0,59, y la semilla 2 no aprendió.

**`denso_cam` = `denso` sin cambiar nada de lo compartido con el discreto, más 4 ajustes que solo afectan la cámara:**

| Parámetro | Valor | Para qué |
|---|---|---|
| `camera_init_std` | 0,2 | la cámara parte centrada (sin giro) y con σ = 0,2 (≈ 3°) |
| `warmup_policy` | 1 | los 20 000 pasos iniciales usan esa política, no giros uniformes de ±15° |
| `alpha_camera_init` | 0,005 | α_cámara parte en el mínimo: si parte en 0,2, el bono de entropía vuelve a abrir σ a ~0,9 |
| `camera_max_std` | 0,3 | tope a σ (≈ 4,5°) para acotar el ruido de exploración, como el ruido acotado de TD3 |

```bash
python scripts/train.py --algo sac --mode hybrid --preset denso_cam --task treechop --seed 0 --steps 500000 --threads 14
```

Los resultados quedan en `runs/treechop/sac_hybrid_denso_cam/seed<N>/`. En el informe se reporta así: con la inicialización estándar, SAC híbrido no aprendió (hallazgo); con una cámara que parte quieta y un ruido acotado, se prueba si eso basta.

Qué mirar en TensorBoard:

- `update/camera_std` ≤ 0,3.
- `update/ent/keys` bajando de 2,08 hacia 1,04.
- `train/reward` subiendo sobre ~3 antes de los 150–200k pasos.

### Último intento: `--preset denso_ancla`

Con `denso_cam` (corrida de 170k pasos) tampoco aprendió:

- `camera_std` quedó en el tope de 0,3.
- `ent/keys` siguió en ~2,07, es decir, teclas al azar.
- La recompensa se quedó en ~1 tronco por episodio.

En pruebas de juguete con la configuración `denso`, las teclas aprenden, pero la media de la cámara se va al borde (±1, girar 15° en cada paso) y tanh se satura. Esto pasó también con retornos de 1 paso, así que no se debe a n_step.

`denso_ancla` deja la cámara "anclada" cerca de no girar, salvo que Q muestre claramente que conviene girar. Así el agente puede mantener la mira y las teclas tienen de dónde aprender. Cambia tres cosas:

- `camera_init_std` = 0,1 y `camera_max_std` = 0,15: ruido de ≈1,5° a ≈2°.
- `camera_mean_reg` = 0,05: penalización L2 a la media antes de tanh, para evitar la saturación (la implementación original de SAC usa 1e-3).
- Los pasos iniciales vuelven a ser al azar, como en el discreto.

Todo lo compartido con SAC discreto sigue igual. Ahora `update/camera_abs_mean` registra |tanh(media)|: si se acerca a 1, la cámara está saturada.

## Evaluar y graficar

```bash
python scripts/evaluate.py --run runs/treechop/ppo_hybrid/seed0
python scripts/evaluate.py --run runs/treechop/ppo_hybrid/seed0 --stochastic
python scripts/plot_curvas.py --mode hybrid    # curvas de los híbridos
python scripts/plot_curvas.py --mode all       # recompensa de discretos e híbridos juntos
```

En los híbridos, `evaluate.py` cuenta `top_action` sobre los 8 combos de teclas y agrega `mean_abs_pitch_deg` / `mean_abs_yaw_deg`, el tamaño medio del giro de cámara en grados.

## Referencias

- Schulman et al. (2017). *Proximal Policy Optimization Algorithms*.
- Haarnoja et al. (2018). *Soft Actor-Critic Algorithms and Applications* (α automático y corrección de tanh).
- Christodoulou (2019). *Soft Actor-Critic for Discrete Action Settings*.
- Neunert et al. (2020). *Continuous-Discrete Reinforcement Learning for Hybrid Control in Robotics* (política híbrida factorizada).
- Chou, Maturana y Scherer (2017). *Improving Stochastic Policy Gradients in Continuous Control with Deep RL using the Beta Distribution* (sesgo por recorte).
