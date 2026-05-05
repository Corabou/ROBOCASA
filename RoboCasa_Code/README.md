# RoboCasa RL — TQC sur CloseCabinet

Apprentissage par renforcement (PPO et TQC) sur des tâches atomiques RoboCasa avec un robot PandaOmron. Ce projet documente une démarche expérimentale itérative ayant abouti à un modèle TQC qui résout la tâche **CloseCabinet** avec un taux de succès de **11/100 (11%)** sur 100 épisodes d'évaluation.

Voir le **rapport complet** : `RAPPORT.md` (ou `RAPPORT.pdf`/`RAPPORT.docx`).

## Modèle final

```
runs/run16_close_simple/checkpoints/ppo_100000_steps.zip
```

- Algorithme : **TQC** (Truncated Quantile Critics, sb3-contrib)
- Tâche : **CloseCabinet** (cabinet à un battant)
- Reward shaping : sparse, `-distance(gripper, handle) - 0.1 + 500 × is_closed()`
- Steps d'entraînement : 100 000 (le checkpoint de référence ; le training a continué jusqu'à 1M mais le 100k est le pic confirmé)
- Évaluation finale : **11/100 succès** sur 4 seeds différents (42, 0, 100, 200), intervalle de confiance 95% : [6.3%, 18.7%]

## Repository layout

```
RoboCasa_Code/
│
├── README.md                                # Ce fichier
├── RAPPORT.md / RAPPORT.docx                # Rapport scientifique complet
├── auto_backup_checkpoints.sh               # Sauvegarde auto des checkpoints (utilisé pendant le training)
├── visualize_custom_env.py                  # Visualisation random-action d'un env custom
│
├── env/                                     # Environnements RoboCasa custom (3 tâches)
│   ├── __init__.py
│   ├── custom_pnp_counter_to_cab.py         #   Tâche initiale (runs 1-6, échec)
│   ├── custom_turn_on_sink_faucet.py        #   Pivot 1 (runs 7-10, échec)
│   └── custom_close_cabinet.py              #   Tâche finale (runs 11-17, 11% succès) ⭐
│
├── rl_scripts/                              # Code d'entraînement et d'évaluation
│   ├── train_robocasa.py                    #   Training PPO ou TQC (--algo)
│   └── eval_robocasa.py                     #   Évaluation + vidéos multi-cam
│
├── diagnostics/                             # Scripts de diagnostic (debug ad hoc)
│   ├── test_curriculum.py                   #   Valide la téléportation pomme (bug run 4)
│   ├── test_handle_pos.py                   #   Compare handle vs fixture (proxy bug)
│   ├── test_door_pos.py                     #   Liste les bodies "door" et leurs positions
│   ├── test_door_joints.py                  #   Vérifie le nombre de joints de porte
│   ├── test_eval_state.py                   #   Replay un épisode et logue l'état
│   └── test_ep4_state.py                    #   Variante ciblant l'épisode 4
│
├── runs/                                    # Logs TensorBoard + checkpoints
│   ├── _smoke_tests/                        #   12 tests de fumée (démarrage uniquement)
│   │   ├── smoke/, smoke_close/, smoke_close_v3/, smoke_close_v4/,
│   │   ├── smoke_close_v4_h350/, smoke_close_v5/, smoke_curr_v2/,
│   │   ├── smoke_curriculum/, smoke_faucet/, smoke_faucet_v4/,
│   │   └── smoke_run17/, smoke_tqc/
│   │
│   ├── PnPCounterToCab_20260429_170130/     #   Run 1 — PnP baseline (reach plateau)
│   ├── run2_improved/                       #   Run 2 — PnP + bonus saisie (hacking bowl)
│   ├── run3_grasp_signal/                   #   Run 3 — PnP ent_coef↑ (action divergence)
│   ├── run4_curriculum_p1/                  #   Run 4 — PnP curriculum (bug dict iteration)
│   ├── run5_curriculum_FIXED/               #   Run 5 — PnP curriculum corrigé (0/10)
│   ├── run6_anti_hack/                      #   Run 6 — PnP anti-hack (abandon PnP)
│   ├── run7_faucet/                         #   Run 7 — Faucet baseline (mauvais proxy)
│   ├── run8_faucet_v2/                      #   Run 8 — Faucet v2 (hacking q=0.39)
│   ├── run10_faucet_v4/                     #   Run 10 — Faucet v4 (abandon faucet)
│   ├── run11_close_cabinet/                 #   Run 11 — Close v1 (mauvais proxy fixture)
│   ├── run12_close_v2/                      #   Run 12 — Close v2 (optimum local)
│   ├── run13_close_v3/                      #   Run 13 — Close v3 (oscillation hacking)
│   ├── run14_close_tqc/                     #   Run 14 — Premier TQC (reward v3)
│   ├── run15_close_tqc_1M/                  #   Run 15 — TQC + reward v4 (échec)
│   ├── run16_close_simple/                  #   ⭐ MODÈLE FINAL — TQC + reward v5 (11% succès)
│   │   ├── checkpoints/                     #     ppo_{100k..1M}_steps.zip (10 fichiers)
│   │   └── tb/                              #     logs TensorBoard
│   └── run17_fine_checkpoints/              #   Run 17 — Reproduction échouée (seed 17)
│
├── eval_videos/                             # Vidéos d'évaluation, groupées par phase narrative
│   ├── phase1_pnp_PPO/                      #   PnPCounterToCab — runs 1-6 (échec)
│   │   ├── run1_pnp_initial/
│   │   ├── run2_improved/
│   │   ├── run3_grasp_signal/
│   │   ├── run4_curriculum_p1/
│   │   ├── run5_curriculum_FIXED/
│   │   ├── run5_extra_curriculum/           #     éval supplémentaire (curriculum)
│   │   ├── run5_extra_curr_v5/              #     éval supplémentaire (curriculum v5)
│   │   └── run6_anti_hack/
│   │
│   ├── phase2_faucet_PPO/                   #   TurnOnSinkFaucet — runs 7-10 (échec)
│   │   ├── run7_faucet/
│   │   ├── run8_faucet_v2/
│   │   └── run10_faucet_v4/
│   │
│   ├── phase3_close_PPO/                    #   CloseCabinet PPO — runs 11-13
│   │   ├── run11_close_cabinet/
│   │   ├── run12_close_v2/
│   │   └── run13_close_v3/
│   │
│   ├── phase4_close_TQC/                    #   CloseCabinet TQC — runs 14-15
│   │   ├── run14_close_tqc/
│   │   └── run15_close_tqc_1M_100k/
│   │
│   ├── phase5_run16_FINAL/                  #   ⭐ Run 16 — résultat final
│   │   ├── 100k_deterministic/              #     Pic deterministic (1/10 succès, reward 213k)
│   │   ├── 100k_stochastic/                 #     Mode stochastic (2/10 succès)
│   │   ├── validation_4seeds/               #     Validation statistique (100 ép, 4 seeds → 11%)
│   │   │   ├── seed42_25ep/
│   │   │   ├── seed0_25ep/
│   │   │   ├── seed100_25ep/
│   │   │   └── seed200_25ep/
│   │   ├── post_100k_deterministic/         #     Checkpoints 200k → 1M (catastrophic forgetting)
│   │   │   └── 200k/, 300k/, ..., 900k/, final/, final_1M/
│   │   └── post_100k_stochastic/            #     Idem en mode stochastic
│   │       └── 300k/, 600k/, 700k/
│   │
│   └── phase6_run17_reproduction/           #   Tentative de reproduction (échec)
│       ├── 10k/
│       └── 70k/
│
└── backups/                                 # Sauvegardes manuelles
    └── SAUVEGARDE_100k_succes_garanti.zip   #   Copie de sécurité du checkpoint 100k
```

**Note** : les dossiers `robocasa/` et `robosuite/` (un niveau au-dessus) sont des dépôts upstream installés en mode editable. Ils ne sont **pas** versionnés dans Git (cf. `.gitignore`). Suivre la procédure d'installation ci-dessous.

## 1. Installation

### 1.1. Layout attendu

```
ROBOCASA_PROJET/
├── .venv/                       # Environnement Python 3.10
├── robocasa/                    # https://github.com/robocasa/robocasa (clone editable, à installer)
├── robosuite/                   # https://github.com/ARISE-Initiative/robosuite (clone editable, à installer)
└── RoboCasa_Code/               # ce dossier (versionné)
```

### 1.2. Cloner les dépendances externes

Depuis `ROBOCASA_PROJET/` (un niveau au-dessus de ce dossier) :

```bash
cd /Users/corabouvier/Desktop/ROBOCASA_PROJET

# robosuite à un commit spécifique (compatible robocasa)
git clone https://github.com/ARISE-Initiative/robosuite.git
cd robosuite
git checkout aaa8b9b214ce8e77e82926d677b4d61d55e577ab
cd ..

# robocasa à un commit spécifique
git clone https://github.com/robocasa/robocasa.git
cd robocasa
git checkout 0f59111531118148b3d9383ab2e3e28f66d324fd
cd ..
```

### 1.3. Setup de l'environnement Python

```bash
cd /Users/corabouvier/Desktop/ROBOCASA_PROJET

# Python 3.10 requis (3.14+ ne fonctionne pas : robocasa épingle numpy 2.2.5 / mujoco 3.3.1 / numba 0.61.2)
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip "setuptools<81" wheel

# Installer robosuite puis robocasa (l'ordre compte)
pip install -e ./robosuite
pip install -e ./robocasa

# Dépendances RL
pip install stable-baselines3 sb3-contrib matplotlib imageio[ffmpeg]

# Initialiser les macros internes (DOIT être lancé depuis le clone, pas depuis ROBOCASA_PROJET/)
cd robocasa  && python -m robocasa.scripts.setup_macros  && cd ..
cd robosuite && python -m robosuite.scripts.setup_macros && cd ..

# Télécharger les assets de cuisine (~22 Go disque). Skip si déjà téléchargés.
cd robocasa && python -m robocasa.scripts.download_kitchen_assets && cd ..
```

### 1.4. Activer le venv pour chaque session

```bash
cd /Users/corabouvier/Desktop/ROBOCASA_PROJET/RoboCasa_Code
source ../.venv/bin/activate
```

## 2. Reproduire les résultats

### 2.1. Évaluer le modèle final (recommandé en premier)

```bash
cd RoboCasa_Code
source ../.venv/bin/activate

# Évaluation deterministic standard (10 épisodes)
python rl_scripts/eval_robocasa.py \
    --task CloseCabinet \
    --algo tqc \
    --model_path runs/run16_close_simple/checkpoints/ppo_100000_steps.zip \
    --episodes 10 --seed 42 --save_video \
    --video_path eval_videos_final
```

⏱️ ~10 min. Résultat attendu : **1/10 succès en deterministic** (l'épisode 1 atteint reward ~213k avec `Success=True`).

### 2.2. Évaluation statistiquement robuste (100 épisodes, 4 seeds)

```bash
for seed in 42 0 100 200; do
    echo "=== Seed $seed ==="
    python rl_scripts/eval_robocasa.py \
        --task CloseCabinet --algo tqc \
        --model_path runs/run16_close_simple/checkpoints/ppo_100000_steps.zip \
        --episodes 25 --seed $seed --save_video \
        --video_path "eval_videos_seed${seed}_25ep" 2>&1 | tail -3
done
```

⏱️ ~1h40. Résultat attendu : **11/100 succès (11%)**.

### 2.3. Évaluation stochastique (mode policy non-deterministic)

```bash
python rl_scripts/eval_robocasa.py \
    --task CloseCabinet --algo tqc \
    --model_path runs/run16_close_simple/checkpoints/ppo_100000_steps.zip \
    --episodes 10 --seed 42 --save_video \
    --stochastic \
    --video_path eval_videos_stochastic
```

Résultat attendu : **2/10 succès** (mode stochastic récupère plus de marges que deterministic).

### 2.4. Reproduire le training final

```bash
caffeinate -d -i python rl_scripts/train_robocasa.py \
    --task CloseCabinet \
    --algo tqc \
    --headless --no_wandb \
    --n_envs 1 \
    --total_timesteps 1_000_000 \
    --learning_rate 3e-4 \
    --checkpoint_freq 100_000 \
    --seed 16 \
    --exp_name run16_reproduction
```

⏱️ ~9h sur CPU. Le checkpoint à 100k est le **pic** de la policy ; les checkpoints suivants subissent un catastrophic forgetting (cf. rapport).

## 3. Tâches supportées

Le script `train_robocasa.py` accepte trois tâches via `--task` :

| Tâche | Description | Status |
|---|---|---|
| `PnPCounterToCab` | Pick-and-place pomme → placard | Échec (0/10), exploration gap |
| `TurnOnSinkFaucet` | Tourner le robinet | Échec (0/10), reward hacking |
| **`CloseCabinet`** | Fermer une porte de placard | **Succès (11%)** ⭐ |

Voir `RAPPORT.md` section 2.2 pour le récit du parcours et la justification des pivots.

## 4. Algorithmes supportés

Via `--algo` :

- `ppo` : Stable-Baselines3 PPO (on-policy). Utilisé pour les runs 1-13.
- `tqc` : sb3-contrib TQC (off-policy SOTA). Utilisé pour les runs 14-17. **C'est l'algorithme du modèle final**.

## 5. Hyperparamètres clés du run final (run 16)

| Paramètre | Valeur |
|---|---|
| Algorithme | TQC |
| Learning rate | 3e-4 |
| Buffer size | 500 000 |
| Batch size | 256 |
| Tau | 0.005 |
| Gamma | 0.99 |
| Train freq | 1 step |
| Gradient steps | 1 |
| Learning starts | 5 000 |
| Ent_coef | auto |
| Top quantiles to drop per net | 2 |
| N_quantiles | 25 |
| N_critics | 2 |
| Horizon (épisode) | 350 steps |
| Total timesteps | 1 000 000 (checkpoint 100k retenu) |

## 6. Reward shaping (run 16, version v5 finale)

```python
def reward(self, action=None):
    gripper_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]]
    handle_pos = self.sim.data.body_xpos[
        self.sim.model.body_name2id(f"{self.fxtr.naming_prefix}door_handle_main")
    ]
    d = np.linalg.norm(gripper_pos - handle_pos)
    reward = -d - 0.1                           # pénalité distance + temps
    if self._check_success():
        reward += 500.0                          # bonus terminal
    return float(reward)
```

Cette formulation **sparse** est anti-hacking par construction : la seule façon de maximiser le retour est de fermer la porte rapidement.

## 7. Structure du training en cours

À l'entraînement, le script crée :

```
runs/<exp_name>/
├── checkpoints/        # ppo_<step>_steps.zip toutes les --checkpoint_freq
├── tb/                 # logs TensorBoard
├── wandb_models/       # checkpoints W&B (si W&B activé)
└── final_model.zip     # modèle après --total_timesteps
```

Surveiller en temps réel :

```bash
tensorboard --logdir runs --port 6007
```

## 8. Scripts de diagnostic

Plusieurs scripts ad hoc ont été utilisés pour diagnostiquer les failure modes (regroupés dans `diagnostics/`) :

- `diagnostics/test_curriculum.py` : valide la téléportation de la pomme près du gripper (curriculum bug du run 4)
- `diagnostics/test_handle_pos.py` : compare position du handle vs position du fixture (proxy bug)
- `diagnostics/test_door_pos.py` : liste tous les bodies "door" de la scène et leurs positions
- `diagnostics/test_door_joints.py` : vérifie le nombre de joints de porte dans cab_1
- `diagnostics/test_eval_state.py` : replay un épisode et logue l'état de la porte step par step
- `diagnostics/test_ep4_state.py` : variante de `test_eval_state.py` ciblant l'épisode 4

## 9. Troubleshooting

- **`AttributeError: 'NoneType' object has no attribute 'robot_model'` dans `GymWrapper`** : RoboCasa initialise les robots paresseusement au premier `reset()`. Les scripts appellent `env.reset()` une fois avant le wrapping. Ne pas supprimer cet appel.
- **`FileNotFoundError: .../robocasa/models/assets/box_links/...`** : tu as lancé le script depuis `ROBOCASA_PROJET/`, où le clone `robocasa/` shadow le package installé. Lance depuis `RoboCasa_Code/`, depuis le clone, ou depuis `/tmp`.
- **`No module named 'stable_baselines3'` / `mujoco` / `sb3_contrib`** : le venv n'est pas activé. `source ../.venv/bin/activate`.
- **Linter errors `No name 'environments' in module 'robocasa'`** : faux positif (le linter ne résout pas les installs editable). Le code fonctionne.
- **TensorBoard `ModuleNotFoundError: No module named 'pkg_resources'`** : `pip install "setuptools<81"`.
- **Reward stagne à -300 sur les 50 premières k steps** : normal en début de training avec reward sparse. Le breakthrough arrive typiquement vers 70-100k steps (run 16).
- **Reward training très haut (>2000) mais 0/10 succès en eval** : symptôme de catastrophic forgetting + écart entre policy stochastic (training) et deterministic (eval). Tester `--stochastic` à l'eval.

## 10. Voir aussi

- `RAPPORT.md` : rapport scientifique complet (méthode, résultats, 7 failure modes, discussion).
- Vidéos clés :
  - `eval_videos_run16_100k/checkpoints/eval_ep_0.mp4` (succès deterministic, reward 213k)
  - `eval_videos_run16_100k_stoch/checkpoints/eval_ep_0.mp4` (succès stochastic 1)
  - `eval_videos_run16_100k_stoch/checkpoints/eval_ep_3.mp4` (succès stochastic 2)
