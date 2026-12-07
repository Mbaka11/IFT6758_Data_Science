"""
Q1 (b) et (c) : vérification numérique avec le code du devoir.

On charge la politique entraînée de q1_baseline (data/ppo_q1_baseline_s1_*/agent.pt), on collecte
des états de Space Invaders avec cette politique, puis :

(b) Pour chaque état s, on calcule EXACTEMENT la moyenne sur les 4 actions de
        grad log pi(a|s)   pondérée par pi(a|s)
    (somme sur les actions, pas d'échantillonnage). Elle doit valoir 0, donc le terme
    E[ grad log pi(a|s) * b(s) ] aussi, quel que soit b(s).

(c) Sur les mêmes états, on calcule pour chaque pas t l'estimation du gradient
        g_t = grad log pi(a_t|s_t) * R_t              (sans baseline)
        g_t = grad log pi(a_t|s_t) * (R_t - V(s_t))   (avec baseline)
    et on compare leur moyenne et leur variance. V est un ValueCritic du devoir, ajusté sur
    une moitié des données et évalué sur l'autre moitié.

Aucune valeur n'est codée en dur dans les résultats : tout est calculé ici.
Usage : python verif_baseline.py
"""
import glob
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from ppo.agents.ppo_agent import PPOAgent, compute_discounted_returns
from ppo.critics.value_critic import ValueCritic
from ppo.infrastructure.rl_trainer import make_env
from ppo.infrastructure.utils import set_seed

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
N_ENVS, T_COLLECT, T_KEEP = 8, 1200, 800   # on garde les 800 premiers pas : gamma^400 ~ 0,02
N_GRAD = 2000                               # nombre de pas utilisés pour les gradients


def load_agent():
    run = sorted(glob.glob(os.path.join(HERE, "data", "ppo_q1_baseline_s1_*")))[-1]
    cfg = OmegaConf.load(os.path.join(run, "config.yaml"))
    env = make_env(cfg.env.env_name, SEED)
    ob_shape, ac_dim = env.observation_space.shape, int(env.action_space.n)
    agent = PPOAgent(ob_shape, ac_dim, True, cfg.alg)
    state = torch.load(os.path.join(run, "agent.pt"), weights_only=False)
    agent.policy.load_state_dict(state["policy"])
    return agent, cfg, ob_shape, os.path.basename(run)


@torch.no_grad()
def collect(agent, cfg):
    """Rollout de la politique entraînée, récompenses NON normalisées."""
    envs = [make_env(cfg.env.env_name, SEED + i) for i in range(N_ENVS)]
    obs = np.stack([e.reset(seed=SEED + i)[0] for i, e in enumerate(envs)])
    shape = (T_COLLECT, N_ENVS)
    buf_obs = np.zeros(shape + obs.shape[1:], np.float32)
    acts, rews, dones = np.zeros(shape, np.int64), np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for t in range(T_COLLECT):
        a, _ = agent.get_action(obs)
        buf_obs[t], acts[t] = obs, a
        for i, e in enumerate(envs):
            ob, r, term, trunc, _ = e.step(int(a[i]))
            if term or trunc:
                ob, _ = e.reset()
            rews[t, i], dones[t, i], obs[i] = r, float(term or trunc), ob
    # Rendement actualisé avec la fonction du devoir (pas de bootstrap ; on jette la fin).
    returns = compute_discounted_returns(rews, dones, np.zeros(N_ENVS, np.float32), cfg.alg.gamma)
    k = T_KEEP
    return (buf_obs[:k].reshape(-1, *obs.shape[1:]), acts[:k].reshape(-1), returns[:k].reshape(-1))


def fit_critic(cfg, ob_shape, obs, targets):
    net = cfg.alg.network
    critic = ValueCritic(ob_shape, tuple(net.layer_sizes), net.activation,
                         learning_rate=cfg.alg.critic_learning_rate, update_epochs=50,
                         num_minibatches=cfg.alg.critic_num_minibatches)
    o, y = torch.as_tensor(obs), torch.as_tensor(targets)
    with torch.no_grad():
        old = critic(o)
    critic.update(o, y, old)
    return critic


def flat_grad_logp(policy, ob, a):
    policy.zero_grad()
    logp, _ = policy.evaluate(torch.as_tensor(ob[None]), torch.as_tensor([a]))
    logp.sum().backward()
    return torch.cat([p.grad.flatten() for p in policy.parameters()]).clone()


def exact_expected_grad(policy, ob):
    """sum_a pi(a|s) * grad log pi(a|s), calculé exactement sur toutes les actions."""
    policy.zero_grad()
    dist = policy(torch.as_tensor(ob[None]))
    logp_all = torch.log_softmax(dist.logits, -1)[0]
    (logp_all.exp().detach() * logp_all).sum().backward()
    return torch.cat([p.grad.flatten() for p in policy.parameters()]).clone()


def main():
    set_seed(SEED)
    agent, cfg, ob_shape, run = load_agent()
    policy = agent.policy
    print(f"Run chargé : {run}")

    obs, acts, rets = collect(agent, cfg)
    n = len(obs)
    perm = np.random.permutation(n)
    fit_idx, test_idx = perm[: n // 2], perm[n // 2:][:N_GRAD]
    critic = fit_critic(cfg, ob_shape, obs[fit_idx], rets[fit_idx])
    with torch.no_grad():
        v_test = critic(torch.as_tensor(obs[test_idx])).numpy()
    r_test = rets[test_idx]
    ev = 1 - np.var(r_test - v_test) / np.var(r_test)
    print(f"Pas collectés : {n} ; utilisés pour les gradients : {len(test_idx)}")
    print(f"Variance expliquée de V sur les pas de test : {ev:.3f}")

    # ---------- (b) espérance exacte sur les actions ----------
    exact_norms, single_norms = [], []
    for j in test_idx[:200]:
        exact_norms.append(exact_expected_grad(policy, obs[j]).norm().item())
        single_norms.append(flat_grad_logp(policy, obs[j], acts[j]).norm().item())
    print("\n(b) Norme de sum_a pi(a|s) grad log pi(a|s), sur 200 états :")
    print(f"    maximum = {max(exact_norms):.2e}")
    print(f"    à comparer à la norme moyenne d'un seul grad log pi(a|s) : {np.mean(single_norms):.2e}")

    # ---------- (c) moyenne et variance des deux estimateurs ----------
    G = torch.stack([flat_grad_logp(policy, obs[j], acts[j]) for j in test_idx]).numpy()
    g_without = G * r_test[:, None]
    g_with = G * (r_test - v_test)[:, None]
    var_without = g_without.var(0).sum()
    var_with = g_with.var(0).sum()
    mean_without, mean_with = g_without.mean(0), g_with.mean(0)
    diff = np.linalg.norm(mean_with - mean_without)
    # Erreur type de la moyenne du terme retiré, grad log pi * V(s)
    se = np.sqrt((G * v_test[:, None]).var(0).sum() / len(test_idx))
    print("\n(c) Estimateurs du gradient sur les mêmes pas :")
    print(f"    variance totale sans baseline : {var_without:.3e}")
    print(f"    variance totale avec baseline : {var_with:.3e}")
    print(f"    rapport (avec / sans)         : {var_with / var_without:.3f}")
    print(f"    ||moyenne avec - moyenne sans|| = {diff:.3e}  (erreur type attendue : {se:.3e})")


if __name__ == "__main__":
    main()
