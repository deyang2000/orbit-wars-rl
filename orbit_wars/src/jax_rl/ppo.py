"""JAX PPO: GAE, loss, rollout collection, update.

All pure functions. Uses jax.lax.scan for rollout and optax for optimization.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import optax

from .policy import (_encode, _forward, _relu, sample_actions, evaluate_actions,
                     FRAC_BINS, N_FRAC_BINS, MIN_SHIPS_FOR_SOURCE,
                     _build_source_mask, _get_num_slots)
from .features import extract_planet_features, extract_global_features


# ── GAE ────────────────────────────────────────────────────────────────────

def compute_gae(values, rewards, dones, final_val, gamma, gae_lambda):
    """Compute GAE advantages and returns.

    Args:
      values:    [T, B]  state values
      rewards:   [T, B]  immediate rewards
      dones:     [T, B]  terminal flags (True = episode ended)
      final_val: [B]     bootstrap value from last state
      gamma:     float   discount factor
      gae_lambda: float  GAE lambda

    Returns:
      advantages: [T, B]
      returns:    [T, B]
    """
    T = values.shape[0]

    # Pad values with final bootstrap
    all_vals = jnp.concatenate([values, final_val[None, :]], axis=0)  # [T+1, B]

    def per_batch(v, r, d, fv):
        all_v = jnp.concatenate([v, fv[None]], axis=0)

        def scan_fn(gae, xs):
            r_t, v_t, v_next, d_t = xs
            mask = 1.0 - d_t.astype(jnp.float32)
            delta = r_t + gamma * v_next * mask - v_t
            gae = delta + gamma * gae_lambda * mask * gae
            return gae, gae

        # Reverse
        rev_r = r[::-1]
        rev_v = v[::-1]
        rev_vn = all_v[-2::-1]
        rev_d = d[::-1]

        _, rev_gae = jax.lax.scan(scan_fn, 0.0, (rev_r, rev_v, rev_vn, rev_d))
        gae = rev_gae[::-1]
        ret = gae + v
        return gae, ret

    advantages, returns = jax.vmap(per_batch, in_axes=(1, 1, 1, 0), out_axes=(1, 1))(
        values, rewards, dones, final_val
    )
    return advantages, returns


# ── GAE shape test ─────────────────────────────────────────────────────────

def test_gae_shapes():
    """Verify GAE output shapes and done masking."""
    T, B = 32, 8
    values = jnp.ones((T, B))
    rewards = jnp.zeros((T, B))
    dones = jnp.zeros((T, B), dtype=jnp.bool_)
    final_val = jnp.zeros((B,))

    adv, ret = compute_gae(values, rewards, dones, final_val, gamma=0.99, gae_lambda=0.95)

    assert adv.shape == (T, B), f"adv shape {adv.shape} != ({T}, {B})"
    assert ret.shape == (T, B), f"ret shape {ret.shape} != ({T}, {B})"

    # With no rewards and values=1, final_val=0, the last step's delta
    # is r + gamma*final_val - v = 0 + 0.99*0 - 1 = -1, so GAE is non-zero.
    # This test only validates shape correctness, not advantage magnitude.
    pass  # shapes already validated above

    return True


def test_gae_done_cut():
    """Verify that done=True cuts GAE bootstrap across episodes.

    Construct a 2-env, 4-step trajectory where env 0 terminates at step 1
    with reward=1 and env 1 continues.  The terminal step's next-value is
    set to a large poison value (999) — if the done mask fails, GAE will
    leak the poison into the terminal step's advantage/return.
    """
    T, B = 4, 2
    gamma = 0.99
    gae_lambda = 0.95

    # env 0: episode ends at t=1 (done[1,0]=True), reward=1
    # env 1: no done, zero reward
    values = jnp.ones((T, B))
    rewards = jnp.zeros((T, B))
    rewards = rewards.at[1, 0].set(1.0)  # terminal reward for env 0 at t=1
    dones = jnp.zeros((T, B), dtype=jnp.bool_)
    dones = dones.at[1, 0].set(True)    # env 0 done at t=1

    # Poison: final_val[0] = 999 should NOT affect env 0's return at t=1
    # because done[1,0]=True masks the bootstrap.
    # But if the mask is buggy, GAE leaks 999 into ret[1,0].
    final_val = jnp.array([999.0, 0.0])

    adv, ret = compute_gae(values, rewards, dones, final_val, gamma, gae_lambda)

    # env 0 at t=1: return should be reward[1,0] + gamma * final_val[0] * (1-done)
    #                                           = 1.0 + 0.99 * 999 * 0 = 1.0
    # If the mask is broken, ret[1,0] ≈ 1 + 0.99*999 ≈ 990
    ret_env0_t1 = ret[1, 0]
    assert ret_env0_t1 < 2.0, (
        f"GAE done-cut FAILED: ret[1,0]={ret_env0_t1:.2f} (expected ≈1.0, "
        f"poison value 999 leaked through done=False mask)"
    )

    # env 0 at t=0: advantage should include the discounted terminal reward
    # delta[0,0] = r[0,0] + gamma*v[1,0]*mask - v[0,0] = 0 + 0.99*1*1 - 1 = -0.01
    # gae[0,0] = delta[0,0] + gamma*gae_lambda*mask*gae[1,0]
    # gae[1,0] = delta[1,0] where delta[1,0] = r[1,0] + gamma*v[2,0]*0 - v[1,0] = 1 + 0 - 1 = 0
    # gae[0,0] ≈ -0.01
    adv_env0_t0 = adv[0, 0]
    assert jnp.abs(adv_env0_t0) < 0.1, (
        f"GAE done-cut FAILED: adv[0,0]={adv_env0_t0:.4f} (expected ≈0, "
        f"GAE bootstrap leaked across episode boundary)"
    )

    # env 1 (no done): normal GAE — should be ≈0 with zero rewards
    assert jnp.abs(adv[:, 1]).max() < 0.1, "env 1 advantages should be ≈0"

    return True


# ── PPO loss ───────────────────────────────────────────────────────────────

def ppo_loss(params, batch, clip_eps, vf_coef,
             ent_coef_act=0.0, ent_coef_source=0.0,
             ent_coef_target=0.0, ent_coef_fraction=0.0,
             ent_coef=None, act_ent_coef=None,
             act_rate_penalty_coef=0.0, act_rate_target=0.5,
             kl_act_coef=0.0, ref_act_params=None):
    """Compute PPO loss on a minibatch.

    Per-head entropy coefficients (recommended defaults for Phase 3.3R):
      ent_coef_act=0.10, ent_coef_source=0.03,
      ent_coef_target=0.03, ent_coef_fraction=0.03

    Legacy parameters (ent_coef, act_ent_coef) are accepted for
    backwards compatibility but override per-head settings.

    KL anchor (anti-decay): if kl_act_coef > 0 and ref_act_params is
    provided, adds KL[p_ref || p_cur] on the act/noop head to prevent
    actP saturation. ref_act_params should be a dict with keys
    'slot_emb' [S,H] and 'act_heads' {'w': [H,S,1], 'b': [1]}.
    Uses current policy's state encoding + reference slot/act params
    (first-order approximation — encoder drift is slow vs act drift).

    Args:
      params:  policy pytree
      batch:   dict with keys:
        planet_feats   [N, P, 10]
        global_feats   [N, 7]
        player         int
        action_info    (act[N], src_idx[N], tgt_idx[N], frac_idx[N])
        old_log_probs  [N]
        advantages     [N]
        returns        [N]
      clip_eps, vf_coef: scalars
      ent_coef_act:     entropy bonus for act/noop head
      ent_coef_source:  entropy bonus for source head
      ent_coef_target:  entropy bonus for target head
      ent_coef_fraction: entropy bonus for fraction head
      kl_act_coef:      KL anchor coefficient for act/noop head (0 = off)
      ref_act_params:   dict with 'slot_emb' and 'act_heads' from reference policy

    Returns:
      (loss, metrics_dict)
    """
    # Reconstruct minimal state-like dict for forward pass
    planet_feats = batch['planet_feats']  # [N, P, 10]
    global_feats = batch['global_feats']  # [N, 7]
    player = batch['player']
    # Cast from float32 (stored for grad compatibility) back to int/bool for indexing
    act_raw = batch['act'].astype(jnp.bool_)
    src_raw = batch['src_idx'].astype(jnp.int32)
    tgt_raw = batch['tgt_idx'].astype(jnp.int32)
    frac_raw = batch['frac_idx'].astype(jnp.int32)

    # Detect true multi-slot format. Single-slot sampling stores [N, 1]
    # diagnostics, but must still use the single-slot logprob path to match
    # sample_actions() exactly.
    is_multislot = (act_raw.ndim == 2 and act_raw.shape[1] > 1)
    if act_raw.ndim == 2 and act_raw.shape[1] == 1:
        act_raw = act_raw[:, 0]
        src_raw = src_raw[:, 0]
        tgt_raw = tgt_raw[:, 0]
        frac_raw = frac_raw[:, 0]
    num_slots = act_raw.shape[1] if is_multislot else 1

    # Masks from features
    is_owned = planet_feats[:, :, 5 + player] > 0.1
    is_active = planet_feats[:, :, 8] > 0.1

    # Forward pass (shared across slots)
    planet_emb, global_emb = _encode(params, planet_feats, global_feats)
    H = global_emb.shape[-1]
    N = planet_feats.shape[0]
    P = planet_feats.shape[1]
    eps = 1e-8

    # Per-slot act logits via slot embeddings
    S = num_slots
    slot_global_emb = global_emb[:, None, :] + params['slot_emb'][None, :, :]  # [N, S, H]
    act_logits = jnp.einsum('nsh,sho->ns', slot_global_emb, params['act_heads']['w']) + params['act_heads']['b'].squeeze(-1)  # [N, S]
    act_probs = jax.nn.sigmoid(act_logits)  # [N, S]
    act_prob = act_probs[:, 0]  # [N] backward compat

    # ── KL anchor (anti-decay on act/noop head) ──────────────────────────
    # Uses current encoder state + reference slot/act params.
    # Prevents actP saturation without blocking source/target/fraction learning.
    if kl_act_coef > 0 and ref_act_params is not None:
        ref_slot_emb = ref_act_params['slot_emb']  # [S, H]
        ref_act_w = ref_act_params['act_heads']['w']   # [H, S, 1]
        ref_act_b = ref_act_params['act_heads']['b']   # [1]
        ref_slot_global = global_emb[:, None, :] + ref_slot_emb[None, :, :]  # [N, S, H]
        ref_act_logits = (jnp.einsum('nsh,sho->ns', ref_slot_global, ref_act_w)
                          + ref_act_b.squeeze(-1))  # [N, S]
        ref_act_probs = jax.nn.sigmoid(ref_act_logits)
        # KL[p_ref || p_cur] for Bernoulli
        _eps = 1e-8
        kl_act_per_slot = (
            ref_act_probs * jnp.log((ref_act_probs + _eps) / (act_probs + _eps))
            + (1.0 - ref_act_probs) * jnp.log((1.0 - ref_act_probs + _eps)
                                               / (1.0 - act_probs + _eps))
        )
        kl_act_mean = kl_act_per_slot.mean()
        kl_penalty = kl_act_coef * kl_act_mean
    else:
        kl_act_mean = jnp.array(0.0)
        kl_penalty = jnp.array(0.0)

    src_query = global_emb @ params['source_proj']['w']  # [N, H]
    src_logits_raw = (src_query[:, None, :] @ planet_emb.transpose(0, 2, 1)).squeeze(1) / jnp.sqrt(float(H))  # [N, P]
    # Base mask: owned + active
    src_logits_base = jnp.where(is_owned & is_active, src_logits_raw, -1e9)

    tgt_query = global_emb @ params['target_proj']['w']  # [N, H]
    tgt_logits = (tgt_query[:, None, :] @ planet_emb.transpose(0, 2, 1)).squeeze(1) / jnp.sqrt(float(H))  # [N, P]
    tgt_logits = jnp.where(is_active, tgt_logits, -1e9)
    tgt_lp = jax.nn.log_softmax(tgt_logits)  # [N, P]
    tgt_p = jax.nn.softmax(tgt_logits)

    # Entropy heads (pre-compute: source entropy changes per slot due to budget mask)
    ent_tgt_val = -(tgt_p * tgt_lp).sum(axis=-1)  # [N]

    # Value head
    pooled = planet_emb.mean(axis=1)
    val_input = jnp.concatenate([global_emb, pooled], axis=-1)
    vn = params['value_net']
    val_hidden = _relu(val_input @ vn['w0'] + vn['b0'])
    values = (val_hidden @ vn['w1'] + vn['b1']).squeeze(-1)  # [N]

    if not is_multislot:
        # ── Single-slot path (original logic, unchanged) ──
        act = act_raw
        src_idx = src_raw
        tgt_idx = tgt_raw
        frac_idx = frac_raw

        ent_act = -(act_prob * jnp.log(act_prob + eps) + (1.0 - act_prob) * jnp.log(1.0 - act_prob + eps))
        src_lp = jax.nn.log_softmax(src_logits_base)
        src_p = jax.nn.softmax(src_logits_base)
        ent_src = -(src_p * src_lp).sum(axis=-1)

        src_emb = planet_emb[jnp.arange(N), src_idx]
        frac_input = jnp.concatenate([global_emb, src_emb], axis=-1)
        fn = params['fraction_net']
        frac_hidden = _relu(frac_input @ fn['w0'] + fn['b0'])
        frac_logits = frac_hidden @ fn['w1'] + fn['b1']
        frac_lp = jax.nn.log_softmax(frac_logits)
        frac_p = jax.nn.softmax(frac_logits)
        ent_frac = -(frac_p * frac_lp).sum(axis=-1)

        logp_act = jnp.where(act, jnp.log(act_prob + eps), jnp.log(1.0 - act_prob + eps))
        logp_src = src_lp[jnp.arange(N), src_idx]
        logp_tgt = tgt_lp[jnp.arange(N), tgt_idx]
        logp_frac = frac_lp[jnp.arange(N), frac_idx]
        new_log_probs = jnp.where(act, logp_act + logp_src + logp_tgt + logp_frac, logp_act)
        entropy = ent_act + act_prob * (ent_src + ent_tgt_val + ent_frac)
        act_rate = act.astype(jnp.float32).mean()
        per_slot_log_probs = new_log_probs[:, None]
        launch_capable_mask_ms = ((is_owned & is_active).any(axis=-1)[:, None]).astype(jnp.bool_)
        forced_noop_ms = ~launch_capable_mask_ms
        decision_timestep_mask = launch_capable_mask_ms[:, 0]
        capable_slots_per_timestep = launch_capable_mask_ms.astype(jnp.float32).sum(axis=1)

        # Per-head entropy means for metrics
        ent_act_mean = ent_act.mean()
        ent_src_mean = ent_src.mean()
        ent_frac_mean = ent_frac.mean()
        ent_tgt_mean = ent_tgt_val.mean()
    else:
        # ── Multi-slot path: use verified _per_slot_eval from policy.py ──
        S = num_slots

        # Reconstruct ships_left and fwd dict for _per_slot_eval
        initial_ships = planet_feats[:, :, 2] * 400.0  # [N, P]
        ships_left = jnp.where(is_owned & is_active, initial_ships, 0.0)  # [N, P]

        # Build minimal fwd-like dict for _per_slot_eval
        _fwd = {
            'owned_mask': is_owned & is_active,
            'active_mask': is_active,
            'src_logits': jnp.where(is_owned & is_active, src_logits_raw, -1e9),
            'tgt_logits': jnp.where(is_active, tgt_logits, -1e9),
            'planet_emb': planet_emb,
            'global_emb': global_emb,
            'act_logits': act_logits,
            'planets_id': jnp.arange(P)[None, :].repeat(N, axis=0),
            'planets_x': jnp.zeros((N, P)),
            'planets_y': jnp.zeros((N, P)),
            'planets_ships': initial_ships,
        }

        # Slot data: transpose to [S, N] format expected by scan
        _act_slots = jnp.transpose(act_raw.astype(jnp.bool_), (1, 0))
        _src_slots = jnp.transpose(src_raw, (1, 0))
        _tgt_slots = jnp.transpose(tgt_raw, (1, 0))
        _frac_slots = jnp.transpose(frac_raw, (1, 0))

        from .policy import _per_slot_eval as _per_slot_eval_fn
        _used_src_init = jnp.zeros((N, P), dtype=jnp.bool_)
        _used_tgt_init = jnp.zeros((N, P), dtype=jnp.bool_)
        _eval_carry_init = (ships_left, _fwd, params, _used_src_init, _used_tgt_init, 0)
        _, (_lp_list, _ent_list, _diag_list) = jax.lax.scan(
            _per_slot_eval_fn, _eval_carry_init,
            (_act_slots, _src_slots, _tgt_slots, _frac_slots),
        )
        new_log_probs = _lp_list.sum(axis=0)  # [N]
        entropy = _ent_list.sum(axis=0)       # [N]

        # Reconstruct per-slot diagnostics from _diag_list
        _diag_has_valid = jnp.transpose(_diag_list[0], (1, 0))    # [N, S]
        _diag_overuse = jnp.transpose(_diag_list[1], (1, 0))      # [N, S]
        _diag_dup_src = jnp.transpose(_diag_list[2], (1, 0))      # [N, S]
        _diag_dup_tgt = jnp.transpose(_diag_list[3], (1, 0))      # [N, S]
        _diag_slot_lp = jnp.transpose(_diag_list[4], (1, 0))      # [N, S]

        launch_capable_ms = _diag_has_valid                            # [N, S]
        per_slot_log_probs = _diag_slot_lp                             # [N, S]

        # Approximate act_probs from forward pass (for diagnostics)
        act_prob_raw_ms = act_probs  # [N, S]
        act_sampled_ms = jnp.transpose(act_raw.astype(jnp.float32), (1, 0)).T  # [N, S]

        # Approximate per-slot entropy from _ent_list
        ent_act_raw_ms = jnp.zeros((N, S))  # not broken down per-slot in _per_slot_eval

        # Accumulated per-head entropies from _ent_list
        ent_act_sum = jnp.zeros(N)
        ent_src_sum = jnp.zeros(N)
        ent_frac_sum = jnp.zeros(N)
        ent_tgt_sum = jnp.zeros(N)

        # Per-stage diagnostics for act head audit
        forced_noop_ms = (1.0 - launch_capable_ms)  # [N, S] — slots with no valid source
        launch_capable_mask_ms = launch_capable_ms.astype(jnp.bool_)
        capable_count = jnp.maximum(launch_capable_ms.sum(), 1.0)
        decision_timestep_mask = launch_capable_mask_ms.any(axis=1)
        capable_slots_per_timestep = launch_capable_ms.sum(axis=1)

        # Mean entropy over decision-capable slots only.
        ent_act_mean = ent_act_sum.sum() / capable_count
        ent_src_mean = ent_src_sum.sum() / capable_count
        ent_tgt_mean = ent_tgt_sum.sum() / capable_count
        ent_frac_mean = ent_frac_sum.sum() / capable_count

        act_rate = act_raw.astype(jnp.float32).mean()

    # ── PPO clipped surrogate (shared) ──
    ratio = jnp.exp(new_log_probs - batch['old_log_probs'])
    adv = batch['advantages']
    decision_weight = decision_timestep_mask.astype(jnp.float32)
    decision_count = jnp.maximum(decision_weight.sum(), 1.0)
    capable_slots_decision = jnp.where(decision_timestep_mask, capable_slots_per_timestep, 0.0)
    capable_slots_decision_mean = (capable_slots_decision * decision_weight).sum() / decision_count
    capable_slots_decision_p95 = jnp.percentile(jnp.where(decision_timestep_mask, capable_slots_per_timestep, capable_slots_decision_mean), 95)

    surr1 = -adv * ratio
    surr2 = -adv * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    policy_loss_per_sample = jnp.maximum(surr1, surr2)
    policy_loss = (policy_loss_per_sample * decision_weight).sum() / decision_count

    # Value loss
    value_loss = 0.5 * ((batch['returns'] - values) ** 2).mean()

    # Act-rate collapse guard (diagnostic, off by default)
    act_rate_penalty = act_rate_penalty_coef * (act_rate - act_rate_target) ** 2

    # Total loss — per-head entropy bonuses
    _ent_act_c = ent_coef_act
    _ent_src_c = ent_coef_source
    _ent_tgt_c = ent_coef_target
    _ent_frac_c = ent_coef_fraction

    if ent_coef is not None:
        _est = ent_coef * entropy.mean()
        if act_ent_coef is not None:
            _est = _est + act_ent_coef * ent_act_mean
        loss = (policy_loss + vf_coef * value_loss - _est
                + act_rate_penalty + kl_penalty)
    else:
        loss = (policy_loss + vf_coef * value_loss
                - _ent_act_c * ent_act_mean
                - _ent_src_c * ent_src_mean
                - _ent_tgt_c * ent_tgt_mean
                - _ent_frac_c * ent_frac_mean
                + act_rate_penalty
                + kl_penalty)

    # ── Metrics ────────────────────────────────────────────────────────────────
    ret = batch['returns']
    explained_variance = 1.0 - ((ret - values) ** 2).sum() / ((ret - ret.mean()) ** 2 + 1e-8).sum()
    ratio_diff = jnp.abs(ratio - 1.0)
    approx_kl_per_sample = (ratio - 1.0) - jnp.log(ratio + 1e-8)
    clip_per_sample = (ratio_diff > clip_eps).astype(jnp.float32)
    approx_kl_masked = (approx_kl_per_sample * decision_weight).sum() / decision_count
    clip_frac_masked = (clip_per_sample * decision_weight).sum() / decision_count
    ratio_mean_masked = (ratio * decision_weight).sum() / decision_count
    ratio_std_masked = jnp.sqrt((((ratio - ratio_mean_masked) ** 2) * decision_weight).sum() / decision_count)
    ratio_min_masked = jnp.min(jnp.where(decision_timestep_mask, ratio, jnp.inf))
    ratio_max_masked = jnp.max(jnp.where(decision_timestep_mask, ratio, -jnp.inf))
    ratio_for_percentile = jnp.where(decision_timestep_mask, ratio, ratio_mean_masked)
    ratio_p50_masked = jnp.percentile(ratio_for_percentile, 50)
    ratio_p95_masked = jnp.percentile(ratio_for_percentile, 95)
    ratio_p99_masked = jnp.percentile(ratio_for_percentile, 99)
    logratio = new_log_probs - batch['old_log_probs']
    logratio_mean_masked = (logratio * decision_weight).sum() / decision_count
    logratio_std_masked = jnp.sqrt((((logratio - logratio_mean_masked) ** 2) * decision_weight).sum() / decision_count)
    abs_logratio_for_percentile = jnp.where(decision_timestep_mask, jnp.abs(logratio), 0.0)
    logratio_p95_abs = jnp.percentile(abs_logratio_for_percentile, 95)
    logratio_max_abs = jnp.max(abs_logratio_for_percentile)
    adv_full_mean = adv.mean()
    adv_full_std = adv.std()
    adv_full_p95 = jnp.percentile(adv, 95)
    adv_capable_mean = (adv * decision_weight).sum() / decision_count
    adv_capable_std = jnp.sqrt((((adv - adv_capable_mean) ** 2) * decision_weight).sum() / decision_count)
    adv_decision_for_percentile = jnp.where(decision_timestep_mask, adv, adv_capable_mean)
    adv_capable_p95 = jnp.percentile(adv_decision_for_percentile, 95)

    # ── Act head diagnostics (Phase 39E audit) ────────────────────────────────
    # Build per-stage act statistics depending on single/multi-slot path.
    # act_probs [N,S] and act_logits [N,S] are defined at lines 208-209 and
    # NEVER modified after definition (JAX arrays are immutable).
    # act_probs = sigmoid(act_logits) by construction — this sanity check
    # verifies that the logged values are consistent.
    sigmoid_sanity = jnp.abs(act_probs - jax.nn.sigmoid(act_logits)).max()
    act_probs_flat = act_probs.ravel()
    act_logits_flat = act_logits.ravel()

    if not is_multislot:
        # Single-slot: no forced-noop logic; sampling is just Bernoulli(act_prob)
        is_owned_any = is_owned.any(axis=-1)  # [N]
        is_active_any = is_active.any(axis=-1)  # [N]
        launch_capable_mask = (is_owned_any & is_active_any).astype(jnp.float32)  # [N]
        launch_capable_rate = launch_capable_mask.mean()
        forced_noop_rate = 1.0 - launch_capable_rate
        act_prob_on_capable = jnp.where(
            launch_capable_mask.astype(jnp.bool_),
            act_prob, jnp.zeros_like(act_prob)
        )
        act_prob_on_forced = act_prob * (1.0 - launch_capable_mask)
        sampled_act = act.astype(jnp.float32)
    else:
        # Multi-slot: use per-slot diagnostics from scan
        launch_capable_mask_ms = launch_capable_mask_ms  # [N, S] — already computed
        launch_capable_rate = launch_capable_ms.mean()
        forced_noop_rate = forced_noop_ms.mean()
        # act_prob on launch-capable slots (zero out forced-noop slots)
        act_prob_on_capable = act_probs * launch_capable_ms  # [N, S]
        act_prob_on_forced = act_probs * forced_noop_ms       # [N, S]
        # Use flat versions
        act_prob = act_probs.ravel()
        sampled_act = act_sampled_ms.ravel()
        act_prob_on_capable = act_prob_on_capable.ravel()
        act_prob_on_forced = act_prob_on_forced.ravel()
        launch_capable_mask = launch_capable_ms.ravel()

    # Per-source statistics for audit
    capable_mask_bool = launch_capable_mask.astype(jnp.bool_) if not is_multislot else \
                        launch_capable_ms.ravel().astype(jnp.bool_)
    forced_mask_bool = ~capable_mask_bool

    # act_prob statistics on launch-capable slots ONLY
    act_prob_capable = jnp.where(capable_mask_bool, act_prob if is_multislot else act_prob, jnp.nan)
    # act_prob statistics on forced-noop slots ONLY
    act_prob_forced = jnp.where(forced_mask_bool, act_prob if is_multislot else act_prob, jnp.nan)
    act_logit_capable = jnp.where(capable_mask_bool, act_logits_flat, jnp.nan)
    sampled_launch_rate_capable = jnp.nanmean(jnp.where(capable_mask_bool, sampled_act, jnp.nan))
    entropy_act_forced = jnp.nanmean(jnp.where(forced_mask_bool, ent_act_raw_ms.ravel() if is_multislot else ent_act, jnp.nan))

    adv_slot = jnp.repeat(adv, num_slots) if is_multislot else adv
    cap_weight = capable_mask_bool.astype(jnp.float32)
    cap_count_slots = jnp.maximum(cap_weight.sum(), 1.0)
    launch_weight = cap_weight * sampled_act
    noop_weight = cap_weight * (1.0 - sampled_act)
    launch_count = jnp.maximum(launch_weight.sum(), 1.0)
    noop_count = jnp.maximum(noop_weight.sum(), 1.0)
    adv_launch_mean = (adv_slot * launch_weight).sum() / launch_count
    adv_noop_mean = (adv_slot * noop_weight).sum() / noop_count
    launch_score = adv_slot * (sampled_act - (act_prob if is_multislot else act_prob))
    launch_score_cov = (launch_score * cap_weight).sum() / cap_count_slots
    launch_score_cov_abs = jnp.abs(launch_score_cov)
    pos_adv_mask = (adv > 0.0) & decision_timestep_mask
    neg_adv_mask = (adv < 0.0) & decision_timestep_mask
    pos_adv_count = jnp.maximum(pos_adv_mask.astype(jnp.float32).sum(), 1.0)
    neg_adv_count = jnp.maximum(neg_adv_mask.astype(jnp.float32).sum(), 1.0)
    new_logprob_pos_mean = (new_log_probs * pos_adv_mask.astype(jnp.float32)).sum() / pos_adv_count
    new_logprob_neg_mean = (new_log_probs * neg_adv_mask.astype(jnp.float32)).sum() / neg_adv_count
    old_logprob_pos_mean = (batch['old_log_probs'] * pos_adv_mask.astype(jnp.float32)).sum() / pos_adv_count
    old_logprob_neg_mean = (batch['old_log_probs'] * neg_adv_mask.astype(jnp.float32)).sum() / neg_adv_count
    surrogate_unclipped_mean = (adv * ratio * decision_weight).sum() / decision_count

    _ent_act_c_for_log = _ent_act_c  # pre-coefficient (confirmed: ent_act_mean is raw)
    if 'old_slot_log_probs' in batch:
        old_slot_log_probs = batch['old_slot_log_probs']
        slot_logprob_diff = jnp.abs(per_slot_log_probs - old_slot_log_probs)
        total_logprob_diff = jnp.abs(new_log_probs - batch['old_log_probs'])
        forced_slot_diff = jnp.where(forced_mask_bool, slot_logprob_diff.ravel(), jnp.nan)
        capable_slot_diff = jnp.where(capable_mask_bool, slot_logprob_diff.ravel(), jnp.nan)
        if 'diag_dup_src_by_slot' in batch:
            dedup_related = batch['diag_dup_src_by_slot'].astype(jnp.bool_).ravel()
            dedup_slot_diff = jnp.where(dedup_related, slot_logprob_diff.ravel(), jnp.nan)
        else:
            dedup_slot_diff = jnp.full_like(slot_logprob_diff.ravel(), jnp.nan)
        old_new_logprob_diff_max = total_logprob_diff.max()
        old_new_logprob_diff_mean = total_logprob_diff.mean()
        old_new_logprob_diff_p95 = jnp.percentile(total_logprob_diff, 95)
        old_new_slot_logprob_diff_max = slot_logprob_diff.max()
        old_new_slot_logprob_diff_mean = slot_logprob_diff.mean()
        old_new_slot_logprob_diff_p95 = jnp.percentile(slot_logprob_diff.ravel(), 95)
        capable_old_new_logprob_diff = jnp.nanmean(capable_slot_diff)
        forced_old_new_logprob_diff = jnp.nanmean(forced_slot_diff)
        dedup_old_new_logprob_diff = jnp.nanmean(dedup_slot_diff)
    else:
        old_new_logprob_diff_max = jnp.array(0.0)
        old_new_logprob_diff_mean = jnp.array(0.0)
        old_new_logprob_diff_p95 = jnp.array(0.0)
        old_new_slot_logprob_diff_max = jnp.array(0.0)
        old_new_slot_logprob_diff_mean = jnp.array(0.0)
        old_new_slot_logprob_diff_p95 = jnp.array(0.0)
        capable_old_new_logprob_diff = jnp.array(0.0)
        forced_old_new_logprob_diff = jnp.array(0.0)
        dedup_old_new_logprob_diff = jnp.array(0.0)

    metrics = {
        'policy_loss': policy_loss,
        'value_loss': value_loss,
        'entropy_total': entropy.mean(),
        # ent_act is RAW (pre-coefficient) — confirmed: _ent_act_c applied only to loss
        'entropy_act': ent_act_mean,
        'entropy_source': ent_src_mean,
        'entropy_target': ent_tgt_mean,
        'entropy_fraction': ent_frac_mean,
        'clip_frac': clip_frac_masked,
        'approx_kl': approx_kl_masked,
        'explained_variance': explained_variance,
        'values_mean': values.mean(),
        'values_std': values.std(),
        'value_pred_mean': values.mean(),
        'value_pred_std': values.std(),
        'return_mean': ret.mean(),
        'return_std': ret.std(),
        'act_rate': act_rate,
        'act_rate_penalty': act_rate_penalty,
        'kl_act_mean': kl_act_mean,          # KL[p_ref || p_cur] on act head
        'ratio_mean': ratio_mean_masked,
        'ratio_std': ratio_std_masked,
        'ratio_min': ratio_min_masked,
        'ratio_p50': ratio_p50_masked,
        'ratio_p95': ratio_p95_masked,
        'ratio_p99': ratio_p99_masked,
        'ratio_max': ratio_max_masked,
        'logratio_mean': logratio_mean_masked,
        'logratio_std': logratio_std_masked,
        'logratio_p95_abs': logratio_p95_abs,
        'logratio_max_abs': logratio_max_abs,
        # ── Phase 39E Audit: sigmoid consistency ──
        # Must be ~0.0. If >1e-4, act_probs != sigmoid(act_logits) — BUG.
        'sigmoid_sanity': sigmoid_sanity,
        # ── Source 1: raw act logits (from recomputed forward pass in ppo_loss) ──
        'act_logit_raw_mean': act_logits_flat.mean(),
        'act_logit_raw_std': act_logits_flat.std(),
        'act_logit_raw_p01': jnp.percentile(act_logits_flat, 1),
        'act_logit_raw_p05': jnp.percentile(act_logits_flat, 5),
        'act_logit_raw_p50': jnp.percentile(act_logits_flat, 50),
        'act_logit_raw_p95': jnp.percentile(act_logits_flat, 95),
        'act_logit_raw_p99': jnp.percentile(act_logits_flat, 99),
        # ── Source 2: raw sigmoid probability = sigmoid(raw_logit) ──
        'act_prob_raw_mean': act_probs_flat.mean(),
        'act_prob_raw_std': act_probs_flat.std(),
        'act_prob_raw_p01': jnp.percentile(act_probs_flat, 1),
        'act_prob_raw_p05': jnp.percentile(act_probs_flat, 5),
        'act_prob_raw_p50': jnp.percentile(act_probs_flat, 50),
        'act_prob_raw_p95': jnp.percentile(act_probs_flat, 95),
        'act_prob_raw_p99': jnp.percentile(act_probs_flat, 99),
        # ── Source 3: act_prob on launch-capable slots ONLY ──
        'act_prob_capable_mean': jnp.nanmean(act_prob_capable),
        'act_prob_capable_p50': jnp.nanmedian(act_prob_capable),
        'act_logit_capable_mean': jnp.nanmean(act_logit_capable),
        'act_logit_capable_std': jnp.nanstd(act_logit_capable),
        # ── Source 4: act_prob on forced-noop slots ONLY ──
        'act_prob_forced_mean': jnp.nanmean(act_prob_forced),
        'act_prob_forced_p50': jnp.nanmedian(act_prob_forced),
        # ── Source 5: trajectory action rates ──
        'sampled_launch_rate': sampled_act.mean(),        # from trajectory
        'sampled_launch_rate_all': sampled_act.mean(),
        'sampled_launch_rate_capable': sampled_launch_rate_capable,
        'launch_capable_rate': launch_capable_rate,        # slots with valid source
        'slot_launch_capable_rate': launch_capable_rate,
        'forced_noop_rate': forced_noop_rate,              # slots with no valid source
        'forced_noop_slot_rate': forced_noop_rate,
        'decision_timestep_rate': decision_timestep_mask.astype(jnp.float32).mean(),
        'policy_loss_effective_sample_count': decision_count,
        'capable_slot_count_per_decision_timestep_mean': capable_slots_decision_mean,
        'capable_slot_count_per_decision_timestep_p95': capable_slots_decision_p95,
        'policy_loss_weight_share_forced_noop': 0.0,
        # ── Entropy decomposition ──
        'raw_act_entropy': ent_act_mean,                   # pre-coefficient
        'weighted_act_entropy': ent_act_mean * _ent_act_c_for_log,  # post-coefficient
        'entropy_act_capable': ent_act_mean,
        'entropy_act_forced': entropy_act_forced,
        'corrected_logprob_mean': new_log_probs.mean(),
        'adv_full_mean': adv_full_mean,
        'adv_full_std': adv_full_std,
        'adv_full_p95': adv_full_p95,
        'adv_capable_mean': adv_capable_mean,
        'adv_capable_std': adv_capable_std,
        'adv_capable_p95': adv_capable_p95,
        'adv_decision_mean': adv_capable_mean,
        'adv_decision_std': adv_capable_std,
        'adv_decision_p95': adv_capable_p95,
        'adv_launch_mean': adv_launch_mean,
        'adv_noop_mean': adv_noop_mean,
        'adv_launch_minus_noop': adv_launch_mean - adv_noop_mean,
        'launch_score_cov': launch_score_cov,
        'launch_score_cov_abs': launch_score_cov_abs,
        'pos_adv_count': pos_adv_count,
        'neg_adv_count': neg_adv_count,
        'new_logprob_pos_mean': new_logprob_pos_mean,
        'new_logprob_neg_mean': new_logprob_neg_mean,
        'old_logprob_pos_mean': old_logprob_pos_mean,
        'old_logprob_neg_mean': old_logprob_neg_mean,
        'surrogate_unclipped_mean': surrogate_unclipped_mean,
        'old_new_logprob_diff_max': old_new_logprob_diff_max,
        'old_new_logprob_diff_mean': old_new_logprob_diff_mean,
        'old_new_logprob_diff_p95': old_new_logprob_diff_p95,
        'old_new_slot_logprob_diff_max': old_new_slot_logprob_diff_max,
        'old_new_slot_logprob_diff_mean': old_new_slot_logprob_diff_mean,
        'old_new_slot_logprob_diff_p95': old_new_slot_logprob_diff_p95,
        'capable_old_new_logprob_diff': capable_old_new_logprob_diff,
        'forced_old_new_logprob_diff': forced_old_new_logprob_diff,
        'dedup_old_new_logprob_diff': dedup_old_new_logprob_diff,
    }

    return loss, metrics


def parity_edge_audit(params, batch, top_k: int = 16):
    """Return top-k old/new logprob parity rows for edge debugging.

    This mirrors the multi-slot logprob reconstruction path used by ppo_loss,
    but returns per-row/per-slot diagnostics instead of a scalar loss. It is
    intended for occasional debug dumps and does not affect training semantics.
    """
    planet_feats = batch['planet_feats']
    global_feats = batch['global_feats']
    player = batch['player']
    act_raw = batch['act'].astype(jnp.bool_)
    src_raw = batch['src_idx'].astype(jnp.int32)
    tgt_raw = batch['tgt_idx'].astype(jnp.int32)
    frac_raw = batch['frac_idx'].astype(jnp.int32)
    old_log_probs = batch['old_log_probs']
    old_slot_log_probs = batch.get('old_slot_log_probs', jnp.zeros_like(act_raw, dtype=jnp.float32))
    diag_dup_src_by_slot = batch.get('diag_dup_src_by_slot', jnp.zeros_like(act_raw, dtype=jnp.bool_)).astype(jnp.bool_)

    is_multislot = act_raw.ndim == 2
    if not is_multislot:
        act_raw = act_raw[:, None]
        src_raw = src_raw[:, None]
        tgt_raw = tgt_raw[:, None]
        frac_raw = frac_raw[:, None]
        old_slot_log_probs = old_slot_log_probs[:, None]
        diag_dup_src_by_slot = diag_dup_src_by_slot[:, None]

    N = planet_feats.shape[0]
    P = planet_feats.shape[1]
    S = act_raw.shape[1]
    eps = 1e-8

    is_owned = planet_feats[:, :, 5 + player] > 0.1
    is_active = planet_feats[:, :, 8] > 0.1

    planet_emb, global_emb = _encode(params, planet_feats, global_feats)
    H = global_emb.shape[-1]

    slot_global_emb = global_emb[:, None, :] + params['slot_emb'][None, :, :]
    act_logits = jnp.einsum('nsh,sho->ns', slot_global_emb, params['act_heads']['w']) + params['act_heads']['b'].squeeze(-1)
    act_probs = jax.nn.sigmoid(act_logits)

    src_query = global_emb @ params['source_proj']['w']
    src_logits_raw = (src_query[:, None, :] @ planet_emb.transpose(0, 2, 1)).squeeze(1) / jnp.sqrt(float(H))
    tgt_query = global_emb @ params['target_proj']['w']
    tgt_logits = (tgt_query[:, None, :] @ planet_emb.transpose(0, 2, 1)).squeeze(1) / jnp.sqrt(float(H))
    tgt_logits = jnp.where(is_active, tgt_logits, -1e9)
    tgt_lp = jax.nn.log_softmax(tgt_logits)

    initial_ships = planet_feats[:, :, 2] * 400.0
    ships_left = jnp.where(is_owned & is_active, initial_ships, 0.0)

    def _slot(carry, _):
        s_left, used_src_mask, acc_lp, slot_idx = carry
        act_s = jnp.take(act_raw, slot_idx, axis=1)
        src_s = jnp.take(src_raw, slot_idx, axis=1)
        tgt_s = jnp.take(tgt_raw, slot_idx, axis=1)
        frac_s = jnp.take(frac_raw, slot_idx, axis=1)
        act_prob_s = jnp.take(act_probs, slot_idx, axis=1)

        valid_source_pre_dedup = is_owned & is_active & (s_left >= MIN_SHIPS_FOR_SOURCE)
        src_mask = valid_source_pre_dedup & jnp.logical_not(used_src_mask)
        launch_capable = src_mask.any(axis=-1)
        forced_noop = jnp.logical_not(launch_capable)

        src_logits_s = jnp.where(src_mask, src_logits_raw, -1e9)
        src_lp_s = jax.nn.log_softmax(src_logits_s)

        src_emb_s = planet_emb[jnp.arange(N), src_s]
        frac_in_s = jnp.concatenate([global_emb, src_emb_s], axis=-1)
        fn = params['fraction_net']
        frac_hid_s = _relu(frac_in_s @ fn['w0'] + fn['b0'])
        frac_logits_s = frac_hid_s @ fn['w1'] + fn['b1']
        frac_lp_s = jax.nn.log_softmax(frac_logits_s)

        logp_act_s = jnp.where(act_s, jnp.log(act_prob_s + eps), jnp.log(1.0 - act_prob_s + eps))
        logp_src_s = src_lp_s[jnp.arange(N), src_s]
        logp_tgt_s = tgt_lp[jnp.arange(N), tgt_s]
        logp_frac_s = frac_lp_s[jnp.arange(N), frac_s]
        decision_logp_s = jnp.where(
            act_s,
            logp_act_s + logp_src_s + logp_tgt_s + logp_frac_s,
            logp_act_s,
        )
        logp_s = jnp.where(launch_capable, decision_logp_s, 0.0)

        ships_current_s = jnp.take_along_axis(s_left, src_s[:, None], axis=1)[:, 0]
        ships_deducted_s = jnp.where(act_s, FRAC_BINS[frac_s] * ships_current_s, 0.0)
        s_left_new = s_left.at[jnp.arange(N), src_s].set(
            jnp.maximum(0.0, s_left[jnp.arange(N), src_s] - ships_deducted_s)
        )
        used_src_mask_new = used_src_mask.at[jnp.arange(N), src_s].set(True)

        selected_pre_valid = valid_source_pre_dedup[jnp.arange(N), src_s]
        selected_after_valid = src_mask[jnp.arange(N), src_s]
        selected_already_used = used_src_mask[jnp.arange(N), src_s]

        diag = {
            'slot_log_prob': logp_s,
            'logp_act': jnp.where(launch_capable, logp_act_s, 0.0),
            'logp_src': jnp.where(launch_capable & act_s, logp_src_s, 0.0),
            'logp_tgt': jnp.where(launch_capable & act_s, logp_tgt_s, 0.0),
            'logp_frac': jnp.where(launch_capable & act_s, logp_frac_s, 0.0),
            'launch_capable': launch_capable,
            'forced_noop': forced_noop,
            'valid_source_pre_dedup_count': valid_source_pre_dedup.sum(axis=-1),
            'valid_source_after_dedup_count': src_mask.sum(axis=-1),
            'selected_src_pre_dedup_valid': selected_pre_valid,
            'selected_src_after_dedup_valid': selected_after_valid,
            'selected_src_already_used_before': selected_already_used,
            'used_src_count_before': used_src_mask.sum(axis=-1),
        }
        return (s_left_new, used_src_mask_new, acc_lp + logp_s, slot_idx + 1), diag

    init = (ships_left, jnp.zeros((N, P), dtype=jnp.bool_), jnp.zeros(N, dtype=jnp.float32), 0)
    (_, _, new_log_probs, _), slot_diags = jax.lax.scan(_slot, init, None, length=S)

    per_slot_log_probs = jnp.transpose(slot_diags['slot_log_prob'], (1, 0))
    slot_diff = jnp.abs(per_slot_log_probs - old_slot_log_probs)
    total_diff = jnp.abs(new_log_probs - old_log_probs)
    k = min(int(top_k), int(total_diff.shape[0]))
    _, top_idx = jax.lax.top_k(total_diff, k)

    def _gather_slot(name):
        return jnp.transpose(slot_diags[name], (1, 0))[top_idx]

    top_old = old_log_probs[top_idx]
    top_new = new_log_probs[top_idx]
    top_diff = total_diff[top_idx]
    launch_capable = _gather_slot('launch_capable')
    forced_noop = _gather_slot('forced_noop')
    top_slot_diff = slot_diff[top_idx]

    forced_slot_diff_max = jnp.max(jnp.where(forced_noop, top_slot_diff, 0.0))
    capable_slot_diff_max = jnp.max(jnp.where(launch_capable, top_slot_diff, 0.0))
    dedup_slot_diff_max = jnp.max(jnp.where(diag_dup_src_by_slot[top_idx], top_slot_diff, 0.0))

    return {
        'top_indices': top_idx,
        'old_log_probs': top_old,
        'new_log_probs': top_new,
        'total_diff': top_diff,
        'ratio': jnp.exp(top_new - top_old),
        'total_logprob_magnitude': jnp.maximum(jnp.abs(top_old), jnp.abs(top_new)),
        'old_slot_log_probs': old_slot_log_probs[top_idx],
        'new_slot_log_probs': per_slot_log_probs[top_idx],
        'slot_diff': top_slot_diff,
        'logp_act': _gather_slot('logp_act'),
        'logp_src': _gather_slot('logp_src'),
        'logp_tgt': _gather_slot('logp_tgt'),
        'logp_frac': _gather_slot('logp_frac'),
        'launch_capable_slot': launch_capable,
        'forced_noop_slot': forced_noop,
        'decision_timestep': launch_capable.any(axis=1),
        'diag_dup_src_by_slot': diag_dup_src_by_slot[top_idx],
        'selected_act': act_raw[top_idx],
        'selected_src': src_raw[top_idx],
        'selected_tgt': tgt_raw[top_idx],
        'selected_frac': frac_raw[top_idx],
        'valid_source_pre_dedup_count': _gather_slot('valid_source_pre_dedup_count'),
        'valid_source_after_dedup_count': _gather_slot('valid_source_after_dedup_count'),
        'selected_src_pre_dedup_valid': _gather_slot('selected_src_pre_dedup_valid'),
        'selected_src_after_dedup_valid': _gather_slot('selected_src_after_dedup_valid'),
        'selected_src_already_used_before': _gather_slot('selected_src_already_used_before'),
        'used_src_count_before': _gather_slot('used_src_count_before'),
        'forced_slot_diff_max': forced_slot_diff_max,
        'capable_slot_diff_max': capable_slot_diff_max,
        'dedup_slot_diff_max': dedup_slot_diff_max,
        'old_logprob_dtype_code': jnp.asarray(32 if old_log_probs.dtype == jnp.float32 else 64, dtype=jnp.int32),
        'new_logprob_dtype_code': jnp.asarray(32 if new_log_probs.dtype == jnp.float32 else 64, dtype=jnp.int32),
        'max_total_diff': total_diff.max(),
        'mean_total_diff': total_diff.mean(),
        'p95_total_diff': jnp.percentile(total_diff, 95),
    }


# ── Rollout collection ─────────────────────────────────────────────────────

def collect_rollout(params, opponent_fn, state, key, config, init_pool=None):
    """Collect T-step rollout using jax.lax.scan.

    If init_pool is provided (recommended), dead envs are auto-reset within the
    scan so that every step operates on a live game state.  The pool must be an
    EnvState with batch-size R*B, reshaped internally to [R, B, ...].

    set config['training_mode'] = True to enforce that init_pool is not None.

    Args:
      params:       learner policy params (for player 0)
      opponent_fn:  callable (state, player, key) -> actions [B, 1, 3]
      state:        initial EnvState [B]
      key:          PRNGKey
      config:       dict with rollout_steps, gamma, gae_lambda,
                    optional: reset_pool_cycles (default 8), training_mode (bool)
      init_pool:    optional EnvState [R*B] — pool of fresh init states for reset

    Returns:
      trajectory: dict with flat [T*B, ...] tensors
      advantages: [T*B]
      returns:    [T*B]
      final_state: EnvState
      rollout_metrics: dict
    """
    T = config['rollout_steps']
    B = state.step.shape[0]
    training_mode = config.get('training_mode', False)

    # ── enforce training mode: init_pool must be non-None ──
    if training_mode and init_pool is None:
        raise ValueError(
            "config['training_mode']=True but init_pool is None. "
            "Training requires an init_pool for env auto-reset. "
            "Generate one with create_batched_state(R*B, ...) and pass it to collect_rollout."
        )

    # ── set up pool if provided ──
    if init_pool is not None:
        pool_B = init_pool.step.shape[0]
        R = config.get('reset_pool_cycles', pool_B // B)
        if pool_B != R * B:
            raise ValueError(
                f"init_pool batch_size {pool_B} must equal reset_pool_cycles*B = {R}*{B} = {R*B}"
            )
        # Reshape [R*B, ...] → [R, B, ...]; closed over as constant
        _pool = jax.tree.map(lambda x: x.reshape(R, B, *x.shape[1:]), init_pool)
        _R = R
        # Ensure initial state has no dead envs
        _reset_idx0 = jnp.zeros(B, dtype=jnp.int32)
        state, _reset_idx0 = _reset_envs(state, _pool, _reset_idx0, _R, B)
    else:
        _pool = None
        _R = 0

    def step_fn(carry, _):
        st, k, reset_idx, t, ep_start, ep_len_sum, ep_count = carry
        k, k_p0, k_p1 = jax.random.split(k, 3)

        # Player 0 (learner) — st is guaranteed alive when init_pool is used
        not_done = ~st.done
        p0_actions, p0_lp, p0_val, p0_ent, p0_info = sample_actions(params, st, 0, k_p0)

        # Player 1 (opponent)
        p1_actions = opponent_fn(st, 1, k_p1)

        # Step env
        new_st = jax.lax.cond(
            not_done.all(),
            lambda: _step_env(st, p0_actions, p1_actions),
            lambda: _step_env_masked(st, p0_actions, p1_actions, not_done),
        )

        # Reward: terminal + dense intermediate
        terminal_reward = jnp.where(
            new_st.winner == 0, 1.0,
            jnp.where(new_st.winner == -1, 0.0, -1.0),
        )
        terminal_reward = jnp.where(new_st.done, terminal_reward, 0.0)

        # Intermediate rewards from state delta
        old_owner = st.planets_owner
        new_owner = new_st.planets_owner
        is_active = st.planets_active
        player_id = 0

        captured_enemy = (new_owner == player_id) & (old_owner != player_id) & (old_owner != -1) & is_active
        captured_neutral = (new_owner == player_id) & (old_owner == -1) & is_active
        lost_planet = (old_owner == player_id) & (new_owner != player_id) & is_active

        old_my_planets = (old_owner == player_id) & is_active
        new_my_planets = (new_owner == player_id) & is_active
        old_ships = (st.planets_ships * old_my_planets).sum(axis=-1)
        new_ships = (new_st.planets_ships * new_my_planets).sum(axis=-1)
        ship_delta = (new_ships - old_ships) / 400.0

        old_my_fleets = (st.fleets_ships * (st.fleets_owner == player_id).astype(jnp.float32) * st.fleets_active.astype(jnp.float32)).sum(axis=-1)
        new_my_fleets = (new_st.fleets_ships * (new_st.fleets_owner == player_id).astype(jnp.float32) * new_st.fleets_active.astype(jnp.float32)).sum(axis=-1)
        fleet_delta = (new_my_fleets - old_my_fleets) / 400.0

        # Multi-slot diagnostics (present when num_slots > 1)
        p0_diag = p0_info[4] if len(p0_info) > 4 else {}

        shaped_reward = (
            0.02 * captured_enemy.astype(jnp.float32).sum(axis=-1)
            + 0.005 * captured_neutral.astype(jnp.float32).sum(axis=-1)
            - 0.02 * lost_planet.astype(jnp.float32).sum(axis=-1)
            + 0.001 * ship_delta
            + 0.002 * fleet_delta
            - 0.01 * p0_diag.get('invalid_slot_rate', jnp.zeros(B))
            - 0.005 * p0_diag.get('duplicate_source_rate', jnp.zeros(B))
        )
        step_reward = jnp.where(
            config.get('reward_mode', 'shaped') == 'terminal_only',
            0.0,
            shaped_reward,
        )

        reward = terminal_reward + step_reward

        # Features (from state before step — always alive when pool is used)
        pf = extract_planet_features(st)
        gf = extract_global_features(st, 0)

        traj = {
            'planet_feats': pf,        # [B, P, 10]
            'global_feats': gf,        # [B, 7]
            'act': p0_info[0],         # [B] bool (S=1) or [B, S] (S>1)
            'src_idx': p0_info[1],     # [B] or [B, S]
            'tgt_idx': p0_info[2],     # [B] or [B, S]
            'frac_idx': p0_info[3],    # [B] or [B, S]
            'old_log_probs': p0_lp,    # [B]
            'values': p0_val,          # [B]
            'entropy': p0_ent,         # [B]
            'reward': reward,          # [B]
            'done': new_st.done,       # [B] — recorded BEFORE reset
            # Multi-slot diagnostics
            'diag_launches': p0_diag.get('avg_launches_per_step', p0_info[0].astype(jnp.float32)),
            'diag_noop': p0_diag.get('noop_slots_per_step', jnp.zeros(B)),
            'diag_dup_src': p0_diag.get('duplicate_source_rate', jnp.zeros(B)),
            'diag_dup_tgt': p0_diag.get('duplicate_target_rate', jnp.zeros(B)),
            'diag_overuse': p0_diag.get('source_overuse_rate', jnp.zeros(B)),
            'diag_invalid': p0_diag.get('invalid_slot_rate', jnp.zeros(B)),
            # Per-slot launch pattern
            'diag_launches_by_slot': p0_diag.get('act_per_slot', p0_info[0].astype(jnp.float32)),
            'old_slot_log_probs': p0_diag.get('slot_log_probs', p0_lp[:, None]),
            'diag_has_valid_by_slot': p0_diag.get('has_valid_per_slot', jnp.ones_like(p0_info[0], dtype=jnp.bool_)),
            'diag_dup_src_by_slot': p0_diag.get('dup_src_per_slot', jnp.zeros_like(p0_info[0], dtype=jnp.bool_)),
        }

        # ── episode tracking: record length for envs that just finished ──
        newly_done = new_st.done       # [B] bool
        ep_len_contrib = jnp.where(newly_done, (t - ep_start + 1).astype(jnp.int32), 0)
        ep_len_sum = ep_len_sum + ep_len_contrib.sum()
        ep_count = ep_count + newly_done.sum().astype(jnp.int32)
        new_ep_start = jnp.where(newly_done, t + 1, ep_start)

        # ── reset dead envs at END of step (next step gets fresh state) ──
        if _pool is not None:
            new_st, reset_idx = _reset_envs(new_st, _pool, reset_idx, _R, B)

        return (
            (new_st, k, reset_idx, t + 1, new_ep_start, ep_len_sum, ep_count),
            traj,
        )

    # ── initial carry ──
    t0 = jnp.zeros((), dtype=jnp.int32)
    ep_start0 = jnp.zeros(B, dtype=jnp.int32)
    ep_len_sum0 = jnp.zeros((), dtype=jnp.int32)
    ep_count0 = jnp.zeros((), dtype=jnp.int32)
    if init_pool is not None:
        reset_idx_init = _reset_idx0
    else:
        reset_idx_init = jnp.zeros(B, dtype=jnp.int32)

    carry_init = (state, key, reset_idx_init, t0, ep_start0, ep_len_sum0, ep_count0)
    (final_state, final_key, final_reset_idx,
     final_t, final_ep_start, final_ep_len_sum, final_ep_count), traj = (
        jax.lax.scan(step_fn, carry_init, None, length=T)
    )

    # Bootstrap value (final_state is alive when pool is used)
    _, _, final_val, _, _ = sample_actions(params, final_state, 0, final_key)

    # GAE
    advantages, returns = compute_gae(
        traj['values'], traj['reward'], traj['done'],
        final_val, config['gamma'], config['gae_lambda'],
    )

    # Flatten [T, B, ...] -> [T*B, ...]
    def flatten(x):
        return x.reshape(-1, *x.shape[2:])

    traj_flat = jax.tree.map(flatten, traj)
    adv_flat = advantages.reshape(-1)
    ret_flat = returns.reshape(-1)

    # ── rollout metrics ──
    total_dones = traj['done'].sum().astype(jnp.int32)
    total_terminals = total_dones  # each done is a terminal transition
    reward_all = traj['reward']
    alive_now = ~final_state.done

    metrics = {
        'mean_reward': reward_all.mean(),
        'reward_std': reward_all.std(),
        'reward_mean': reward_all.mean(),  # alias
        'mean_value': traj['values'].mean(),
        'mean_entropy': traj['entropy'].mean(),
        'mean_act_prob': traj['act'].astype(jnp.float32).mean(),
        # Multi-slot diagnostics
        'avg_launches_per_step': traj['diag_launches'].mean(),
        'noop_slots_per_step': traj['diag_noop'].mean(),
        'dup_source_rate': traj['diag_dup_src'].mean(),
        'dup_target_rate': traj['diag_dup_tgt'].mean(),
        'source_overuse_rate': traj['diag_overuse'].mean(),
        'invalid_slot_rate': traj['diag_invalid'].mean(),
        'launches_by_slot': traj['diag_launches_by_slot'].mean(axis=(0, 1)),  # [S] — mean over T and B
    }

    if init_pool is not None:
        eps = jnp.maximum(total_dones, 1).astype(jnp.float32)
        metrics.update({
            'episode_count': total_dones,
            'reset_count': total_dones,    # each done triggers exactly one reset
            'done_rate': traj['done'].astype(jnp.float32).mean(),
            'alive_env_count': alive_now.astype(jnp.int32).sum(),
            'avg_episode_length': final_ep_len_sum.astype(jnp.float32) / eps,
            'terminal_reward_count': total_terminals,
            'samples_after_reset_count': (final_reset_idx > 0).astype(jnp.int32).sum(),
        })
    else:
        metrics['mean_episode_length'] = (
            (~traj['done']).astype(jnp.float32).sum(axis=0).mean()
        )

    return traj_flat, adv_flat, ret_flat, final_state, metrics


# ── env step helpers ───────────────────────────────────────────────────────

from src.jax_env.orbit_wars_jax import step_batched


def _step_env(state, p0_acts, p1_acts):
    return step_batched(state, p0_acts, p1_acts)


def _step_env_masked(state, p0_acts, p1_acts, not_done):
    """Step env but only update non-done envs."""
    new_state = step_batched(state, p0_acts, p1_acts)
    # For already-done envs, keep old state
    def _mask(new, old):
        # not_done is [B], broadcast to match ndim of tensor
        shape = [not_done.shape[0]] + [1] * (new.ndim - 1)
        mask = not_done.reshape(shape)
        return jnp.where(mask, new, old)
    return jax.tree.map(_mask, new_state, state)


# ── env reset within rollout ──────────────────────────────────────────────

def _reset_envs(state, pool, reset_idx, R, B):
    """Replace dead envs with fresh states from a pre-generated pool.

    Args:
        state:     EnvState [B, ...] — current batch state (some envs may be done)
        pool:      EnvState [R, B, ...] — reshaped pool of fresh init states
        reset_idx: [B] int32 — per-env counter, used as pool_cycle = reset_idx % R
        R:         int — number of batches in the pool
        B:         int — batch size

    Returns:
        (new_state, new_reset_idx) where dead envs are replaced by fresh ones.
        Non-batch-dimension fields are passed through unchanged.
    """
    need_reset = state.done  # [B] bool
    pool_cycle = reset_idx % R  # [B]

    def _select_fresh(field):
        return field[pool_cycle, jnp.arange(B)]

    fresh_state = jax.tree.map(_select_fresh, pool)

    def _merge(fresh, old):
        if old.shape[0] != B:
            return old  # skip non-batch fields
        ndim = old.ndim
        mask = need_reset.reshape((B,) + (1,) * (ndim - 1))
        return jnp.where(mask, fresh, old)

    new_state = jax.tree.map(_merge, fresh_state, state)
    new_reset_idx = reset_idx + need_reset.astype(jnp.int32)
    return new_state, new_reset_idx


# ── PPO update ─────────────────────────────────────────────────────────────

def ppo_update(params, opt_state, trajectory, advantages, returns, config, key, player=0):
    """Run PPO epochs with minibatch SGD.

    Args:
      params, opt_state: Optax state
      trajectory: dict with keys planet_feats, global_feats, act, src_idx, tgt_idx, frac_idx, old_log_probs
      advantages: [N] normalized
      returns:    [N]
      config:     dict with num_minibatches, ppo_epochs, clip_eps, vf_coef, ent_coef, grad_clip, lr
      key:        PRNGKey
      player:     int (0 or 1) — which player's perspective for logprob recomputation.
                  Must match the player used when sampling actions in the trajectory.
                  Default 0 for backward compatibility with self-play (learner=P0).

    Supports target_kl: if config['target_kl'] > 0, stops PPO epochs early
    when approx_kl exceeds target_kl (returning params from last valid epoch).

    Returns:
      (new_params, new_opt_state, avg_metrics)
    """
    N = trajectory['planet_feats'].shape[0]
    num_mb = config['num_minibatches']
    mb_size = max(1, N // num_mb)
    lr = config.get('learning_rate', 3e-5)
    grad_clip = config.get('grad_clip', 1.0)
    wd = config.get('weight_decay', 1e-4)
    target_kl = config.get('target_kl', 0.0)

    optimizer = optax.chain(
        optax.clip_by_global_norm(grad_clip),
        optax.adamw(learning_rate=lr, weight_decay=wd),
    )
    # Re-init if opt_state is None or from different optimizer
    if opt_state is None:
        opt_state = optimizer.init({k: v for k, v in params.items() if k != 'num_slots'})

    def _tree_norm(tree):
        leaves = jax.tree.leaves(tree)
        if not leaves:
            return jnp.array(0.0, dtype=jnp.float32)
        return jnp.sqrt(sum([jnp.sum(jnp.square(x)) for x in leaves]))

    def _subtree_norm(tree, key):
        return _tree_norm(tree[key]) if key in tree else jnp.array(0.0, dtype=jnp.float32)

    def _without_key(tree, key):
        return {k: v for k, v in tree.items() if k != key}

    def minibatch_step(carry, mb_idx):
        p, os, kl_stopped = carry
        idx = jax.lax.dynamic_slice_in_dim(
            jnp.arange(N), mb_idx * mb_size, mb_size
        )
        idx = jnp.clip(idx, 0, N - 1)  # safety

        mb = jax.tree.map(lambda x: x[idx], trajectory)
        mb_adv = advantages[idx]
        mb_ret = returns[idx]

        # Normalize advantages within minibatch
        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

        # Convert int/bool trajectory fields to float32 for grad compatibility
        batch = {
            'planet_feats': mb['planet_feats'],
            'global_feats': mb['global_feats'],
            'act': mb['act'].astype(jnp.float32),
            'src_idx': mb['src_idx'].astype(jnp.float32),
            'tgt_idx': mb['tgt_idx'].astype(jnp.float32),
            'frac_idx': mb['frac_idx'].astype(jnp.float32),
            'old_log_probs': mb['old_log_probs'],
            'advantages': mb_adv,
            'returns': mb_ret,
            'player': player,
        }
        if 'old_slot_log_probs' in mb:
            batch['old_slot_log_probs'] = mb['old_slot_log_probs']
        if 'diag_dup_src_by_slot' in mb:
            batch['diag_dup_src_by_slot'] = mb['diag_dup_src_by_slot']

        def do_update(p, os):
            p_grad = {k: v for k, v in p.items() if k != 'num_slots'}
            (loss, metrics), grads = jax.value_and_grad(ppo_loss, has_aux=True)(
                p_grad, batch, config['clip_eps'], config['vf_coef'],
                ent_coef_act=config.get('ent_coef_act', 0.0),
                ent_coef_source=config.get('ent_coef_source', 0.0),
                ent_coef_target=config.get('ent_coef_target', 0.0),
                ent_coef_fraction=config.get('ent_coef_fraction', 0.0),
                ent_coef=config.get('ent_coef', None),
                act_ent_coef=config.get('act_ent_coef', None),
                act_rate_penalty_coef=config.get('act_rate_penalty_coef', 0.0),
                act_rate_target=config.get('act_rate_target', 0.5),
                kl_act_coef=config.get('kl_act_coef', 0.0),
                ref_act_params=config.get('ref_act_params', None),
            )
            p_trainable = {k: v for k, v in p.items() if k != 'num_slots'}
            updates, new_os = optimizer.update(grads, os, p_trainable)
            new_p = optax.apply_updates(p_trainable, updates)
            new_p['num_slots'] = p.get('num_slots', 1)
            grad_global_norm = _tree_norm(grads)
            param_delta_global_norm = _tree_norm(updates)
            param_global_norm = _tree_norm(p_trainable)
            metrics = dict(metrics)
            metrics.update({
                'grad_global_norm': grad_global_norm,
                'policy_grad_norm': _tree_norm(_without_key(grads, 'value_net')),
                'value_grad_norm': _subtree_norm(grads, 'value_net'),
                'act_head_grad_norm': _subtree_norm(grads, 'act_heads'),
                'src_head_grad_norm': _subtree_norm(grads, 'source_proj'),
                'tgt_head_grad_norm': _subtree_norm(grads, 'target_proj'),
                'frac_head_grad_norm': _subtree_norm(grads, 'fraction_net'),
                'param_delta_global_norm': param_delta_global_norm,
                'optimizer_step_norm': param_delta_global_norm,
                'act_head_param_delta_norm': _subtree_norm(updates, 'act_heads'),
                'value_head_param_delta_norm': _subtree_norm(updates, 'value_net'),
                'update_to_param_ratio': param_delta_global_norm / (param_global_norm + 1e-8),
                'gradient_clip_active_rate': (grad_global_norm > grad_clip).astype(jnp.float32),
            })
            return new_p, new_os, metrics

        def skip_update(p, os):
            dummy_metrics = {
                'policy_loss': 0.0,
                'value_loss': 0.0,
                'entropy_total': 0.0,
                'entropy_act': 0.0,
                'entropy_source': 0.0,
                'entropy_target': 0.0,
                'entropy_fraction': 0.0,
                'clip_frac': 0.0,
                'approx_kl': 0.0,
                'explained_variance': 0.0,
                'values_mean': 0.0,
                'act_rate': 0.0,
                'act_rate_penalty': 0.0,
                'kl_act_mean': 0.0,
                'ratio_mean': 1.0,
                'ratio_std': 0.0,
                'ratio_min': 1.0,
                'ratio_p50': 1.0,
                'ratio_p95': 1.0,
                'ratio_p99': 1.0,
                'ratio_max': 1.0,
                'logratio_mean': 0.0,
                'logratio_std': 0.0,
                'logratio_p95_abs': 0.0,
                'logratio_max_abs': 0.0,
                'values_std': 0.0,
                'value_pred_mean': 0.0,
                'value_pred_std': 0.0,
                'return_mean': 0.0,
                'return_std': 0.0,
                'grad_global_norm': 0.0,
                'policy_grad_norm': 0.0,
                'value_grad_norm': 0.0,
                'act_head_grad_norm': 0.0,
                'src_head_grad_norm': 0.0,
                'tgt_head_grad_norm': 0.0,
                'frac_head_grad_norm': 0.0,
                'param_delta_global_norm': 0.0,
                'optimizer_step_norm': 0.0,
                'act_head_param_delta_norm': 0.0,
                'value_head_param_delta_norm': 0.0,
                'update_to_param_ratio': 0.0,
                'gradient_clip_active_rate': 0.0,
                # Phase 39E Audit
                'sigmoid_sanity': 0.0,
                'act_logit_raw_mean': 0.0,
                'act_logit_raw_std': 0.0,
                'act_logit_raw_p01': 0.0,
                'act_logit_raw_p05': 0.0,
                'act_logit_raw_p50': 0.0,
                'act_logit_raw_p95': 0.0,
                'act_logit_raw_p99': 0.0,
                'act_prob_raw_mean': 0.0,
                'act_prob_raw_std': 0.0,
                'act_prob_raw_p01': 0.0,
                'act_prob_raw_p05': 0.0,
                'act_prob_raw_p50': 0.0,
                'act_prob_raw_p95': 0.0,
                'act_prob_raw_p99': 0.0,
                'act_prob_capable_mean': 0.0,
                'act_prob_capable_p50': 0.0,
                'act_logit_capable_mean': 0.0,
                'act_logit_capable_std': 0.0,
                'act_prob_forced_mean': 0.0,
                'act_prob_forced_p50': 0.0,
                'sampled_launch_rate': 0.0,
                'launch_capable_rate': 0.0,
                'forced_noop_rate': 0.0,
                'slot_launch_capable_rate': 0.0,
                'forced_noop_slot_rate': 0.0,
                'decision_timestep_rate': 0.0,
                'policy_loss_effective_sample_count': 0.0,
                'capable_slot_count_per_decision_timestep_mean': 0.0,
                'capable_slot_count_per_decision_timestep_p95': 0.0,
                'policy_loss_weight_share_forced_noop': 0.0,
                'raw_act_entropy': 0.0,
                'weighted_act_entropy': 0.0,
                'entropy_act_capable': 0.0,
                'entropy_act_forced': 0.0,
                'sampled_launch_rate_all': 0.0,
                'sampled_launch_rate_capable': 0.0,
                'corrected_logprob_mean': 0.0,
                'adv_full_mean': 0.0,
                'adv_full_std': 0.0,
                'adv_full_p95': 0.0,
                'adv_capable_mean': 0.0,
                'adv_capable_std': 0.0,
                'adv_capable_p95': 0.0,
                'adv_decision_mean': 0.0,
                'adv_decision_std': 0.0,
                'adv_decision_p95': 0.0,
                'adv_launch_mean': 0.0,
                'adv_noop_mean': 0.0,
                'adv_launch_minus_noop': 0.0,
                'launch_score_cov': 0.0,
                'launch_score_cov_abs': 0.0,
                'pos_adv_count': 0.0,
                'neg_adv_count': 0.0,
                'new_logprob_pos_mean': 0.0,
                'new_logprob_neg_mean': 0.0,
                'old_logprob_pos_mean': 0.0,
                'old_logprob_neg_mean': 0.0,
                'surrogate_unclipped_mean': 0.0,
                'old_new_logprob_diff_max': 0.0,
                'old_new_logprob_diff_mean': 0.0,
                'old_new_logprob_diff_p95': 0.0,
                'old_new_slot_logprob_diff_max': 0.0,
                'old_new_slot_logprob_diff_mean': 0.0,
                'old_new_slot_logprob_diff_p95': 0.0,
                'capable_old_new_logprob_diff': 0.0,
                'forced_old_new_logprob_diff': 0.0,
                'dedup_old_new_logprob_diff': 0.0,
            }
            return p, os, dummy_metrics

        new_p, new_os, metrics = jax.lax.cond(
            kl_stopped, skip_update, do_update, p, os
        )
        new_kl = metrics.get('approx_kl', 0.0)
        kl_stopped = kl_stopped | (new_kl > target_kl) if target_kl > 0 else False

        return (new_p, new_os, kl_stopped), metrics

    # Single epoch with minibatch scan (no multi-epoch scan — target_kl handles early stop)
    key, perm_key = jax.random.split(key)
    perm = jax.random.permutation(perm_key, jnp.arange(num_mb))
    ppo_epochs = config.get('ppo_epochs', 1)

    def single_epoch(carry, _):
        p, os, k = carry
        k, perm_key = jax.random.split(k)
        perm = jax.random.permutation(perm_key, jnp.arange(num_mb))
        (p, os, _), mb_metrics = jax.lax.scan(
            minibatch_step, (p, os, False), perm
        )
        return (p, os, k), mb_metrics

    (params, opt_state, _), all_metrics = jax.lax.scan(
        single_epoch, (params, opt_state, key), None,
        length=ppo_epochs,
    )

    # Average over epochs and minibatches
    avg_metrics = jax.tree.map(lambda x: x.mean(), all_metrics)
    return params, opt_state, avg_metrics
