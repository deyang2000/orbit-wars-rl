"""Phase 52B: Pair-Autoregressive Action Space with unified budget.

Key invariants:
- apply_virtual_launch is the SINGLE source of truth for budget updates
- Masked CE: invalid pairs excluded from softmax denominator
- MAX_PAIRS = 12 (from trace audit p99=12)
"""
from __future__ import annotations
import jax, jax.numpy as jnp, numpy as np

FRAC_BINS = jnp.array([0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.80, 1.00], dtype=jnp.float32)
N_FRAC = len(FRAC_BINS)
MAX_PAIRS = 12
MIN_SHIPS = 1.0

# ── Helpers ──

def _relu(x): return jnp.maximum(x, 0.0)

def _linear_init(key, in_dim, out_dim, scale=1.0):
    k1, k2 = jax.random.split(key)
    w = jax.random.normal(k1, (in_dim, out_dim), dtype=jnp.float32) * scale * jnp.sqrt(2.0 / (in_dim + out_dim))
    b = jnp.zeros((out_dim,), dtype=jnp.float32)
    return {'w': w, 'b': b}

# ── Parameter Init ──

def init_pair_policy_params(key, hidden_size: int = 256):
    keys = jax.random.split(key, 10); h = hidden_size
    return {
        'pair_mlp': {
            'w0': _linear_init(keys[0], 5 * h + 3, h)['w'],
            'b0': jnp.zeros((h,), dtype=jnp.float32),
            'w1': _linear_init(keys[1], h, h)['w'],
            'b1': jnp.zeros((h,), dtype=jnp.float32),
            'w_out': _linear_init(keys[2], h, 1)['w'],
            'b_out': jnp.zeros((1,), dtype=jnp.float32),
        },
        'stop_head': {
            'w0': _linear_init(keys[3], 2 * h + 2, h)['w'],
            'b0': jnp.zeros((h,), dtype=jnp.float32),
            'w_out': _linear_init(keys[4], h, 1)['w'],
            'b_out': jnp.zeros((1,), dtype=jnp.float32),
        },
        'fraction_mlp': {
            'w0': _linear_init(keys[5], 2 * h, h)['w'],
            'b0': jnp.zeros((h,), dtype=jnp.float32),
            'w1': _linear_init(keys[6], h, N_FRAC)['w'],
            'b1': jnp.zeros((N_FRAC,), dtype=jnp.float32),
        },
        'step_emb': jax.random.normal(keys[7], (MAX_PAIRS, h), dtype=jnp.float32) * 0.01,
    }

# ── Unified Budget ──

def build_valid_pair_mask(state, player: int, budget):
    """Build [B, P, P] bool mask: True where (src,tgt) is a valid launch.
    Uses budget (not state.planets_ships) to determine source availability.
    """
    B, P = state.planets_active.shape
    owned = (state.planets_owner == player) & state.planets_active
    active = state.planets_active
    src_ok = owned & (budget >= MIN_SHIPS)  # [B, P]
    valid = src_ok[:, :, None] & active[:, None, :]  # [B, P, P] bool
    not_self = ~jnp.eye(P, dtype=bool)[None, :, :]
    return valid & not_self


def build_hotfix_aware_mask(state, player, budget):
    """Build [B, P, P] bool mask that prevents sampling pairs the hotfix would skip.
    For neutral targets: requires budget[src] >= target_ships + 1 (capture-aware).
    For non-neutral targets: same as build_valid_pair_mask.
    """
    B, P = state.planets_active.shape
    base_mask = build_valid_pair_mask(state, player, budget)  # [B, P, P]

    # Neutral check: budget[src] >= target_ships + 1
    tgt_ships = state.planets_ships  # [B, P]
    src_budget = budget  # [B, P]
    # For each (src,tgt): src_budget[b, src] >= tgt_ships[b, tgt] + 1
    budget_sufficient = src_budget[:, :, None] >= (tgt_ships[:, None, :] + 1.0)  # [B, P, P]

    # Only apply neutral constraint when target is neutral (owner == -1)
    is_neutral = state.planets_owner[:, None, :] == -1  # [B, 1, P]
    neutral_ok = jnp.where(is_neutral, budget_sufficient, True)

    return base_mask & neutral_ok

def apply_virtual_launch(budget, src_idx, frac_idx, state):
    """Unified budget update. Returns (new_budget, ships_sent).
    MUST be used by: BC teacher forcing, sample_actions, evaluate_actions, decode.
    """
    ships_available = budget[jnp.arange(budget.shape[0]), src_idx]  # [B]
    ships_sent = FRAC_BINS[frac_idx] * ships_available  # [B]
    new_budget = budget.at[jnp.arange(budget.shape[0]), src_idx].set(
        jnp.maximum(0.0, ships_available - ships_sent))
    return new_budget, ships_sent

def init_budget(state, player: int):
    """Initialize budget from state planet ships."""
    owned = (state.planets_owner == player) & state.planets_active
    return jnp.where(owned, state.planets_ships, 0.0)

# ── Forward Pass ──

def compute_pair_logits(params, planet_emb, global_emb, state, player, budget=None,
                        hotfix_aware=False):
    """Compute pair logits [B,P,P] and stop logit [B].
    If budget is provided, uses it for source validity mask.
    If hotfix_aware, prevents sampling pairs the hotfix decoder would skip.
    """
    B, P, H = planet_emb.shape
    eps = 1e-8

    # Pair features
    src_4d = planet_emb[:, :, None, :]; tgt_4d = planet_emb[:, None, :, :]
    src_br = jnp.broadcast_to(src_4d, (B, P, P, H))
    tgt_br = jnp.broadcast_to(tgt_4d, (B, P, P, H))
    diff = src_br - tgt_br; prod = src_br * tgt_br

    src_x = state.planets_x[:, :, None]; tgt_x = state.planets_x[:, None, :]
    src_y = state.planets_y[:, :, None]; tgt_y = state.planets_y[:, None, :]
    distance = jnp.sqrt((src_x - tgt_x)**2 + (src_y - tgt_y)**2 + eps)
    distance_norm = (distance / 200.0)[..., None]

    src_ships = state.planets_ships[:, :, None]; tgt_ships = state.planets_ships[:, None, :]
    ship_ratio = jnp.clip(jnp.log(src_ships / (tgt_ships + eps) + eps), -5.0, 5.0) / 5.0
    ship_ratio_feat = ship_ratio[..., None]

    owned = (state.planets_owner == player).astype(jnp.float32)
    owned_feat = jnp.broadcast_to(owned[:, :, None], (B, P, P))[..., None]
    global_exp = jnp.broadcast_to(global_emb[:, None, None, :], (B, P, P, H))

    pair_emb = jnp.concatenate([src_br, tgt_br, diff, prod, distance_norm,
                                 ship_ratio_feat, owned_feat, global_exp], axis=-1)
    pm = params['pair_mlp']
    h1 = _relu(pair_emb @ pm['w0'] + pm['b0'])
    h2 = _relu(h1 @ pm['w1'] + pm['b1'])
    pair_logits = (h2 @ pm['w_out'] + pm['b_out']).squeeze(-1)

    # Mask
    if budget is None:
        budget = init_budget(state, player)
    if hotfix_aware:
        valid_mask = build_hotfix_aware_mask(state, player, budget)
    else:
        valid_mask = build_valid_pair_mask(state, player, budget)
    pair_logits = jnp.where(valid_mask, pair_logits, -1e9)

    # STOP logit
    budget_avail = (budget >= MIN_SHIPS).sum(axis=1).astype(jnp.float32)
    owned_count = jnp.maximum(((state.planets_owner == player) & state.planets_active).sum(axis=1).astype(jnp.float32), 1.0)
    budget_summary = jnp.stack([budget_avail / 10.0, budget_avail / owned_count], axis=-1)
    # Use step_emb[0] as default
    step_tiled = jnp.tile(params['step_emb'][0][None, :], (B, 1))
    stop_input = jnp.concatenate([global_emb, budget_summary, step_tiled], axis=-1)
    sh = params['stop_head']
    stop_h = _relu(stop_input @ sh['w0'] + sh['b0'])
    stop_logit = (stop_h @ sh['w_out'] + sh['b_out']).squeeze(-1)

    return pair_logits, stop_logit

def compute_pair_logits_at_step(params, planet_emb, global_emb, state, player, budget, step_idx,
                                hotfix_aware=False):
    """Like compute_pair_logits but with step-specific STOP embedding."""
    B, P, H = planet_emb.shape
    pair_logits, _ = compute_pair_logits(params, planet_emb, global_emb, state, player, budget,
                                          hotfix_aware=hotfix_aware)
    budget_avail = (budget >= MIN_SHIPS).sum(axis=1).astype(jnp.float32)
    owned_count = jnp.maximum(((state.planets_owner == player) & state.planets_active).sum(axis=1).astype(jnp.float32), 1.0)
    budget_summary = jnp.stack([budget_avail / 10.0, budget_avail / owned_count], axis=-1)
    step_tiled = jnp.tile(params['step_emb'][step_idx][None, :], (B, 1))
    stop_input = jnp.concatenate([global_emb, budget_summary, step_tiled], axis=-1)
    sh = params['stop_head']
    stop_h = _relu(stop_input @ sh['w0'] + sh['b0'])
    stop_logit = (stop_h @ sh['w_out'] + sh['b_out']).squeeze(-1)
    return pair_logits, stop_logit

def compute_fraction_logits(params, planet_emb, src_idx, tgt_idx):
    B = planet_emb.shape[0]
    src_emb = planet_emb[jnp.arange(B), src_idx]
    tgt_emb = planet_emb[jnp.arange(B), tgt_idx]
    pair_feat = jnp.concatenate([src_emb, tgt_emb], axis=-1)
    fm = params['fraction_mlp']
    h = _relu(pair_feat @ fm['w0'] + fm['b0'])
    return h @ fm['w1'] + fm['b1']

# ── Masked CE helper (for BC training) ──

def masked_pair_stop_ce(pair_logits, stop_logit, valid_mask, target, P):
    """Masked CE: pair logits [B,P,P], stop_logit [B], valid_mask [B,P,P], target [B].
    target < P*P = pair, target == P*P = STOP.
    Returns (loss_per_sample, log_prob_per_sample).
    """
    B = pair_logits.shape[0]
    STOP_IDX = P * P
    masked_flat = pair_logits.reshape(B, P * P)  # already has -1e9 for invalid
    all_l = jnp.concatenate([masked_flat, stop_logit[:, None]], axis=-1)
    all_lp = jax.nn.log_softmax(all_l, axis=-1)
    # Verify invalid pair probability ~0
    lp = all_lp[jnp.arange(B), jnp.clip(target, 0, P * P)]
    return -lp, lp

def masked_pair_stop_sample(params, planet_emb, global_emb, state, player, budget, step_idx, key,
                            hotfix_aware=False):
    """Sample pair-or-STOP using proper masked logits."""
    B, P = planet_emb.shape[0], planet_emb.shape[1]
    pair_logits, stop_logit = compute_pair_logits_at_step(
        params, planet_emb, global_emb, state, player, budget, step_idx,
        hotfix_aware=hotfix_aware)
    STOP_IDX = P * P
    all_l = jnp.concatenate([pair_logits.reshape(B, P * P), stop_logit[:, None]], axis=-1)
    all_lp = jax.nn.log_softmax(all_l, axis=-1)
    # Sample via Gumbel-argmax
    gumbel = -jnp.log(-jnp.log(jax.random.uniform(key, (B, P * P + 1)) + 1e-8) + 1e-8)
    sampled = jnp.argmax(all_l + gumbel, axis=-1)
    is_stop = (sampled == STOP_IDX)
    src_idx = sampled // P
    tgt_idx = sampled % P
    log_prob = all_lp[jnp.arange(B), sampled]
    return src_idx, tgt_idx, is_stop, log_prob

# ── Autoregressive Sampling (uses unified budget) ──

def sample_actions(params, state, player: int, key, planet_emb=None, global_emb=None,
                   encoder_params=None, hotfix_aware=False):
    """Autoregressive pair-or-STOP sampling with unified budget logic.
    Once STOP is sampled, all subsequent positions are forced to STOP with 0 logprob/entropy.
    If hotfix_aware, prevents sampling pairs the hotfix decoder would skip.
    Returns per-step logprobs and masks for PPO parity.
    """
    from src.jax_rl.features import extract_planet_features, extract_global_features
    from src.jax_rl.policy import _encode as _policy_encode

    B = state.planets_active.shape[0]; P = state.planets_active.shape[1]
    if planet_emb is None or global_emb is None:
        pf = extract_planet_features(state); gf = extract_global_features(state, player)
        if encoder_params is not None:
            planet_emb, global_emb = _policy_encode(encoder_params, pf, gf)
        else:
            H = params['pair_mlp']['w0'].shape[0]
            planet_emb = _relu(pf @ jax.random.normal(key, (pf.shape[-1], H), dtype=jnp.float32) * 0.01)
            global_emb = _relu(gf @ jax.random.normal(jax.random.split(key)[0], (gf.shape[-1], H), dtype=jnp.float32) * 0.01)

    def _step(carry, step_idx):
        budget, logp_sum, ent_sum, lc, stopped = carry

        # Compute logits even if stopped (needed for deterministic evaluation)
        src_i, tgt_i, is_stop_raw, logp = masked_pair_stop_sample(
            params, planet_emb, global_emb, state, player, budget, step_idx,
            jax.random.fold_in(key, step_idx), hotfix_aware=hotfix_aware)

        # Once stopped, force STOP for all subsequent positions
        is_stop = is_stop_raw | stopped
        stopped_new = stopped | is_stop_raw

        # Fraction — use zeros if stopped
        fl = compute_fraction_logits(params, planet_emb, src_i, tgt_i)
        frac_lp = jax.nn.log_softmax(fl, axis=-1)
        frac_key = jax.random.fold_in(key, step_idx * 1000 + 1)
        frac_gumbel = -jnp.log(-jnp.log(jax.random.uniform(frac_key, (B, N_FRAC)) + 1e-8) + 1e-8)
        frac_idx = jnp.argmax(fl + frac_gumbel, axis=-1)
        frac_logp = frac_lp[jnp.arange(B), frac_idx]

        # STOP position logprob must count; only post-STOP positions are zeroed
        step_logp = jnp.where(stopped, 0.0,
                              jnp.where(is_stop_raw, logp, logp + frac_logp))
        active_mask = ~stopped  # [B] — True if not already stopped BEFORE this step

        # Budget update — hotfix-aware when enabled (prevents skip divergence)
        budget_new, ships = apply_virtual_launch(budget, src_i, frac_idx, state)
        if hotfix_aware:
            tgt_ships = state.planets_ships[jnp.arange(B), tgt_i]
            is_neutral = state.planets_owner[jnp.arange(B), tgt_i] == -1
            min_send = tgt_ships + 1.0
            raw_send = FRAC_BINS[frac_idx] * budget[jnp.arange(B), src_i]
            hotfix_ships = jnp.where(is_neutral,
                                     jnp.minimum(jnp.maximum(raw_send, min_send),
                                                  budget[jnp.arange(B), src_i]),
                                     raw_send)
            budget_new = budget.at[jnp.arange(B), src_i].set(
                jnp.maximum(0.0, budget[jnp.arange(B), src_i] - hotfix_ships))
            ships = hotfix_ships
        budget_new = jnp.where(is_stop[:, None].repeat(P, axis=1), budget, budget_new)

        # Build action (force STOP action if post-STOP)
        src_id = jnp.take_along_axis(state.planets_id, src_i[:, None], axis=-1)[:, 0].astype(jnp.float32)
        tgt_x = jnp.take_along_axis(state.planets_x, tgt_i[:, None], axis=-1)[:, 0]
        tgt_y = jnp.take_along_axis(state.planets_y, tgt_i[:, None], axis=-1)[:, 0]
        src_x = jnp.take_along_axis(state.planets_x, src_i[:, None], axis=-1)[:, 0]
        src_y = jnp.take_along_axis(state.planets_y, src_i[:, None], axis=-1)[:, 0]
        angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
        action = jnp.stack([src_id, angle, ships], axis=-1)
        action = jnp.where(is_stop[:, None], jnp.array([-1.0, 0.0, 0.0]), action)

        ent_pair = -(jax.nn.softmax(
            jnp.concatenate([compute_pair_logits_at_step(params, planet_emb, global_emb, state, player, budget, step_idx)[0].reshape(B, P*P),
                             compute_pair_logits_at_step(params, planet_emb, global_emb, state, player, budget, step_idx)[1][:, None]], axis=-1)) *
            jax.nn.log_softmax(jnp.concatenate([compute_pair_logits_at_step(params, planet_emb, global_emb, state, player, budget, step_idx)[0].reshape(B, P*P),
                                                 compute_pair_logits_at_step(params, planet_emb, global_emb, state, player, budget, step_idx)[1][:, None]], axis=-1))).sum(axis=-1)
        ent_frac = -(jax.nn.softmax(fl, axis=-1) * jax.nn.log_softmax(fl, axis=-1)).sum(axis=-1)
        ent_step = jnp.where(stopped_new, 0.0, jnp.where(is_stop_raw, 0.0, ent_pair + ent_frac))

        logp_sum = logp_sum + step_logp
        ent_sum = ent_sum + ent_step
        lc_new = lc + jnp.where(stopped_new, 0, 1).astype(jnp.int32)
        return (budget_new, logp_sum, ent_sum, lc_new, stopped_new), \
               (action, frac_idx, is_stop, step_logp, active_mask, lc_new, src_i, tgt_i)

    init_carry = (init_budget(state, player), jnp.zeros(B), jnp.zeros(B),
                  jnp.zeros(B, dtype=jnp.int32), jnp.zeros(B, bool))
    (_, total_lp, total_ent, final_lc, _), (actions, frac_idx, stops, step_logps, active_masks, lcs, src_indices, tgt_indices) = \
        jax.lax.scan(_step, init_carry, jnp.arange(MAX_PAIRS))

    actions_t = jnp.transpose(actions, (1, 0, 2))
    return actions_t, total_lp, total_ent, {
        'stops': jnp.transpose(stops, (1, 0)),
        'frac_idx': jnp.transpose(frac_idx, (1, 0)),
        'launch_count': final_lc,
        'log_prob': total_lp,
        'entropy': total_ent,
        'step_logprobs': jnp.transpose(step_logps, (1, 0)),
        'active_mask': jnp.transpose(active_masks, (1, 0)),
        'src_idx': jnp.transpose(src_indices, (1, 0)),   # [B, M] — for accurate eval replay
        'tgt_idx': jnp.transpose(tgt_indices, (1, 0)),   # [B, M]
    }

# ── Evaluate Actions (for PPO parity) ──

def evaluate_actions(params, state, player, actions, frac_indices, planet_emb, global_emb,
                     logprob_mask=None, hotfix_aware=False, tgt_idx_stored=None):
    """Recompute log_probs for given autoregressive actions.
    If hotfix_aware, uses the same hotfix-aware mask as sample_actions.
    If tgt_idx_stored [B, M] is provided, uses it instead of angle matching (more accurate).
    """
    B = state.planets_active.shape[0]; P = state.planets_active.shape[1]
    STOP_IDX = P * P

    # Precompute pairwise angles for tgt_idx extraction (fallback)
    src_x = state.planets_x[:, :, None]
    src_y = state.planets_y[:, :, None]
    tgt_x = state.planets_x[:, None, :]
    tgt_y = state.planets_y[:, None, :]
    pair_angles = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
    pair_angles = jnp.where(jnp.eye(P, dtype=bool)[None, :, :], 1e9, pair_angles)

    if logprob_mask is None:
        logprob_mask = jnp.ones((B, MAX_PAIRS), dtype=jnp.bool_)

    def _eval_step(carry, step_idx):
        budget, _ = carry
        act = actions[:, step_idx, :]
        is_stop = act[:, 0] < 0

        src_id = act[:, 0]
        planet_ids = state.planets_id
        src_idx = jnp.argmax((planet_ids == src_id[:, None]).astype(jnp.float32), axis=1)

        # Use stored tgt_idx if provided, otherwise angle match
        if tgt_idx_stored is not None:
            tgt_idx = tgt_idx_stored[:, step_idx]
        else:
            act_angle = act[:, 1]
            src_pair_angles = pair_angles[jnp.arange(B), src_idx, :]
            angle_diff = jnp.abs(jnp.arctan2(
                jnp.sin(act_angle[:, None] - src_pair_angles),
                jnp.cos(act_angle[:, None] - src_pair_angles)))
            tgt_idx = jnp.argmin(angle_diff + jnp.eye(P)[src_idx] * 1e9, axis=1)

        pl, sl = compute_pair_logits_at_step(params, planet_emb, global_emb, state, player, budget, step_idx,
                                              hotfix_aware=hotfix_aware)
        all_l = jnp.concatenate([pl.reshape(B, P * P), sl[:, None]], axis=-1)
        all_lp = jax.nn.log_softmax(all_l, axis=-1)

        pair_target = jnp.clip(src_idx * P + tgt_idx, 0, P * P - 1)
        lp_pair = all_lp[jnp.arange(B), pair_target]
        lp_stop = all_lp[jnp.arange(B), STOP_IDX]
        logp = jnp.where(is_stop, lp_stop, lp_pair)

        fl = compute_fraction_logits(params, planet_emb, src_idx, tgt_idx)
        frac_lp = jax.nn.log_softmax(fl, axis=-1)
        fi = frac_indices[:, step_idx]
        logp_frac = frac_lp[jnp.arange(B), jnp.clip(fi, 0, N_FRAC - 1)]
        logp = logp + jnp.where(is_stop, 0.0, logp_frac)

        # Budget update — hotfix-aware when enabled (same as sample_actions)
        budget_new, _ = apply_virtual_launch(budget, src_idx, fi, state)
        if hotfix_aware:
            tgt_ships = state.planets_ships[jnp.arange(B), tgt_idx]
            is_neutral = state.planets_owner[jnp.arange(B), tgt_idx] == -1
            min_send = tgt_ships + 1.0
            raw_send = FRAC_BINS[fi] * budget[jnp.arange(B), src_idx]
            hotfix_ships = jnp.where(is_neutral,
                                     jnp.minimum(jnp.maximum(raw_send, min_send),
                                                  budget[jnp.arange(B), src_idx]),
                                     raw_send)
            budget_new = budget.at[jnp.arange(B), src_idx].set(
                jnp.maximum(0.0, budget[jnp.arange(B), src_idx] - hotfix_ships))
        budget_new = jnp.where(is_stop[:, None].repeat(P, axis=1), budget, budget_new)

        # Zero out contribution if masked
        step_mask = logprob_mask[:, step_idx]  # [B]
        logp = jnp.where(step_mask, logp, 0.0)
        return (budget_new, jnp.zeros(B)), logp

    init_carry = (init_budget(state, player), jnp.zeros(B))
    (_, _), logps = jax.lax.scan(_eval_step, init_carry, jnp.arange(MAX_PAIRS))
    total_lp = jnp.transpose(logps, (1, 0)).sum(axis=1)  # [B] — sum over M
    return total_lp
