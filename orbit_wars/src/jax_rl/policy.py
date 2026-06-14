"""Multi-slot JAX policy for Phase 3.4A.

S action slots per player per step. Five heads shared across slots:
  1. act/noop  — Bernoulli
  2. source    — Categorical over planets (masked to owned + ships_left >= 1)
  3. target    — Categorical over planets (masked to active)
  4. fraction  — Categorical over 8 bins
  5. value     — Scalar state value

Sequential source budget:
  - ships_left tracked per-planet across slots within a step
  - Each slot masks sources with insufficient ships
  - If no valid sources remain, slot auto-noops

Critical invariants:
  - logprob is conditional per slot: if act=0, only logp_act(noop);
    if act=1, sum all 4 terms. Total = sum over slots.
  - entropy is conditional per slot: H(act) + P(act) * (H(src)+H(tgt)+H(frac))
    Total = sum over slots.
  - sample_actions and evaluate_actions must produce identical logprobs
    on same indices (tested with < 1e-5 tolerance)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .features import extract_planet_features, extract_global_features

FRAC_BINS = jnp.array([0.025, 0.075, 0.15, 0.275, 0.425, 0.625, 0.875, 1.0], dtype=jnp.float32)
N_FRAC_BINS = len(FRAC_BINS)
MIN_SHIPS_FOR_SOURCE = 1.0  # minimum ships for a source to be valid


# ── parameter initialization ──────────────────────────────────────────────

def _linear_init(key, in_dim, out_dim, scale=1.0):
    k1, k2 = jax.random.split(key)
    w = jax.random.normal(k1, (in_dim, out_dim), dtype=jnp.float32) * scale * jnp.sqrt(2.0 / (in_dim + out_dim))
    b = jnp.zeros((out_dim,), dtype=jnp.float32)
    return {'w': w, 'b': b}


def init_policy_params(key, hidden_size: int = 256, num_slots: int = 1):
    keys = jax.random.split(key, 10)
    h = hidden_size
    S = num_slots
    params = {
        'planet_encoder': {
            'w0': _linear_init(keys[0], 10, h)['w'],
            'b0': jnp.zeros((h,), dtype=jnp.float32),
            'w1': _linear_init(keys[1], h, h)['w'],
            'b1': jnp.zeros((h,), dtype=jnp.float32),
        },
        'global_encoder': {
            'w0': _linear_init(keys[2], 7, h)['w'],
            'b0': jnp.zeros((h,), dtype=jnp.float32),
            'w1': _linear_init(keys[3], h, h)['w'],
            'b1': jnp.zeros((h,), dtype=jnp.float32),
        },
        'slot_emb': jax.random.normal(keys[8], (S, h), dtype=jnp.float32) * 0.01,
        'act_heads': {
            'w': jax.random.normal(keys[4], (S, h, 1), dtype=jnp.float32) * 0.01,
            'b': jnp.zeros((S, 1), dtype=jnp.float32),
        },
        'source_proj': {
            'w': jax.random.normal(keys[5], (h, h), dtype=jnp.float32) * jnp.sqrt(2.0 / (h + h)),
        },
        'target_proj': {
            'w': jax.random.normal(keys[6], (h, h), dtype=jnp.float32) * jnp.sqrt(2.0 / (h + h)),
        },
        'fraction_net': {
            'w0': _linear_init(keys[7], 2 * h, h)['w'],
            'b0': jnp.zeros((h,), dtype=jnp.float32),
            'w1': jax.random.normal(jax.random.split(keys[7])[0], (h, N_FRAC_BINS), dtype=jnp.float32) * 0.01,
            'b1': jnp.zeros((N_FRAC_BINS,), dtype=jnp.float32),
        },
        'value_net': {
            'w0': _linear_init(keys[0], 2 * h, h)['w'],
            'b0': jnp.zeros((h,), dtype=jnp.float32),
            'w1': jax.random.normal(jax.random.split(keys[0])[0], (h, 1), dtype=jnp.float32) * 0.01,
            'b1': jnp.zeros((1,), dtype=jnp.float32),
        },
        'num_slots': num_slots,
    }
    return params


# ── encoding ───────────────────────────────────────────────────────────────

def _relu(x):
    return jnp.maximum(x, 0.0)


def _encode(params, planet_feats, global_feats):
    """Encode planet and global features. Returns (planet_emb, global_emb)."""
    pe = params['planet_encoder']
    x = _relu(planet_feats @ pe['w0'] + pe['b0'])
    planet_emb = _relu(x @ pe['w1'] + pe['b1'])  # [B, P, H]

    ge = params['global_encoder']
    y = _relu(global_feats @ ge['w0'] + ge['b0'])
    global_emb = _relu(y @ ge['w1'] + ge['b1'])  # [B, H]

    return planet_emb, global_emb


# ── forward pass ───────────────────────────────────────────────────────────

def _forward(params, state, player: int):
    """Full forward pass returning all logits and embeddings.

    Returns dict with keys:
      act_logit [B], src_logits [B,P], tgt_logits [B,P],
      planet_emb [B,P,H], global_emb [B,H],
      owned_mask [B,P], active_mask [B,P], value [B]
    """
    B, P = state.planets_active.shape
    H = params['planet_encoder']['w1'].shape[-1]

    planet_feats = extract_planet_features(state)
    global_feats = extract_global_features(state, player)
    planet_emb, global_emb = _encode(params, planet_feats, global_feats)

    # Per-slot act logits via slot embeddings
    S = params['slot_emb'].shape[0]
    slot_global_emb = global_emb[:, None, :] + params['slot_emb'][None, :, :]  # [B, S, H]
    # einsum avoids @ batch-broadcast confusing B and S dims
    act_logits = jnp.einsum('bsh,sho->bs', slot_global_emb, params['act_heads']['w']) + params['act_heads']['b'].squeeze(-1)  # [B, S]
    act_logit = act_logits[:, 0]  # [B] backward compat

    # Source logits: bilinear form, masked to owned planets (shared across slots)
    src_query = global_emb @ params['source_proj']['w']  # [B, H]
    src_logits = (src_query[:, None, :] @ planet_emb.transpose(0, 2, 1)).squeeze(1)  # [B, P]
    src_logits = src_logits / jnp.sqrt(float(H))

    owned_mask = (state.planets_owner == player) & state.planets_active
    src_logits = jnp.where(owned_mask, src_logits, -1e9)

    # Target logits: bilinear form, masked to active planets
    tgt_query = global_emb @ params['target_proj']['w']  # [B, H]
    tgt_logits = (tgt_query[:, None, :] @ planet_emb.transpose(0, 2, 1)).squeeze(1)  # [B, P]
    tgt_logits = tgt_logits / jnp.sqrt(float(H))

    active_mask = state.planets_active
    tgt_logits = jnp.where(active_mask, tgt_logits, -1e9)

    # Value head: global + pooled planets
    pooled = planet_emb.mean(axis=1)  # [B, H]
    val_input = jnp.concatenate([global_emb, pooled], axis=-1)  # [B, 2H]
    vn = params['value_net']
    val_hidden = _relu(val_input @ vn['w0'] + vn['b0'])
    value = (val_hidden @ vn['w1'] + vn['b1']).squeeze(-1)  # [B]

    return {
        'act_logit': act_logit,
        'act_logits': act_logits,  # [B, S] per-slot
        'src_logits': src_logits,
        'tgt_logits': tgt_logits,
        'planet_emb': planet_emb,
        'global_emb': global_emb,
        'owned_mask': owned_mask,
        'active_mask': active_mask,
        'value': value,
    }


# ── action info ────────────────────────────────────────────────────────────

ActionInfo = tuple  # Can be [B] or [B,S] depending on num_slots


# ── source budget ──────────────────────────────────────────────────────────

def _init_ships_left(state, player: int):
    """Initialize ships_left from state planets owned by player."""
    owned = (state.planets_owner == player) & state.planets_active
    return jnp.where(owned, state.planets_ships, 0.0)  # [B, P]


def _source_logits_for_slot(params, fwd, slot_idx, source_mask):
    if "source_heads" not in params:
        return jnp.where(source_mask, fwd["src_logits"], -1e9)
    H = fwd["planet_emb"].shape[-1]
    slot_global = fwd["global_emb"] + params["slot_emb"][slot_idx]
    query = slot_global @ params["source_heads"]["w"][slot_idx]
    logits = (query[:, None, :] * fwd["planet_emb"]).sum(axis=-1) / jnp.sqrt(float(H))
    return jnp.where(source_mask, logits, -1e9)


def _build_source_mask(ships_left, owned_mask):
    """Valid sources: owned, active, and have >= MIN_SHIPS_FOR_SOURCE remaining."""
    return owned_mask & (ships_left >= MIN_SHIPS_FOR_SOURCE)


def _get_planet_fields(state):
    """Extract planet coordinate/id fields needed for action construction."""
    P = state.planets_active.shape[1]
    B = state.planets_active.shape[0]
    try:
        return {
            'planets_id': state.planets_id,
            'planets_x': state.planets_x,
            'planets_y': state.planets_y,
            'planets_ships': state.planets_ships,
        }
    except AttributeError:
        return {
            'planets_id': jnp.arange(P)[None, :].repeat(B, axis=0),
            'planets_x': jnp.zeros((B, P)),
            'planets_y': jnp.zeros((B, P)),
            'planets_ships': jnp.ones((B, P)) * 100.0,
        }


# ── per-slot sampling (used within scan) ───────────────────────────────────

def _per_slot_sample(carry, _xs):
    """Sample one slot's action given current ships_left budget.

    carry: (key, ships_left, fwd, params, used_src_mask, used_tgt_mask, slot_idx)

    Returns:
      new_carry, (action [B,3], log_prob [B], entropy [B], slot_info, slot_diag)
    """
    key, ships_left, fwd, params, used_src_mask, used_tgt_mask, slot_idx = carry
    B = ships_left.shape[0]
    P = ships_left.shape[1]
    k1, k2, k3, k4, key_next = jax.random.split(key, 5)
    eps = 1e-8

    # Source logits with budget mask + dedup (don't re-use sources from earlier slots)
    source_mask = _build_source_mask(ships_left, fwd['owned_mask']) & jnp.logical_not(used_src_mask)
    src_logits_masked = _source_logits_for_slot(params, fwd, slot_idx, source_mask)
    src_log_probs = jax.nn.log_softmax(src_logits_masked)
    src_probs = jax.nn.softmax(src_logits_masked)

    # Any valid source?
    any_valid_src = source_mask.any(axis=-1)  # [B]

    # Act (per-slot logit)
    act_logit = jnp.take(fwd['act_logits'], slot_idx, axis=1)  # [B]
    act_prob = jax.nn.sigmoid(act_logit)
    act_sample = jax.random.bernoulli(k1, act_prob).astype(jnp.bool_)
    act = act_sample & any_valid_src  # force noop if no valid sources

    # Binary entropy
    ent_act = -(act_prob * jnp.log(act_prob + eps) + (1.0 - act_prob) * jnp.log(1.0 - act_prob + eps))

    # Source
    src_idx = jax.random.categorical(k2, src_logits_masked)  # [B]
    ent_src = -(src_probs * src_log_probs).sum(axis=-1)  # [B]

    # Target
    tgt_log_probs = jax.nn.log_softmax(fwd['tgt_logits'])
    tgt_probs = jax.nn.softmax(fwd['tgt_logits'])
    tgt_idx = jax.random.categorical(k3, fwd['tgt_logits'])  # [B]
    ent_tgt = -(tgt_probs * tgt_log_probs).sum(axis=-1)  # [B]

    # Fraction (depends on source)
    planet_emb = fwd['planet_emb']
    src_emb = planet_emb[jnp.arange(B), src_idx]  # [B, H]
    frac_input = jnp.concatenate([fwd['global_emb'], src_emb], axis=-1)  # [B, 2H]
    fn = params['fraction_net']
    frac_hidden = _relu(frac_input @ fn['w0'] + fn['b0'])
    frac_logits = frac_hidden @ fn['w1'] + fn['b1']  # [B, 8]
    frac_log_probs = jax.nn.log_softmax(frac_logits)
    frac_probs = jax.nn.softmax(frac_logits)
    frac_idx = jax.random.categorical(k4, frac_logits)  # [B]
    ent_frac = -(frac_probs * frac_log_probs).sum(axis=-1)  # [B]

    # ── Build action tensor [B, 3] ──
    src_id = jnp.take_along_axis(
        fwd.get('planets_id', jnp.arange(P)[None, :].repeat(B, axis=0)),
        src_idx[:, None], axis=-1,
    )[:, 0]
    src_x = jnp.take_along_axis(
        fwd.get('planets_x', jnp.zeros_like(ships_left)),
        src_idx[:, None], axis=-1,
    )[:, 0]
    src_y = jnp.take_along_axis(
        fwd.get('planets_y', jnp.zeros_like(ships_left)),
        src_idx[:, None], axis=-1,
    )[:, 0]
    src_ships_current = jnp.take_along_axis(ships_left, src_idx[:, None], axis=-1)[:, 0]

    tgt_x = jnp.take_along_axis(
        fwd.get('planets_x', jnp.zeros_like(ships_left)),
        tgt_idx[:, None], axis=-1,
    )[:, 0]
    tgt_y = jnp.take_along_axis(
        fwd.get('planets_y', jnp.zeros_like(ships_left)),
        tgt_idx[:, None], axis=-1,
    )[:, 0]

    if "angle_heads" in params:
        angle = _angle_from_head(params, fwd, slot_idx, src_emb)
    else:
        angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
    frac_val = FRAC_BINS[frac_idx]
    ships = frac_val * src_ships_current

    act_f = act.astype(jnp.float32)
    from_id = jnp.where(act, src_id.astype(jnp.float32), -1.0)
    angle_out = jnp.where(act, angle, 0.0)
    ships_out = jnp.where(act, ships, 0.0)

    action_slot = jnp.stack([from_id, angle_out, ships_out], axis=-1)  # [B, 3]

    # ── Deduct ships ──
    ships_deducted = jnp.where(act, ships, 0.0)
    ships_left_new = ships_left.at[jnp.arange(B), src_idx].set(
        jnp.maximum(0.0, ships_left[jnp.arange(B), src_idx] - ships_deducted)
    )

    # ── Conditional logprob ──
    logp_act_val = jnp.where(act, jnp.log(act_prob + eps), jnp.log(1.0 - act_prob + eps))
    logp_src_val = src_log_probs[jnp.arange(B), src_idx]
    logp_tgt_val = tgt_log_probs[jnp.arange(B), tgt_idx]
    logp_frac_val = frac_log_probs[jnp.arange(B), frac_idx]

    decision_log_prob = jnp.where(
        act,
        logp_act_val + logp_src_val + logp_tgt_val + logp_frac_val,
        logp_act_val,
    )
    log_prob = jnp.where(any_valid_src, decision_log_prob, 0.0)

    # ── Conditional entropy ──
    entropy = jnp.where(any_valid_src, ent_act + act_prob * (ent_src + ent_tgt + ent_frac), 0.0)

    # ── Per-slot info ──
    slot_info = (act, src_idx, tgt_idx, frac_idx)

    # ── Diagnostics ──
    src_overuse = (ships_left[jnp.arange(B), src_idx] - ships_deducted) < 0.0
    dup_src = used_src_mask[jnp.arange(B), src_idx]  # [B]
    dup_tgt = used_tgt_mask[jnp.arange(B), tgt_idx]  # [B]
    has_valid = any_valid_src

    slot_diag = (has_valid, src_overuse, dup_src, dup_tgt, log_prob)

    # Update used masks
    used_src_mask_new = used_src_mask.at[jnp.arange(B), src_idx].set(
        used_src_mask[jnp.arange(B), src_idx] | act
    )
    used_tgt_mask_new = used_tgt_mask.at[jnp.arange(B), tgt_idx].set(
        used_tgt_mask[jnp.arange(B), tgt_idx] | act
    )

    new_carry = (key_next, ships_left_new, fwd, params, used_src_mask_new, used_tgt_mask_new, slot_idx + 1)
    return new_carry, (action_slot, log_prob, entropy, slot_info, slot_diag)


# ── per-slot evaluation (used within scan for PPO update) ──────────────────

def _per_slot_eval(carry, slot_data):
    """Evaluate one slot's logprob/entropy from stored action indices.

    carry: (ships_left, fwd, params, used_src_mask, used_tgt_mask, slot_idx)
    slot_data: (act [B], src_idx [B], tgt_idx [B], frac_idx [B])

    Returns:
      new_carry, (log_prob [B], entropy [B], slot_diag)
    """
    ships_left, fwd, params, used_src_mask, used_tgt_mask, slot_idx = carry
    act, src_idx, tgt_idx, frac_idx = slot_data
    B = ships_left.shape[0]
    P = ships_left.shape[1]
    eps = 1e-8

    # Recompute source mask from current ships_left + dedup
    source_mask = _build_source_mask(ships_left, fwd['owned_mask']) & jnp.logical_not(used_src_mask)
    src_logits_masked = _source_logits_for_slot(params, fwd, slot_idx, source_mask)
    src_log_probs = jax.nn.log_softmax(src_logits_masked)
    src_probs = jax.nn.softmax(src_logits_masked)

    # Act (per-slot logit)
    act_prob = jax.nn.sigmoid(jnp.take(fwd['act_logits'], slot_idx, axis=1))  # [B]
    ent_act = -(act_prob * jnp.log(act_prob + eps) + (1.0 - act_prob) * jnp.log(1.0 - act_prob + eps))

    # Source entropy (from budget-masked distribution)
    ent_src = -(src_probs * src_log_probs).sum(axis=-1)

    # Target
    tgt_log_probs = jax.nn.log_softmax(fwd['tgt_logits'])
    tgt_probs = jax.nn.softmax(fwd['tgt_logits'])
    ent_tgt = -(tgt_probs * tgt_log_probs).sum(axis=-1)

    # Fraction
    planet_emb = fwd['planet_emb']
    src_emb = planet_emb[jnp.arange(B), src_idx]
    frac_input = jnp.concatenate([fwd['global_emb'], src_emb], axis=-1)
    fn = params['fraction_net']
    frac_hidden = _relu(frac_input @ fn['w0'] + fn['b0'])
    frac_logits = frac_hidden @ fn['w1'] + fn['b1']
    frac_log_probs = jax.nn.log_softmax(frac_logits)
    frac_probs = jax.nn.softmax(frac_logits)
    ent_frac = -(frac_probs * frac_log_probs).sum(axis=-1)

    # Reconstruct ships deduction (use current ships_left, not original state)
    ships_current = jnp.take_along_axis(ships_left, src_idx[:, None], axis=-1)[:, 0]
    frac_val = FRAC_BINS[frac_idx]
    ships_launched = frac_val * ships_current
    ships_deducted = jnp.where(act, ships_launched, 0.0)
    ships_left_new = ships_left.at[jnp.arange(B), src_idx].set(
        jnp.maximum(0.0, ships_left[jnp.arange(B), src_idx] - ships_deducted)
    )

    # Conditional logprob
    logp_act_val = jnp.where(act, jnp.log(act_prob + eps), jnp.log(1.0 - act_prob + eps))
    logp_src_val = src_log_probs[jnp.arange(B), src_idx]
    logp_tgt_val = tgt_log_probs[jnp.arange(B), tgt_idx]
    logp_frac_val = frac_log_probs[jnp.arange(B), frac_idx]

    decision_log_prob = jnp.where(
        act,
        logp_act_val + logp_src_val + logp_tgt_val + logp_frac_val,
        logp_act_val,
    )
    has_valid = source_mask.any(axis=-1)
    log_prob = jnp.where(has_valid, decision_log_prob, 0.0)

    # Conditional entropy
    entropy = jnp.where(has_valid, ent_act + act_prob * (ent_src + ent_tgt + ent_frac), 0.0)

    # Diagnostics
    src_overuse = (ships_left[jnp.arange(B), src_idx] - ships_deducted) < 0.0
    dup_src = used_src_mask[jnp.arange(B), src_idx]
    dup_tgt = used_tgt_mask[jnp.arange(B), tgt_idx]

    slot_diag = (has_valid, src_overuse, dup_src, dup_tgt, log_prob)

    # Update used masks
    used_src_mask_new = used_src_mask.at[jnp.arange(B), src_idx].set(
        used_src_mask[jnp.arange(B), src_idx] | act
    )
    used_tgt_mask_new = used_tgt_mask.at[jnp.arange(B), tgt_idx].set(
        used_tgt_mask[jnp.arange(B), tgt_idx] | act
    )

    new_carry = (ships_left_new, fwd, params, used_src_mask_new, used_tgt_mask_new, slot_idx + 1)
    return new_carry, (log_prob, entropy, slot_diag)


# ── helpers ────────────────────────────────────────────────────────────────

def _get_num_slots(params):
    if isinstance(params, dict) and 'slot_emb' in params:
        return params['slot_emb'].shape[0]
    if isinstance(params, dict) and 'num_slots' in params:
        return int(params['num_slots'])
    return 1


def _angle_from_head(params, fwd, slot_idx, src_emb=None):
    ah = params["angle_heads"]
    slot_global = fwd["global_emb"] + params["slot_emb"][slot_idx]
    w = ah["w"][slot_idx]
    if w.shape[0] == slot_global.shape[-1]:
        angle_input = slot_global
    else:
        if src_emb is None:
            raise ValueError("source-conditioned angle head requires src_emb")
        angle_input = jnp.concatenate([slot_global, src_emb], axis=-1)
    angle_logits = angle_input @ w + ah["b"][slot_idx]
    angle_idx = jnp.argmax(angle_logits, axis=-1)
    angle = (angle_idx.astype(jnp.float32) + 0.5) * (2.0 * jnp.pi / angle_logits.shape[-1])
    return jnp.where(angle > jnp.pi, angle - 2.0 * jnp.pi, angle)


# ── sample_actions ─────────────────────────────────────────────────────────

def sample_actions(params, state, player: int, key):
    """Sample actions, returning (actions, log_probs, values, entropy, info).

    Multi-slot: uses jax.lax.scan over S slots with sequential source budget.

    Returns:
      actions:    [B, S, 3]  (from_id, angle, ships)
      log_probs:  [B]        total logprob across all slots
      values:     [B]        state value
      entropy:    [B]        total conditional entropy across all slots
      info:       (act [B,S], src_idx [B,S], tgt_idx [B,S], frac_idx [B,S], diag_dict)
    """
    num_slots = _get_num_slots(params)
    fwd = _forward(params, state, player)
    pf = _get_planet_fields(state)
    fwd = {**fwd, **pf}

    B = state.step.shape[0]
    P = state.planets_active.shape[1]
    eps = 1e-8

    if num_slots == 1:
        # Fast path: original single-slot logic
        k1, k2, k3, k4 = jax.random.split(key, 4)

        act_logit = fwd['act_logits'][:, 0]
        act_prob = jax.nn.sigmoid(act_logit)
        act = jax.random.bernoulli(k1, act_prob).astype(jnp.bool_)

        ent_act = -(act_prob * jnp.log(act_prob + eps) + (1.0 - act_prob) * jnp.log(1.0 - act_prob + eps))

        src_log_probs = jax.nn.log_softmax(fwd['src_logits'])
        src_probs = jax.nn.softmax(fwd['src_logits'])
        src_idx = jax.random.categorical(k2, fwd['src_logits'])
        ent_src = -(src_probs * src_log_probs).sum(axis=-1)

        tgt_log_probs = jax.nn.log_softmax(fwd['tgt_logits'])
        tgt_probs = jax.nn.softmax(fwd['tgt_logits'])
        tgt_idx = jax.random.categorical(k3, fwd['tgt_logits'])
        ent_tgt = -(tgt_probs * tgt_log_probs).sum(axis=-1)

        planet_emb = fwd['planet_emb']
        src_emb = planet_emb[jnp.arange(B), src_idx]
        frac_input = jnp.concatenate([fwd['global_emb'], src_emb], axis=-1)
        fn = params['fraction_net']
        frac_hidden = _relu(frac_input @ fn['w0'] + fn['b0'])
        frac_logits = frac_hidden @ fn['w1'] + fn['b1']
        frac_log_probs = jax.nn.log_softmax(frac_logits)
        frac_probs = jax.nn.softmax(frac_logits)
        frac_idx = jax.random.categorical(k4, frac_logits)
        ent_frac = -(frac_probs * frac_log_probs).sum(axis=-1)

        src_id = jnp.take_along_axis(fwd['planets_id'], src_idx[:, None], axis=-1)[:, 0]
        src_x = jnp.take_along_axis(fwd['planets_x'], src_idx[:, None], axis=-1)[:, 0]
        src_y = jnp.take_along_axis(fwd['planets_y'], src_idx[:, None], axis=-1)[:, 0]
        src_ships = jnp.take_along_axis(fwd['planets_ships'], src_idx[:, None], axis=-1)[:, 0]

        tgt_x = jnp.take_along_axis(fwd['planets_x'], tgt_idx[:, None], axis=-1)[:, 0]
        tgt_y = jnp.take_along_axis(fwd['planets_y'], tgt_idx[:, None], axis=-1)[:, 0]

        if "angle_heads" in params:
            angle = _angle_from_head(params, fwd, 0, src_emb)
        else:
            angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
        frac_val = FRAC_BINS[frac_idx]
        ships = frac_val * src_ships

        act_f = act.astype(jnp.float32)
        from_id = jnp.where(act, src_id.astype(jnp.float32), -1.0)
        angle_out = jnp.where(act, angle, 0.0)
        ships_out = jnp.where(act, ships, 0.0)

        actions = jnp.stack([from_id, angle_out, ships_out], axis=-1)[:, None, :]  # [B, 1, 3]

        logp_act_val = jnp.where(act, jnp.log(act_prob + eps), jnp.log(1.0 - act_prob + eps))
        logp_src_val = src_log_probs[jnp.arange(B), src_idx]
        logp_tgt_val = tgt_log_probs[jnp.arange(B), tgt_idx]
        logp_frac_val = frac_log_probs[jnp.arange(B), frac_idx]

        log_probs = jnp.where(
            act, logp_act_val + logp_src_val + logp_tgt_val + logp_frac_val, logp_act_val,
        )
        entropy = ent_act + act_prob * (ent_src + ent_tgt + ent_frac)

        info = (
            act[:, None], src_idx[:, None], tgt_idx[:, None], frac_idx[:, None],
            {
                'duplicate_source_rate': jnp.zeros(B),
                'duplicate_target_rate': jnp.zeros(B),
                'source_overuse_rate': jnp.zeros(B),
                'invalid_slot_rate': jnp.zeros(B),
                'avg_launches_per_step': act_f,
                'noop_slots_per_step': 1.0 - act_f,
                # Per-slot (S=1: single slot)
                'act_per_slot': act_f[:, None],                     # [B, 1]
                'has_valid_per_slot': jnp.ones((B, 1), dtype=jnp.bool_),
                'dup_src_per_slot': jnp.zeros((B, 1), dtype=jnp.bool_),
                'dup_tgt_per_slot': jnp.zeros((B, 1), dtype=jnp.bool_),
                'overuse_per_slot': jnp.zeros((B, 1), dtype=jnp.bool_),
                'slot_log_probs': log_probs[:, None],
            }
        )
        return actions, log_probs, fwd['value'], entropy, info

    # ── Multi-slot path (S > 1) ──
    S = num_slots
    ships_left = _init_ships_left(state, player)
    used_src_init = jnp.zeros((B, P), dtype=jnp.bool_)
    used_tgt_init = jnp.zeros((B, P), dtype=jnp.bool_)

    carry_init = (key, ships_left, fwd, params, used_src_init, used_tgt_init, 0)
    _, (actions_list, logp_list, ent_list, info_list, diag_list) = jax.lax.scan(
        _per_slot_sample, carry_init, None, length=S,
    )

    # actions_list: [S, B, 3] -> [B, S, 3]
    actions = jnp.transpose(actions_list, (1, 0, 2))
    log_probs = logp_list.sum(axis=0)  # [B]
    entropy = ent_list.sum(axis=0)     # [B]

    # info_list: 4 fields of [S, B] each
    act_info = jnp.transpose(info_list[0].astype(jnp.bool_), (1, 0))    # [B, S]
    src_info = jnp.transpose(info_list[1], (1, 0))                       # [B, S]
    tgt_info = jnp.transpose(info_list[2], (1, 0))                       # [B, S]
    frac_info = jnp.transpose(info_list[3], (1, 0))                      # [B, S]

    # diag_list: 5 fields of [S, B] each
    has_valid = jnp.transpose(diag_list[0], (1, 0))     # [B, S]
    src_overuse = jnp.transpose(diag_list[1], (1, 0))   # [B, S]
    dup_src = jnp.transpose(diag_list[2], (1, 0))        # [B, S]
    dup_tgt = jnp.transpose(diag_list[3], (1, 0))        # [B, S]
    slot_log_probs = jnp.transpose(diag_list[4], (1, 0)) # [B, S]

    launches_per_step = act_info.astype(jnp.float32).sum(axis=-1)  # [B]
    noop_slots = S - launches_per_step

    diag = {
        'duplicate_source_rate': dup_src.astype(jnp.float32).mean(axis=-1),
        'duplicate_target_rate': dup_tgt.astype(jnp.float32).mean(axis=-1),
        'source_overuse_rate': src_overuse.astype(jnp.float32).mean(axis=-1),
        'invalid_slot_rate': (~has_valid).astype(jnp.float32).mean(axis=-1),
        'avg_launches_per_step': launches_per_step,
        'noop_slots_per_step': noop_slots,
        # Per-slot raw data (for slot diagnostics)
        'act_per_slot': act_info.astype(jnp.float32),      # [B, S]
        'has_valid_per_slot': has_valid,                     # [B, S] bool
        'dup_src_per_slot': dup_src,                         # [B, S] bool
        'dup_tgt_per_slot': dup_tgt,                         # [B, S] bool
        'overuse_per_slot': src_overuse,                     # [B, S] bool
        'slot_log_probs': slot_log_probs,                    # [B, S]
    }

    info = (act_info, src_info, tgt_info, frac_info, diag)
    return actions, log_probs, fwd['value'], entropy, info


def deterministic_actions_with_info(params, state, player: int, act_threshold: float = 0.5):
    """Greedy policy actions and discrete indices for deployment/BC evaluation."""
    num_slots = _get_num_slots(params)
    fwd = _forward(params, state, player)
    pf = _get_planet_fields(state)
    fwd = {**fwd, **pf}

    B = state.step.shape[0]
    P = state.planets_active.shape[1]

    def _slot(carry, slot_idx):
        ships_left, used_src_mask = carry
        source_mask = _build_source_mask(ships_left, fwd['owned_mask']) & jnp.logical_not(used_src_mask)
        any_valid = source_mask.any(axis=-1)
        src_logits = _source_logits_for_slot(params, fwd, slot_idx, source_mask)
        src_idx = jnp.argmax(src_logits, axis=-1)

        tgt_idx = jnp.argmax(fwd['tgt_logits'], axis=-1)

        planet_emb = fwd['planet_emb']
        src_emb = planet_emb[jnp.arange(B), src_idx]
        frac_input = jnp.concatenate([fwd['global_emb'], src_emb], axis=-1)
        fn = params['fraction_net']
        frac_hidden = _relu(frac_input @ fn['w0'] + fn['b0'])
        frac_logits = frac_hidden @ fn['w1'] + fn['b1']
        frac_idx = jnp.argmax(frac_logits, axis=-1)

        act_prob = jax.nn.sigmoid(jnp.take(fwd['act_logits'], slot_idx, axis=1))
        act = (act_prob >= act_threshold) & any_valid

        src_id = jnp.take_along_axis(fwd['planets_id'], src_idx[:, None], axis=-1)[:, 0]
        src_x = jnp.take_along_axis(fwd['planets_x'], src_idx[:, None], axis=-1)[:, 0]
        src_y = jnp.take_along_axis(fwd['planets_y'], src_idx[:, None], axis=-1)[:, 0]
        src_ships = jnp.take_along_axis(ships_left, src_idx[:, None], axis=-1)[:, 0]
        tgt_x = jnp.take_along_axis(fwd['planets_x'], tgt_idx[:, None], axis=-1)[:, 0]
        tgt_y = jnp.take_along_axis(fwd['planets_y'], tgt_idx[:, None], axis=-1)[:, 0]
        if "angle_heads" in params:
            angle = _angle_from_head(params, fwd, slot_idx, src_emb)
        else:
            angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
        ships = FRAC_BINS[frac_idx] * src_ships

        action = jnp.stack([
            jnp.where(act, src_id.astype(jnp.float32), -1.0),
            jnp.where(act, angle, 0.0),
            jnp.where(act, ships, 0.0),
        ], axis=-1)

        ships_left_new = ships_left.at[jnp.arange(B), src_idx].set(
            jnp.maximum(0.0, ships_left[jnp.arange(B), src_idx] - jnp.where(act, ships, 0.0))
        )
        used_src_new = used_src_mask.at[jnp.arange(B), src_idx].set(
            used_src_mask[jnp.arange(B), src_idx] | act
        )
        return (ships_left_new, used_src_new), action

    ships_left0 = _init_ships_left(state, player)
    used_src0 = jnp.zeros((B, P), dtype=jnp.bool_)
    def _slot_with_info(carry, slot_idx):
        new_carry, action = _slot(carry, slot_idx)
        ships_left, used_src_mask = carry
        source_mask = _build_source_mask(ships_left, fwd['owned_mask']) & jnp.logical_not(used_src_mask)
        any_valid = source_mask.any(axis=-1)
        src_logits = _source_logits_for_slot(params, fwd, slot_idx, source_mask)
        src_idx = jnp.argmax(src_logits, axis=-1)
        tgt_idx = jnp.argmax(fwd['tgt_logits'], axis=-1)
        planet_emb = fwd['planet_emb']
        src_emb = planet_emb[jnp.arange(B), src_idx]
        frac_input = jnp.concatenate([fwd['global_emb'], src_emb], axis=-1)
        fn = params['fraction_net']
        frac_hidden = _relu(frac_input @ fn['w0'] + fn['b0'])
        frac_logits = frac_hidden @ fn['w1'] + fn['b1']
        frac_idx = jnp.argmax(frac_logits, axis=-1)
        act_prob = jax.nn.sigmoid(jnp.take(fwd['act_logits'], slot_idx, axis=1))
        act = (act_prob >= act_threshold) & any_valid
        return new_carry, (action, act, src_idx, tgt_idx, frac_idx)

    (_, _), (acts, act_i, src_i, tgt_i, frac_i) = jax.lax.scan(
        _slot_with_info, (ships_left0, used_src0), jnp.arange(num_slots)
    )
    return (
        jnp.transpose(acts, (1, 0, 2)),
        jnp.transpose(act_i, (1, 0)),
        jnp.transpose(src_i, (1, 0)),
        jnp.transpose(tgt_i, (1, 0)),
        jnp.transpose(frac_i, (1, 0)),
    )


def deterministic_actions(params, state, player: int, act_threshold: float = 0.5):
    """Greedy policy actions for deployment/BC evaluation."""
    return deterministic_actions_with_info(params, state, player, act_threshold)[0]


# ── top-K decode ────────────────────────────────────────────────────────────

def topk_actions_with_info(params, state, player: int, top_k: int = 2,
                           adaptive: bool = False):
    """Top-K greedy decode: force top-K slots (by act_prob) to launch.

    Unlike deterministic_actions which uses a per-slot act_threshold,
    this globally ranks all slots by act_prob and activates the top K.

    Args:
        top_k: Fixed number of slots to activate (ignored if adaptive=True).
        adaptive: If True, K = min(owned_planet_count, num_slots).

    Returns:
        actions [B,S,3], act [B,S], src_idx [B,S], tgt_idx [B,S], frac_idx [B,S]
    """
    num_slots = _get_num_slots(params)
    fwd = _forward(params, state, player)
    pf = _get_planet_fields(state)
    fwd = {**fwd, **pf}

    B = state.step.shape[0]
    P = state.planets_active.shape[1]

    act_probs = jax.nn.sigmoid(fwd['act_logits'])  # [B, S]

    if adaptive:
        num_owned = fwd['owned_mask'].sum(axis=-1).astype(jnp.int32)
        k_per_batch = jnp.clip(num_owned, 1, num_slots)  # [B]
    else:
        k_per_batch = jnp.full((B,), top_k, dtype=jnp.int32)

    # Per-batch slot ranking: rank 0 = highest act_prob
    rank = jnp.argsort(jnp.argsort(-act_probs, axis=-1), axis=-1)  # [B, S]
    selected = rank < k_per_batch[:, None]  # [B, S]

    ships_left0 = _init_ships_left(state, player)
    used_src0 = jnp.zeros((B, P), dtype=jnp.bool_)

    def _slot(carry, slot_idx):
        ships_left, used_src_mask = carry
        source_mask = (_build_source_mask(ships_left, fwd['owned_mask'])
                       & jnp.logical_not(used_src_mask))
        any_valid = source_mask.any(axis=-1)

        src_logits = _source_logits_for_slot(params, fwd, slot_idx, source_mask)
        src_idx = jnp.argmax(src_logits, axis=-1)

        tgt_idx = jnp.argmax(fwd['tgt_logits'], axis=-1)

        planet_emb = fwd['planet_emb']
        src_emb = planet_emb[jnp.arange(B), src_idx]
        frac_input = jnp.concatenate([fwd['global_emb'], src_emb], axis=-1)
        fn = params['fraction_net']
        frac_hidden = _relu(frac_input @ fn['w0'] + fn['b0'])
        frac_logits = frac_hidden @ fn['w1'] + fn['b1']
        frac_idx = jnp.argmax(frac_logits, axis=-1)

        slot_is_selected = jnp.take(selected, slot_idx, axis=1)  # [B]
        act = slot_is_selected & any_valid

        src_id = jnp.take_along_axis(fwd['planets_id'], src_idx[:, None], axis=-1)[:, 0]
        src_x = jnp.take_along_axis(fwd['planets_x'], src_idx[:, None], axis=-1)[:, 0]
        src_y = jnp.take_along_axis(fwd['planets_y'], src_idx[:, None], axis=-1)[:, 0]
        src_ships = jnp.take_along_axis(ships_left, src_idx[:, None], axis=-1)[:, 0]
        tgt_x = jnp.take_along_axis(fwd['planets_x'], tgt_idx[:, None], axis=-1)[:, 0]
        tgt_y = jnp.take_along_axis(fwd['planets_y'], tgt_idx[:, None], axis=-1)[:, 0]
        if "angle_heads" in params:
            angle = _angle_from_head(params, fwd, slot_idx, src_emb)
        else:
            angle = jnp.arctan2(tgt_y - src_y, tgt_x - src_x)
        ships = FRAC_BINS[frac_idx] * src_ships

        action = jnp.stack([
            jnp.where(act, src_id.astype(jnp.float32), -1.0),
            jnp.where(act, angle, 0.0),
            jnp.where(act, ships, 0.0),
        ], axis=-1)

        ships_left_new = ships_left.at[jnp.arange(B), src_idx].set(
            jnp.maximum(0.0, ships_left[jnp.arange(B), src_idx]
                        - jnp.where(act, ships, 0.0))
        )
        used_src_new = used_src_mask.at[jnp.arange(B), src_idx].set(
            used_src_mask[jnp.arange(B), src_idx] | act
        )
        return (ships_left_new, used_src_new), action

    def _slot_with_info(carry, slot_idx):
        new_carry, action = _slot(carry, slot_idx)
        ships_left, used_src_mask = carry
        source_mask = (_build_source_mask(ships_left, fwd['owned_mask'])
                       & jnp.logical_not(used_src_mask))
        any_valid = source_mask.any(axis=-1)
        src_logits = _source_logits_for_slot(params, fwd, slot_idx, source_mask)
        src_idx = jnp.argmax(src_logits, axis=-1)
        tgt_idx = jnp.argmax(fwd['tgt_logits'], axis=-1)
        planet_emb = fwd['planet_emb']
        src_emb = planet_emb[jnp.arange(B), src_idx]
        frac_input = jnp.concatenate([fwd['global_emb'], src_emb], axis=-1)
        fn = params['fraction_net']
        frac_hidden = _relu(frac_input @ fn['w0'] + fn['b0'])
        frac_logits = frac_hidden @ fn['w1'] + fn['b1']
        frac_idx = jnp.argmax(frac_logits, axis=-1)
        slot_is_selected = jnp.take(selected, slot_idx, axis=1)
        act = slot_is_selected & any_valid
        return new_carry, (action, act, src_idx, tgt_idx, frac_idx)

    (_, _), (acts, act_i, src_i, tgt_i, frac_i) = jax.lax.scan(
        _slot_with_info, (ships_left0, used_src0), jnp.arange(num_slots)
    )
    return (
        jnp.transpose(acts, (1, 0, 2)),
        jnp.transpose(act_i, (1, 0)),
        jnp.transpose(src_i, (1, 0)),
        jnp.transpose(tgt_i, (1, 0)),
        jnp.transpose(frac_i, (1, 0)),
    )


def topk_actions(params, state, player: int, top_k: int = 2,
                 adaptive: bool = False):
    """Top-K decode: force top-K slots to launch. See topk_actions_with_info."""
    return topk_actions_with_info(params, state, player, top_k, adaptive)[0]


# ── evaluate_actions ───────────────────────────────────────────────────────

def evaluate_actions(params, state, player: int, action_info):
    """Recompute log_probs and entropy for given action indices.

    Must match sample_actions exactly (tested with < 1e-5 tolerance).

    Accepts both:
      - Old format: (act [B], src_idx [B], tgt_idx [B], frac_idx [B])
      - New format: (act [B,S], src_idx [B,S], tgt_idx [B,S], frac_idx [B,S], diag_dict)

    Returns (log_probs [B], values [B], entropy [B]).
    """
    num_slots = _get_num_slots(params)
    fwd = _forward(params, state, player)
    pf = _get_planet_fields(state)
    fwd = {**fwd, **pf}

    B = state.step.shape[0]
    P = state.planets_active.shape[1]
    eps = 1e-8

    first_elem = action_info[0]
    is_multislot = (first_elem.ndim == 2)

    if not is_multislot:
        # Old single-slot format
        act, src_idx, tgt_idx, frac_idx = action_info[:4]

        act_prob = jax.nn.sigmoid(fwd['act_logits'][:, 0])
        ent_act = -(act_prob * jnp.log(act_prob + eps) + (1.0 - act_prob) * jnp.log(1.0 - act_prob + eps))

        src_log_probs = jax.nn.log_softmax(fwd['src_logits'])
        src_probs = jax.nn.softmax(fwd['src_logits'])
        ent_src = -(src_probs * src_log_probs).sum(axis=-1)

        tgt_log_probs = jax.nn.log_softmax(fwd['tgt_logits'])
        tgt_probs = jax.nn.softmax(fwd['tgt_logits'])
        ent_tgt = -(tgt_probs * tgt_log_probs).sum(axis=-1)

        planet_emb = fwd['planet_emb']
        src_emb = planet_emb[jnp.arange(B), src_idx]
        frac_input = jnp.concatenate([fwd['global_emb'], src_emb], axis=-1)
        fn = params['fraction_net']
        frac_hidden = _relu(frac_input @ fn['w0'] + fn['b0'])
        frac_logits = frac_hidden @ fn['w1'] + fn['b1']
        frac_log_probs = jax.nn.log_softmax(frac_logits)
        frac_probs = jax.nn.softmax(frac_logits)
        ent_frac = -(frac_probs * frac_log_probs).sum(axis=-1)

        logp_act_val = jnp.where(act, jnp.log(act_prob + eps), jnp.log(1.0 - act_prob + eps))
        logp_src_val = src_log_probs[jnp.arange(B), src_idx]
        logp_tgt_val = tgt_log_probs[jnp.arange(B), tgt_idx]
        logp_frac_val = frac_log_probs[jnp.arange(B), frac_idx]

        log_probs = jnp.where(
            act, logp_act_val + logp_src_val + logp_tgt_val + logp_frac_val, logp_act_val,
        )
        entropy = ent_act + act_prob * (ent_src + ent_tgt + ent_frac)

        return log_probs, fwd['value'], entropy

    # ── Multi-slot path ──
    S = num_slots
    act_info = action_info[0]     # [B, S]
    src_info = action_info[1]     # [B, S]
    tgt_info = action_info[2]     # [B, S]
    frac_info = action_info[3]    # [B, S]

    act_slots = jnp.transpose(act_info.astype(jnp.bool_), (1, 0))   # [S, B]
    src_slots = jnp.transpose(src_info, (1, 0))                      # [S, B]
    tgt_slots = jnp.transpose(tgt_info, (1, 0))                      # [S, B]
    frac_slots = jnp.transpose(frac_info, (1, 0))                    # [S, B]

    ships_left = _init_ships_left(state, player)
    used_src_init = jnp.zeros((B, P), dtype=jnp.bool_)
    used_tgt_init = jnp.zeros((B, P), dtype=jnp.bool_)

    carry_init = (ships_left, fwd, params, used_src_init, used_tgt_init, 0)

    _, (logp_list, ent_list, _) = jax.lax.scan(
        _per_slot_eval, carry_init, (act_slots, src_slots, tgt_slots, frac_slots),
    )

    log_probs = logp_list.sum(axis=0)  # [B]
    entropy = ent_list.sum(axis=0)     # [B]

    return log_probs, fwd['value'], entropy
