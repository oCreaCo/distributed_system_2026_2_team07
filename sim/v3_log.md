# Simulator v3 exploration registry (round 1, 2026-12-05)

Running log of every hypothesis tried. All LOTO numbers use the same procedure as `sim/compare_versions.py`
(`fit_two_stage` on all 120 runs from v1 theta + `dp_bw_eff` 0.9 (+ candidate extras), then per held-out topology a refit
started from that point). Harness: `sim/scratch/harness.py` (reproduces v2 exactly), candidates `sim/scratch/cands2.py`.
Ranking: within (topology, PP x DP) groups, pairs with |measured diff| < 1% skipped. MAPE in %.

Baseline **v2**: MAPE 10.8 (11-03 8.3, 11-15 14.5, PP8 26.0, PP4 9.3, PP2 10.0) | pairs 391/438 | Spearman 0.854 |
top-1 regret mean 1.19% / max 6.66% (misses: s100 6.7, c2s305/pp4 3.2, c2s305/pp2 5.6).

## Phase-level evidence (diagnostic, in-sample; `sim/scratch/phase.py`, `phasefit2.py`, `lam_by_group.py`)

Per-micro-batch forward period = forward phase of the last stage of the slowest replica / (M+S-1).

- Homogeneous PP4 sweep: period ~= 2*l + x (l one-way delay, x = 8.39 MB / bw) for d = 0/10/50/100 ms, b = 0.3/1/3 Gbit.
- T4 (one 30 ms / 0.8 Gbit hop between 2 ms hops): period = x + 0.012 s, *less* than l + x (v2's link time). The bottleneck
  hop's own latency is mostly hidden (messages pipeline on it).
- Same topology c2s305: PP8 best (6 other slow hops, sum of their delays 0.157 s) period 0.234 s vs PP4 best
  (2 other slow hops, 0.058 s) 0.133 s with the same bottleneck hop (29 ms / 0.79 Gbit, x = 0.085). Difference 0.10 s
  ~= difference of the other hops' delay sums (0.099 s). T1 PP8 reversed (7 hops of 11 ms) vs identity (1 slow hop):
  0.125 vs 0.065 s; 6 extra hops * 11 ms = 0.066 s.
- => period ~= x_bottleneck + lambda * (sum of the other hops' one-way delays). Implied lambda per run: PP8 0.8-1.6,
  PP4 0.4-1.0 (11-03 T-family mostly 0.5-0.6). Regression of the excess on upstream / downstream delay sums shows no
  clear direction asymmetry (PP4 up 0.34 / down 0.50; PP8 0.94 / 0.88).
- Phase-level in-sample fits (forward only, MAPE): v2 form 14.7%, x_b + 0.09 l_b + 0.61 sum_rest 6.9%,
  stage max+k*min (LINK_SUM partial) 8.4% (PP8 31.6%), sum of all link times 7.0%.

## LOTO candidates (pipeline term only; DP / optimizer model unchanged unless noted)

| # | candidate | extra params | MAPE all (03/15/PP8) | pairs | Spearman | regret mean/max | verdict |
|---|---|---|---|---|---|---|---|
| 0 | v2 | - | 10.8 (8.3/14.5/26.0) | 391 | 0.854 | 1.19/6.66 | baseline |
| 1 | v2 link time + lam*sum(all hop l) | 1 | 10.4 (7.9/13.9/26.1) | 389 | 0.843 | 1.73/8.69 | rejected: fit drives lam -> 0 (from 0.1 and 0.5) |
| 2 | v2 link time + lam*(sum l - l_bottleneck) | 1 | 10.3 (7.9/13.7/23.8) | 396 | 0.866 | 0.77/5.65 | lam 0.056; small gain |
| 3 | #2 + mu*l_bottleneck (mu free) | 2 | 5.9 (4.3/8.3/19.7) | 407 | 0.897 | 0.58/5.65 | mu -> -1 (bound) = bottleneck latency removed; leads to #5 |
| 4 | link time x only, + lam*sum(all l) | 1 | 8.1 (5.5/12.0/33.8) | 396 | 0.872 | 0.58/5.65 | lam 0.16; PP8 worse |
| **5** | **link time x only (no latency), + lam*(sum l - l_bottleneck)  ("x_rest")** | **1** | **6.7 (5.4/8.7/21.2)** | **408** | **0.888** | **0.58/5.65** | **best; lam 0.524, W 8.35 MB** |
| 6 | #5 + mu*l_bottleneck | 2 | 6.7 (same) | 408 | 0.888 | 0.58/5.65 | mu -> 0 |
| 7 | #5 with separate pipeline TCP window W_pp | 2 | 7.3 (6.6/8.4/19.6) | 399 | 0.871 | 2.43/29.5 | rejected: unstable (T2 fold) |
| 8 | #4 with separate W_pp | 2 | 8.2 | 391 | 0.860 | 2.42/29.5 | rejected |
| 9 | #5 + k*sum(other hops' x) | 2 | 6.7 | 408 | 0.897 | 0.58/5.65 | k -> 0 |
| 10 | #5 + eps per hop | 2 | 6.3 (4.8/8.5/20.5) | 405 | 0.887 | 1.13/8.88 | rejected: regret T1 8.9% |
| 11 | #5 + stage pair coupling k*min(in,out) | 2 | 6.7 | 408 | 0.897 | 0.58/5.65 | k -> 0 |
| 12 | #5 with no TCP window (W = 1000 fixed) | 1 | 9.3 (10.4/7.7/14.0) | 399 | 0.863 | 0.78/5.65 | rejected: 11-03 worse |
| 13 | #4 with no TCP window | 1 | 10.2 | 395 | 0.866 | 0.77/5.65 | rejected |
| 14 | #5, other hops weighted by x_h / x_b ("restw") | 1 | 7.9 (7.0/9.3/22.0) | 404 | 0.889 | 0.58/5.65 | rejected |
| 15 | #14 with lam fixed 1 / 0.8 | 0 | 8.4 / 7.6 (PP8 12.1 / 17.3) | 400 / 405 | 0.841 / 0.847 | 1.66/14.1 | rejected: c2s305/pp8 regret 14% |
| 16 | #5, hop penalty min(l, s*x_h) | 2 | 6.9 | 408 | 0.897 | 0.58/5.65 | no gain |
| 17 | #5, hop penalty l*min(1, x_h/x0) | 2 | 6.7 | 401 | 0.881 | 0.58/5.65 | no gain |
| 18 | #5, hop penalty min(l, cap) | 2 | 6.7 | 408 | 0.888 | 0.58/5.65 | cap -> 71 ms (inactive) |
| 19 | global in-flight window: period >= kappa*sum_h(2 l_h + x_h) (no hop term) | 1 | 6.8 (5.8/8.3/13.8) | 408 | 0.848 | 1.46/14.1 | rejected: c2s305/pp8 top-1 miss 14% (sum is placement-blind to the bottleneck) |
| 20 | #19 with a=1 | 1 | 6.7 (5.6/8.4/14.2) | 410 | 0.855 | 1.33/14.1 | rejected (same) |
| 21 | #19 + #5 | 2 | 6.8 | 408 | 0.848 | 1.46/14.1 | lam -> 0 |
| 22 | #5 with bottleneck = argmax_h (x_h - lam*l_h) ("restv", deterministic tie-breaking) | 1 | 6.7 (5.4/8.7/21.2) | 408 | 0.888 | 0.58/5.65 | identical to #5; preferred definition |

Robustness of #5:
- LOTO refits started from the fixed start point instead of the fit-on-all point: v2 unchanged (10.8, 391, 0.854,
  1.19/6.66); #5 MAPE 7.4 (6.4/8.7/21.3), pairs 407, Spearman 0.896, regret 0.58/5.65.
- lam fixed (not fitted), pairs / MAPE all / PP8: 0.0: 389 / 10.1 / 40.2; 0.3: 403 / 7.3 / 28.2; 0.4: 406 / 6.7 / 24.1;
  0.5: 407 / 6.5 / 19.9; 0.6: 406 / 7.1 / 15.8; 0.7: 408 / 7.0 / 11.7; 0.8: 410 / 7.1 / 8.5; 1.0: 401 / 8.2 / 5.9.
  Ranking gain is not a knife-edge: 403-410 pairs for lam in [0.3, 0.8]. lam = 0 (only dropping the latency from the link
  time) gives no gain, so the hop-sum term is what helps.
- Phase residual targets (fit procedure variant, both models): with pipeline-wide phase times (max over ranks) instead of
  rank 0: v2 10.4 / 387 / 0.846; #5 7.5 (7.1/8.0/14.9) / 410 / 0.884, lam 0.68. Without phase residuals: v2 9.6 / 389;
  #5 7.5 / 408. Kept the original procedure (rank 0 phases) for comparability.

## DES protocol models (diagnostic; `sim/scratch/des.py`, `des2.py`)

Discrete-event GPipe forward with per-message protocols, no fitted parameters, vs measured forward period:
- P3 independent send/recv streams, receiver posts next recv when the previous one completes, CTS one-way: period = 2l+x
  per link. Fits homo exactly, but T4 +45%, PP8 -41% (c2s305 best). MAPE 29%.
- P1 NCCL ops serialized per GPU (R_i, S_i, R_i+1, ...), CTS rendezvous: fits PP8 (c2s305 -4%, T1 rev +17%) but PP4 +84%,
  homo +50-130%. MAPE 67%.
- P1 with a receive buffer taking a fraction q of the message before the receiver's kernel runs: q in 0..1 -> MAPE 67 ->
  22%, always overestimates PP4 (+23-76%) while PP8 is best at q = 0.5 (9.5%). No single q fits both.
- Conclusion: neither pure protocol explains PP4 and PP8 together; the phenomenological hop-sum term does better.

## DP model: NCCL ring chain instead of a star (adopted)

DT-FM's `CentralPSDP` (`DT-FM/data_parallel/dist_dp_central_ps.py`) does `dp_comm.reduce(grad, dst=0)` and then
`dp_comm.broadcast(grad, src=0)` on one flattened tensor. NCCL runs reduce / broadcast as a chunk-pipelined chain along
its ring; assumed ring order = DP rank order (NET-only topology). Time per collective = grad_bytes / (slowest chain link)
+ sum of the chain latencies; reduce chain 1 -> 2 -> ... -> D-1 -> 0, broadcast chain 0 -> 1 -> ... -> D-1.
v2's star (every replica <-> replica 0, max of 2(l + g/bw)) is identical for DP = 2, so only the PP2 x DP4 runs move.

Measured rank-0 optimizer phase vs T_dp (v2 theta, no refit; optimizer alone ~9 s):

| run | measured O | star T_dp | chain T_dp |
|---|---|---|---|
| p2d4_c2s305_best | 43.3 | 27.1 | 44.6 |
| p2d4_c2s305_bestrev | 47.9 | 29.8 | 48.9 |
| p2d4_c2s305_median | 39.5 | 48.8 | 39.3 |
| p2d4_c2s305_worst | 52.0 | 48.8 | 48.9 |
| p2d4_c2s323_best | 64.5 | 64.2 | 65.8 |
| p2d4_c2s323_bestrev | 71.1 | 64.2 | 72.2 |
| p2d4_c2s323_median | 63.6 | 65.7 | 65.8 |
| p2d4_c2s323_worst | 65.4 | 72.1 | 68.3 |

This also explains the PP2 x DP4 direction effect (bestrev / best measured 1.062 and 1.076): reversing the stage order
changes which DP chains carry the larger stage-0 gradients.

| # | candidate | extra params | MAPE all (03/15/PP8/PP2) | pairs | Spearman | regret mean/max | verdict |
|---|---|---|---|---|---|---|---|
| 23 | #22 + DP ring chain | 1 (hop_lat) | 6.3 (5.3/7.8/21.1/3.5) | 411 | 0.928 | 0.23/1.99 (no group > 2%) | superseded by #26 |
| 24 | #23 with the ring in reverse order | 1 | identical | 411 | 0.928 | 0.23/1.99 | not identifiable (symmetric matrices give the same link multiset) |
| 25 | v2 pipeline + DP ring chain (ablation) | 0 | 10.5 (8.3/13.8/26.0/6.9) | 394 | 0.895 | 0.84/6.66 | DP part alone: +3 pairs, fixes c2s305/pp2 top-1 |

Ablation summary vs v2 (391 pairs, Spearman 0.854): pipeline hop term only (#22) 408 / 0.888; DP chain only (#25)
394 / 0.895; both (#23) 411 / 0.928.

## Checks of #23 (intermediate candidate, before the S scaling)

- `sim/compare_versions.py` (same procedure as v2): v3 LOTO MAPE 6.3% (11-03 5.3, 11-15 7.8, PP8 21.1), pairs 411/438,
  Spearman 0.928, top-1 regret 0.23% mean / 1.99% max (v2: 10.8%, 26.0% PP8, 391, 0.854, 1.19/6.66).
- Per group (LOTO, pairs v2 -> v3): T1 176 -> 186/201, T2 40 -> 39/41, T3 13 -> 14/15, homo 13 -> 14/14,
  s100 30 -> 33/35 (top-1 regret 6.66% -> 0), s102 11 -> 14/17, c2s305/pp2 4 -> 6/6 (regret 5.65% -> 0),
  c2s323/pp2 5 -> 6/6, c2s305/pp4 regret 3.18% -> 0; c2s305/pp8 regret 0 -> 0.14%; PP8 MAPE c2s305 34.5 -> 26.2,
  c2s323 18.5 -> 20.7 (worse).
- LOTO from the fixed start point: 6.8%, 409 pairs, 0.924, 0.23/1.99.
- Date split (fit on the 74 runs of 11-03 only, test on the 46 runs of 11-15): v2 MAPE 14.5%, PP8 26.6%, pairs 87/101,
  Spearman 0.817, regret 2.12/6.66; v3 10.5%, PP8 **30.9%** (worse), 96/101, 0.924, 0.40/1.99; hop_lat fitted 0.30.
- hop_lat fixed (not fitted): 0.3: 406 pairs, PP8 28.2%; 0.7: 410, PP8 11.7%, regret max 3.18%; 1.0: 392, PP8 5.9%,
  one fold blows up (T5 regret 41%). PP8 alone wants ~1, the PP4-heavy 11-03 data ~0.5; the fit takes 0.53.
- Theta start-point sensitivity: default start vs v1-theta start: beta -8.8%, opt_per_gparam +1.1%, the rest < 0.5%
  (hop_lat -0.07%).
- Untouched holdout (17 runs, run once for the chosen candidate, not tuned on): see the worklog / compare_versions:
  v2 MAPE 11.6%, ratio |err| 7.1%, sign 8/10, geomean 1.175 (measured 1.139); v3 5.2%, 4.4%, 10/10, 1.122.
  (The pipeline-only candidate #22 was checked once before the DP change: 5.1%, 4.3%, 10/10, 1.124; the holdout runs are
  all PP4 x DP2, so the DP chain does not touch them.)
- predict cost (pure Python, same machine): N8 0.022 ms (v2 0.015), N64 PP8xDP8 0.160 ms (v2 0.123).

## Not explained / open (written for #23; see the update below)

- PP8 still under-predicted (LOTO 21%): implied hop_lat for PP8 is 0.8-1.6 vs 0.4-0.9 for PP4. Not explained by
  hop-count, bandwidth weighting, saturation, compute hiding, global in-flight window or serialized-NCCL DES models
  (all above). Needs a per-message trace: DT-FM has `--profiling tidy_profiling` (per micro-batch recv / comp / send
  CUDA events) - one PP8 and one PP4 run on the same topology would show which wait grows with the hop count.
- Pipeline direction effect in PP4 / PP8 (up to 3%) is not modelled; in PP2 it is now explained by the DP chain.

## Hop penalty proportional to the pipeline size (adopted: final v3)

Implied lambda per run was ~2x larger in PP8 than in PP4 on the same topology. Hypothesis: the per-hop latency penalty
scales with the pipeline communicator size S, lam = hop_lat * S / 4 (no extra parameter). A possible cause: NCCL master
(`src/graph/paths.cc`, ncclTopoComputeP2pChannels) halves `p2pnChannelsPerPeer` on multi-node communicators until
peers x channels fit `p2pnChannels`, i.e. fewer p2p channels (less data in flight) per peer with more ranks. Not verified
for the NCCL version in the pods (assumption).

| # | candidate | extra params | MAPE all (03/15/PP8/PP4/PP2) | pairs | Spearman | regret mean/max | verdict |
|---|---|---|---|---|---|---|---|
| **26** | **#23 with lam = hop_lat * S/4 = final v3** | **1** | **5.0 (4.6/5.5/8.4/4.7/3.6)** | **418** | **0.943** | **0.22/1.99** | **adopted; hop_lat 0.413** |
| 27 | #23 with lam = hop_lat * (S/4)^gamma, gamma free | 2 | 5.3 (4.3/6.7/5.9/5.4/3.8) | 415 | 0.914 | 0.23/1.99 | gamma 1.9; worse ranking than gamma = 1 |
| 28 | #22 (star DP) with S scaling (ablation) | 1 | 5.3 (4.6/6.4/8.4/4.7/7.9) | 414 | 0.884 | 0.58/5.65 | DP chain still needed for PP2 |

Checks of #26 (`sim/scratch/audit2.py`):
- Per group vs #23: T1 186 -> 190/201, T2 39 -> 40/41, s100 33 -> 35/35, c2s305/pp8 MAPE 26.2 -> 7.4, c2s323/pp8
  20.7 -> 11.5, c2s305/pp8 regret 0.14 -> 0; c2s305/pp4 MAPE 7.7 -> 8.9, s102 6.1 -> 7.2. No group loses pairs vs v2.
- Date split (fit 11-03 only -> 11-15): MAPE 8.1% (PP8 17.1%), pairs 96/101, Spearman 0.907, regret 0.41/1.99
  (v2: 14.5%, 26.6%, 87, 0.817, 2.12/6.66; #23: 10.5%, 30.9%, 96, 0.924, 0.40/1.99).
- Fit with every PP8 run removed, predict the 10 PP8 runs: v2 26.0% (bias -24.2%), #23 30.3% (-30.3%), #26 19.9% (-19.9%).
  The S scaling is not fitted to PP8 data and still moves PP8 the right way.
- LOTO from the fixed start point: 5.0%, 417 pairs, 0.934, 0.22/1.99.
- Theta start-point sensitivity: beta -9.1%, opt_per_gparam +1.1%, rest < 0.5%.
- Holdout (17 runs; third and final look, after the choice; holdout is PP4 x DP2 only, so it sees the change only through
  the refitted theta): MAPE 5.2%, ratio |err| 3.9%, sign 10/10, geomean 1.143 (measured 1.139). v2: 11.6%, 7.1%, 8/10,
  1.175.
- predict cost: 1.3-1.5x v2 (N8 ~0.02-0.04 ms, N64 PP8xDP8 ~0.16-0.32 ms depending on machine load).

Open after #26:
- PP8 with no PP8 data in the fit is still under-predicted by 20%; the S scaling is a fitted form, not a derived mechanism.
  Needs tidy_profiling traces + NCCL_DEBUG=INFO (channels per peer) for PP8 and PP4 on one topology.
- DP chain verified on DP4 only (8 runs); DP8 (N64) is extrapolation. A PP1 x DP8 run on 8 GPUs would test it.
- Pipeline direction effect in PP4 / PP8 (1-3%) not modelled.
