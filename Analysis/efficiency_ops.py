"""Analytic operation counts for one inference (one 0-800 ms epoch = 50 steps x 8 channels).

Conventions (stated so the numbers can be audited):
  * MAC  = multiply-accumulate with an analog (real-valued) operand; priced at E_MAC_PJ.
  * AC   = accumulate / add / compare / spike-gated add; priced at E_AC_PJ.
  * A weight accumulate driven by a BINARY spike is an AC (no multiplication). A weight times a graded activation is a MAC.
  * Membrane and adaptation decay (beta*v, rho*w) are multiplications by a learned constant: counted as MAC (a neuromorphic
    chip may implement them as shifts; we do not assume that).
  * Spikes are MEASURED on held-out data (counts passed in); everything else is read from the layer shapes.
  * Counted: the model itself (+ its own derived features). NOT counted (identical for every model): causal low-pass filtering,
    epoching, per-channel standardisation, and all memory traffic (weights, membrane state). Memory traffic usually dominates
    real energy, so these are arithmetic-only estimates.
  * Zero-padded taps of the causal convolution are counted as full MACs (conservative; a few % of the conv).
"""
T, C = 50, 8


def ops_opt(S1, H=64, k=3, n_in=16):
    """Frozen optimized Adaptive-LIF: 1 spiking layer (64), causal multi-scale conv input, derivative features, per-step readout.
    S1 = measured number of layer-1 spikes in this epoch."""
    mac_input = T * H * n_in * k + T * C          # conv MACs on analog input (16 = 8 signal + 8 derivative) + derivative (diff*scale)
    mac_state = T * H * 2                          # beta*v and rho*w every neuron every step
    ac_synaptic = S1                               # readout: sum_f s[t,f]*W[t,f] with binary s  -> one accumulate per spike
    ac_state = T * H * 3 + 2 * S1 + T * H + T + 1  # v+cur, -w, threshold compare; reset + adaptation increment per spike; conv bias; cumsum; bias
    return dict(mac_input=mac_input, mac_state=mac_state, mac_readout=0, ac_synaptic=ac_synaptic, ac_state=ac_state)


def ops_rate(NZ, H=64, k=3, n_in=16, zero_skip=False):
    """Non-spiking control: same input layer and membrane, graded ReLU output. NZ = measured count of non-zero activations."""
    mac_input = T * H * n_in * k + T * C
    mac_state = T * H                              # beta*v only (no adaptation)
    mac_readout = NZ if zero_skip else T * H       # graded activation x W[t,f]
    ac_state = T * H * 2 + T * H + T + 1           # v+cur, ReLU compare, conv bias, cumsum, bias
    return dict(mac_input=mac_input, mac_state=mac_state, mac_readout=mac_readout, ac_synaptic=0, ac_state=ac_state)


def ops_orig(S1, S2, H=64, n_in=8):
    """Original 2-layer Adaptive-LIF (raw 8 channels, linear input layer, leaky readout + softmax temporal pooling)."""
    mac_input = T * H * n_in                       # layer-1 linear on analog input
    mac_state = 2 * T * H * 2
    mac_readout = T + T                            # readout leak (beta*v) and pooling weights E(t)*w(t)
    ac_synaptic = S1 * H + S2                      # layer-2 accumulates (64 targets per layer-1 spike) + readout accumulates
    ac_state = 2 * T * H * 3 + 2 * (S1 + S2) + 2 * T * H + T + T + 1
    return dict(mac_input=mac_input, mac_state=mac_state, mac_readout=mac_readout, ac_synaptic=ac_synaptic, ac_state=ac_state)


def ops_lda(n_feat=200):
    """Shrinkage LDA on 2-step-averaged samples: pooling adds, StandardScaler (sub+mul), dot with coefficients. Scaler could be folded into the coefficients (halving the MACs)."""
    return dict(mac_input=2 * n_feat, mac_state=0, mac_readout=0, ac_synaptic=0, ac_state=n_feat + 1)


def ops_xdawn_lda(n_filt=4, n_feat=100):
    """xDAWN spatial filter (8 -> 4 channels at all 50 steps) followed by the same pooled LDA on 4 channels."""
    d = ops_lda(n_feat); d["mac_input"] += T * C * n_filt
    return d


E_MAC_PJ, E_AC_PJ = 4.6, 0.9            # 32-bit float, 45 nm (Horowitz, ISSCC 2014), as in p300_utils.py
# 8-bit integer, same source (Horowitz 2014, "Computing's energy problem", ISSCC): add 0.03 pJ, mult 0.2 pJ -> MAC 0.23 pJ.
E_MAC_PJ_INT8, E_AC_PJ_INT8 = 0.23, 0.03


def totals(d):
    mac = d["mac_input"] + d["mac_state"] + d["mac_readout"]; ac = d["ac_synaptic"] + d["ac_state"]
    return dict(mac=mac, ac=ac, e_fp32_nj=(mac * E_MAC_PJ + ac * E_AC_PJ) / 1000, e_int8_nj=(mac * E_MAC_PJ_INT8 + ac * E_AC_PJ_INT8) / 1000)
