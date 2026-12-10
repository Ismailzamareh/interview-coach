"""Experiment M: a small temporal model over the clip, in time order.

Idea taken from Alshamsi et al. (NeurIPS 2026, "Spectral Positional Bias") and moved
from space (image patches) to time (video frames + voice pieces):

    * the attention needs to know "how far apart in time" two moments are (position bias);
    * instead of a lookup table with one number per distance, we keep a few Fourier
      coefficients and turn them into a smooth function of the time gap in seconds;
    * because it is a function of real time, it works for 8, 16 or 30 frames
      without retraining (a table would need stretching).

Block = two residual branches (both start switched off, so the model starts as the plain
average of the frames, i.e. our current baseline, and can only add on top of it):
    1. spectral filter over time (FFT -> learned weights per frequency -> inverse FFT)
    2. attention with one of four position modes: "none", "table", "rope", "spectral"
followed by a small feed-forward layer.

Keras 3 with the PyTorch backend (same as notebook 05):  os.environ["KERAS_BACKEND"] = "torch"
"""
import math

import keras
from keras import layers, ops

POS_MODES = ("none", "table", "rope", "spectral")


@keras.saving.register_keras_serializable("icoach")
class SpectralTimeFilter(layers.Layer):
    """Branch 1: mixes all moments of the clip at once through their frequencies (like GFNet in time)."""

    def __init__(self, n_freq=9, **kw):
        super().__init__(**kw)
        self.n_freq = n_freq

    def build(self, shape):
        d = shape[-1]
        # one weight per frequency and per channel (real + imaginary), starting as "pass everything"
        self.w_re = self.add_weight(shape=(self.n_freq, d), initializer="ones", name="w_re")
        self.w_im = self.add_weight(shape=(self.n_freq, d), initializer="zeros", name="w_im")

    def call(self, x):
        t = ops.shape(x)[1]
        xt = ops.transpose(x, (0, 2, 1))                       # (batch, channels, time)
        re, im = ops.rfft(xt)                                  # frequencies of each channel
        k = ops.shape(re)[-1]
        # if the clip has more frequencies than weights, the extra (fast) ones keep weight 1
        w_re = ops.transpose(self.w_re, (1, 0))[None]
        w_im = ops.transpose(self.w_im, (1, 0))[None]
        if k <= self.n_freq:
            w_re, w_im = w_re[..., :k], w_im[..., :k]
        else:
            w_re = ops.concatenate([w_re, ops.ones_like(re[..., self.n_freq:])[:1]], -1)
            w_im = ops.concatenate([w_im, ops.zeros_like(re[..., self.n_freq:])[:1]], -1)
        yr = re * w_re - im * w_im                              # complex multiplication
        yi = re * w_im + im * w_re
        y = ops.irfft((yr, yi), fft_length=t)
        return ops.transpose(y, (0, 2, 1))

    def get_config(self):
        return {**super().get_config(), "n_freq": self.n_freq}


@keras.saving.register_keras_serializable("icoach")
class TimeAttention(layers.Layer):
    """Branch 2: multi-head attention between moments, with a chosen way to know time gaps.

    pos="spectral": bias(gap) = sum_k a_k cos(pi k gap) + b_k sin(pi k gap), gap in [-1, 1]
                    (gap = difference of normalised times, 0 = start, 1 = end of clip).
                    2*K numbers per head, any number of frames.
    pos="table":    one learned number per (gap in frames, head), like Swin; 2*T_train-1 per head.
                    For another number of frames the table is stretched (linear interpolation).
    pos="rope":     rotary position on queries and keys, no parameters.
    pos="none":     the attention does not know the order.
    """

    def __init__(self, heads=4, key_dim=32, pos="spectral", n_coef=8, t_train=16, **kw):
        super().__init__(**kw)
        assert pos in POS_MODES
        self.heads, self.key_dim, self.pos, self.n_coef, self.t_train = heads, key_dim, pos, n_coef, t_train

    def build(self, shape):
        d = shape[-1]
        hk = self.heads * self.key_dim
        self.q = layers.Dense(hk, use_bias=False)
        self.k = layers.Dense(hk, use_bias=False)
        self.v = layers.Dense(hk, use_bias=False)
        self.o = layers.Dense(d)
        for lay in (self.q, self.k, self.v):
            lay.build(shape)
        self.o.build(shape[:-1] + (hk,))
        if self.pos == "spectral":
            self.coef = self.add_weight(shape=(self.heads, 2 * self.n_coef), initializer="zeros", name="coef")
        elif self.pos == "table":
            self.table = self.add_weight(shape=(self.heads, 2 * self.t_train - 1), initializer="zeros", name="table")

    # ---- position helpers
    def _times(self, t):
        return ops.linspace(0.0, 1.0, t) if t > 1 else ops.zeros((1,))

    def _bias(self, t):
        tt = self._times(t)
        gap = tt[:, None] - tt[None, :]                         # (t, t) in [-1, 1]
        if self.pos == "spectral":
            k = ops.arange(1, self.n_coef + 1, dtype="float32")
            ang = math.pi * gap[..., None] * k                   # (t, t, K)
            a, b = self.coef[:, :self.n_coef], self.coef[:, self.n_coef:]
            return ops.einsum("ijk,hk->hij", ops.cos(ang), a) + ops.einsum("ijk,hk->hij", ops.sin(ang), b)
        # table: read the table at the (possibly fractional) frame gap, linear interpolation
        pos = (gap + 1.0) * (self.t_train - 1)                   # 0 .. 2*(T_train-1)
        lo = ops.floor(pos)
        frac = pos - lo
        lo = ops.cast(lo, "int32")
        hi = ops.minimum(lo + 1, 2 * self.t_train - 2)
        tab_lo = ops.take(self.table, lo, axis=1)                # (heads, t, t)
        tab_hi = ops.take(self.table, hi, axis=1)
        return tab_lo * (1 - frac) + tab_hi * frac

    def _rope(self, x, t):
        # x: (batch, heads, t, key_dim); positions in "training frames" so other lengths interpolate
        half = self.key_dim // 2
        pos = self._times(t) * (self.t_train - 1)
        freq = 1.0 / (10000.0 ** (ops.arange(half, dtype="float32") / half))
        ang = pos[:, None] * freq[None, :]                       # (t, half)
        c, s = ops.cos(ang)[None, None], ops.sin(ang)[None, None]
        x1, x2 = x[..., :half], x[..., half:]
        return ops.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], -1)

    def call(self, x, mask=None):
        b, t = ops.shape(x)[0], ops.shape(x)[1]

        def split(z):
            return ops.transpose(ops.reshape(z, (b, t, self.heads, self.key_dim)), (0, 2, 1, 3))

        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        if self.pos == "rope":
            q, k = self._rope(q, t), self._rope(k, t)
        logits = ops.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(self.key_dim)
        if self.pos in ("spectral", "table"):
            logits = logits + self._bias(t)[None]
        if mask is not None:                                     # frames without a face are not looked at
            logits = logits + (1.0 - ops.cast(mask, "float32"))[:, None, None, :] * -1e4
        att = ops.softmax(logits, axis=-1)
        y = ops.einsum("bhij,bhjd->bhid", att, v)
        y = ops.reshape(ops.transpose(y, (0, 2, 1, 3)), (b, t, self.heads * self.key_dim))
        return self.o(y)

    def compute_output_shape(self, shape):
        return shape

    def get_config(self):
        return {**super().get_config(), "heads": self.heads, "key_dim": self.key_dim, "pos": self.pos,
                "n_coef": self.n_coef, "t_train": self.t_train}


@keras.saving.register_keras_serializable("icoach")
class Gate(layers.Layer):
    """A learned on/off knob for a branch: sigmoid(alpha). Starts mostly off (alpha = -1 -> 0.27)."""

    def __init__(self, init=-1.0, **kw):
        super().__init__(**kw)
        self.init = init

    def build(self, shape):
        self.alpha = self.add_weight(shape=(), initializer=keras.initializers.Constant(self.init), name="alpha")

    def call(self, x):
        return x * ops.sigmoid(self.alpha)

    def get_config(self):
        return {**super().get_config(), "init": self.init}


def build_model(t=None, d_face=768, d_voice=768, d_global=0, width=128, blocks=1, heads=4,
                pos="spectral", spectral_branch=True, dropout=0.3, t_train=16, seed=42, gate_init=-1.0):
    """Faces and voice in time order -> one interview score.

    t=None lets the same model read clips with any number of frames.
    d_global: extra per-clip features (text, eGeMAPS, scene) joined before the last layer.
    """
    keras.utils.set_random_seed(seed)
    face = keras.Input((t, d_face), name="face_seq")
    voice = keras.Input((t, d_voice), name="wavlm_seq")
    mask = keras.Input((t,), name="face_mask")
    inputs = [face, voice, mask]

    # each moment = its face + its voice, squeezed to `width` numbers (Dense + LayerNorm, like the course MLP)
    x = layers.Concatenate()([layers.LayerNormalization()(face), layers.LayerNormalization()(voice)])
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(width, activation="gelu")(x)

    for i in range(blocks):
        if spectral_branch:
            y = SpectralTimeFilter(name=f"spec{i}")(layers.LayerNormalization()(x))
            x = layers.Add()([x, Gate(gate_init, name=f"gate_spec{i}")(y)])
        y = TimeAttention(heads=heads, key_dim=width // heads, pos=pos, t_train=t_train,
                          name=f"att{i}")(layers.LayerNormalization()(x), mask=mask)
        x = layers.Add()([x, Gate(gate_init, name=f"gate_att{i}")(layers.Dropout(dropout)(y))])
        y = layers.Dense(2 * width, activation="gelu")(layers.LayerNormalization()(x))
        x = layers.Add()([x, Gate(gate_init, name=f"gate_ffn{i}")(layers.Dense(width)(layers.Dropout(dropout)(y)))])

    pooled = layers.GlobalAveragePooling1D()(x)               # average over time (baseline = this alone)
    if d_global:
        g = keras.Input((d_global,), name="global")
        inputs.append(g)
        pooled = layers.Concatenate()([pooled, layers.LayerNormalization()(g)])
    pooled = layers.Dropout(dropout)(pooled)
    out = layers.Dense(1, activation="sigmoid", name="interview")(pooled)
    return keras.Model(inputs, out, name=f"temporal_{pos}{'_spec' if spectral_branch else ''}")


def count_position_params(model):
    """How many numbers the position information costs (for the paper's table)."""
    n = 0
    for lay in model.layers:
        if isinstance(lay, TimeAttention):
            n += sum(int(math.prod(w.shape)) for w in lay.weights if w.name in ("coef", "table"))
    return n
