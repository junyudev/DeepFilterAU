#!/usr/bin/env python3
"""Export DeepFilterNet3 (standard or low-latency) as a real-time-safe, one-hop Core ML graph.

Started from kylehowells/DeepFilterNet-mlx (Scripts/Conversion/convert_deepfilternet_to_coreml.py)
and reshaped for allocation-free execution on Apple BNNSGraph inside an Audio Unit:

* every GRU is a single explicit cell step (no `nn.GRU`, which lowers to a WhileLoop);
* every temporal convolution is a sum of per-time-tap single-frame convolutions, so the
  graph only ever holds single-frame tensors (BNNS allocates scratch per call whenever a
  multi-frame intermediate is consumed);
* transposed convolutions are zero-stuffing + ordinary convolutions;
* decoder convolutions with temporal context (low-latency model) carry their previous
  input frame as explicit state, alongside the GRU states.

Graph contract (all fp16): inputs feat_erb_buf [1,1,10,32], feat_spec_buf [1,2,10,96] (newest
frame last) and every recurrent state `<name>_in`; outputs erb_mask, df_coefs [1,5,1,96,2],
lsnr and every `<name>_out`. The host feeds each `_out` back as the next hop's `_in`.

Validation: the streaming graph is run frame by frame against the upstream full-sequence
modules on random features; the low-latency weights (recovered from the official ONNX
export) are additionally checked against onnxruntime.

Usage: convert_coreml.py --variant std|ll --out <file>.mlpackage
"""

from __future__ import annotations

import argparse
import copy
import os
import tarfile
import tempfile
import warnings
import zipfile
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from sources import fetch
from torch import Tensor, nn

warnings.filterwarnings("ignore")
HISTORY = 10


# ----------------------------------------------------------------------------- building blocks


def gru_step(gru: nn.GRU, x: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
    """One time step of a batch_first multi-layer GRU, unrolled at trace time."""
    inp = x[:, 0, :]
    states = []
    for layer in range(gru.num_layers):
        w_ih, w_hh = getattr(gru, f"weight_ih_l{layer}"), getattr(gru, f"weight_hh_l{layer}")
        b_ih, b_hh = getattr(gru, f"bias_ih_l{layer}"), getattr(gru, f"bias_hh_l{layer}")
        h_prev = h[layer]
        i_r, i_z, i_n = (torch.matmul(inp, w_ih.t()) + b_ih).chunk(3, dim=1)
        h_r, h_z, h_n = (torch.matmul(h_prev, w_hh.t()) + b_hh).chunk(3, dim=1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        h_new = (1 - z) * n + z * h_prev
        states.append(h_new)
        inp = h_new
    return inp.unsqueeze(1), torch.stack(states, dim=0)


def squeezed_gru_step(m: nn.Module, x: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
    y = m.linear_in(x)
    y, h_out = gru_step(m.gru, y, h)
    y = m.linear_out(y)
    if m.gru_skip is not None:
        y = y + m.gru_skip(x)
    return y, h_out


class UpsampleConv(nn.Module):
    """ConvTranspose2d(k=(1,K), stride=(1,2)) as zero-stuffing + Conv2d (identical, allocation-free)."""

    def __init__(self, tc: nn.ConvTranspose2d):
        super().__init__()
        kh, kw = tc.kernel_size
        assert tc.stride == (1, 2) and kh == 1 and tc.dilation == (1, 1)
        self.left = kw - 1 - tc.padding[1]
        self.right = kw - 1 - tc.padding[1] + tc.output_padding[1] - 1  # stuffed input ends in a zero
        self.conv = nn.Conv2d(tc.in_channels, tc.out_channels, tc.kernel_size, groups=tc.groups, bias=tc.bias is not None)
        g = tc.groups
        w = tc.weight.detach().flip(-1).reshape(g, tc.in_channels // g, tc.out_channels // g, kh, kw).transpose(1, 2)
        self.conv.weight.data = w.reshape(tc.out_channels, tc.in_channels // g, kh, kw).clone()
        if tc.bias is not None:
            self.conv.bias.data = tc.bias.detach().clone()

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        stuffed = torch.stack((x, torch.zeros_like(x)), dim=-1).reshape(b, c, h, 2 * w)
        return self.conv(nn.functional.pad(stuffed, (self.left, self.right, 0, 0)))


def replace_transposed_convs(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.ConvTranspose2d):
            setattr(module, name, UpsampleConv(child))
        else:
            replace_transposed_convs(child)


class TapBlock(nn.Module):
    """A Conv2dNormAct block evaluated on a list of single frames (oldest first).

    The block's temporal conv (kernel kt x kf) becomes kt convs of kernel 1 x kf whose
    outputs are summed; its causal time padding is dropped because callers pass exactly
    kt real frames. Non-depthwise grouped convs are expanded to block-diagonal weights.
    """

    def __init__(self, block: nn.Sequential):
        super().__init__()
        layers = [l for l in block if not isinstance(l, nn.ConstantPad2d)]
        conv = layers[0]
        assert isinstance(conv, nn.Conv2d), type(conv)
        self.kt = conv.kernel_size[0]
        g, cin, cout = conv.groups, conv.in_channels, conv.out_channels
        depthwise = g == cin == cout
        self.taps = nn.ModuleList()
        for t in range(self.kt):
            w = conv.weight.detach()[:, :, t : t + 1, :]
            if g > 1 and not depthwise:
                o, i = cout // g, cin // g
                full = torch.zeros(cout, cin, 1, w.shape[-1])
                for k in range(g):
                    full[k * o : (k + 1) * o, k * i : (k + 1) * i] = w[k * o : (k + 1) * o]
                tap = nn.Conv2d(cin, cout, (1, w.shape[-1]), stride=conv.stride, padding=(0, conv.padding[1]), bias=False)
                tap.weight.data = full
            else:
                tap = nn.Conv2d(cin, cout, (1, w.shape[-1]), stride=conv.stride, padding=(0, conv.padding[1]), groups=g, bias=False)
                tap.weight.data = w.clone()
            if conv.bias is not None and t == self.kt - 1:
                tap.bias = nn.Parameter(conv.bias.detach().clone())
            self.taps.append(tap)
        self.rest = nn.Sequential(*layers[1:])

    def forward(self, frames: list[Tensor]) -> Tensor:
        assert len(frames) == self.kt
        y = self.taps[0](frames[0])
        for t in range(1, self.kt):
            y = y + self.taps[t](frames[t])
        return self.rest(y)


def frames_of(buf: Tensor, n: int) -> list[Tensor]:
    """Last n frames of a [B, C, T, F] history as single-frame tensors, oldest first."""
    t = buf.shape[2]
    return [buf[:, :, t - n + i : t - n + i + 1, :] for i in range(n)]


def zero_before_start(frames: list[Tensor], t_now: int | None) -> list[Tensor]:
    """Validation only: frames earlier than the first real hop become zero, reproducing the
    upstream model's zero padding of intermediate features at the start of a sequence."""
    if t_now is None:
        return frames
    n = len(frames)
    return [torch.zeros_like(f) if t_now - (n - 1 - i) < 0 else f for i, f in enumerate(frames)]


def run_chain(blocks: list[TapBlock], frames: list[Tensor], keep: int, t_now: int | None = None) -> list[list[Tensor]]:
    """Apply stacked tap blocks; returns per-block output frames (each list oldest first)."""
    outs = []
    for b in blocks:
        frames = zero_before_start([b(frames[i : i + b.kt]) for i in range(len(frames) - b.kt + 1)], t_now)
        outs.append(frames)
    assert len(outs[-1]) == keep
    return outs


# ----------------------------------------------------------------------------- streaming graph


class StreamingDeepFilterNet3(nn.Module):
    """One 10 ms DeepFilterNet3 step with all recurrent and decoder context explicit."""

    def __init__(self, model: nn.Module):
        super().__init__()
        model = copy.deepcopy(model)
        replace_transposed_convs(model)
        enc, erb, dfd = model.enc, model.erb_dec, model.df_dec
        self.enc, self.erb_dec, self.df_dec = enc, erb, dfd
        self.df_out_transform = model.df_out_transform
        self.lsnr_scale, self.lsnr_offset = enc.lsnr_scale, enc.lsnr_offset

        self.erb_blocks = nn.ModuleList([TapBlock(getattr(enc, f"erb_conv{i}")) for i in range(4)])
        self.df_conv0 = TapBlock(enc.df_conv0)
        self.df_conv1 = TapBlock(enc.df_conv1)
        self.convp = TapBlock(dfd.df_convp)
        self.convt3 = TapBlock(erb.convt3)
        self.conv0_out = TapBlock(erb.conv0_out)

        # Frames needed so the newest frame of each branch is exact.
        need = 1
        for b in reversed(self.erb_blocks):
            need += b.kt - 1
        self.erb_frames = need
        self.c0_frames = max(self.convp.kt, self.df_conv1.kt)
        self.spec_frames = self.c0_frames + self.df_conv0.kt - 1
        assert self.erb_frames <= HISTORY and self.spec_frames <= HISTORY

        # Recurrent state layout: name -> shape. Decoder states hold previous decoder inputs.
        self.states: dict[str, tuple[int, ...]] = {
            "h_enc": (enc.emb_gru.gru.num_layers, 1, enc.emb_gru.gru.hidden_size),
            "h_erb": (erb.emb_gru.gru.num_layers, 1, erb.emb_gru.gru.hidden_size),
            "h_df": (dfd.df_gru.gru.num_layers, 1, dfd.df_gru.gru.hidden_size),
        }
        ch = erb.conv3p[0].out_channels
        if self.convt3.kt > 1:
            self.states["s_d3"] = (self.convt3.kt - 1, ch, 1, model.erb_dec.emb_gru.gru.hidden_size // ch)
        if self.conv0_out.kt > 1:
            self.states["s_d0"] = (self.conv0_out.kt - 1, ch, 1, 32)

    def forward(self, feat_erb_buf: Tensor, feat_spec_buf: Tensor, *state_in: Tensor, t_now: int | None = None):
        st = dict(zip(self.states, state_in))
        e0s, e1s, e2s, e3s = run_chain(list(self.erb_blocks), frames_of(feat_erb_buf, self.erb_frames), 1, t_now)
        e0, e1, e2, e3 = e0s[-1], e1s[-1], e2s[-1], e3s[-1]
        spec_fr = frames_of(feat_spec_buf, self.spec_frames)
        c0s = zero_before_start([self.df_conv0(spec_fr[i : i + self.df_conv0.kt]) for i in range(self.c0_frames)], t_now)
        c1 = self.df_conv1(c0s[-self.df_conv1.kt :])
        c0p = self.convp(c0s[-self.convp.kt :])

        batch = 1
        cemb = self.enc.df_fc_emb(c1.permute(0, 2, 3, 1).reshape(batch, 1, -1))
        emb = self.enc.combine(e3.permute(0, 2, 3, 1).reshape(batch, 1, -1), cemb)
        emb, h_enc = squeezed_gru_step(self.enc.emb_gru, emb, st["h_enc"])
        lsnr = self.enc.lsnr_fc(emb) * self.lsnr_scale + self.lsnr_offset

        erb_emb, h_erb = squeezed_gru_step(self.erb_dec.emb_gru, emb, st["h_erb"])
        erb_emb = erb_emb.reshape(batch, 1, e3.shape[3], -1).permute(0, 3, 1, 2)
        x3 = self.erb_dec.conv3p(e3) + erb_emb
        prev3 = [st["s_d3"][k : k + 1] for k in range(self.convt3.kt - 1)] if self.convt3.kt > 1 else []
        d3 = self.convt3(prev3 + [x3])
        d2 = self.erb_dec.convt2(self.erb_dec.conv2p(e2) + d3)
        d1 = self.erb_dec.convt1(self.erb_dec.conv1p(e1) + d2)
        x0 = self.erb_dec.conv0p(e0) + d1
        prev0 = [st["s_d0"][k : k + 1] for k in range(self.conv0_out.kt - 1)] if self.conv0_out.kt > 1 else []
        erb_mask = self.conv0_out(prev0 + [x0])

        df_emb, h_df = squeezed_gru_step(self.df_dec.df_gru, emb, st["h_df"])
        if self.df_dec.df_skip is not None:
            df_emb = df_emb + self.df_dec.df_skip(emb)
        coefs = self.df_dec.df_out(df_emb).reshape(batch, 1, self.df_dec.df_bins, self.df_dec.df_out_ch)
        df_coefs = self.df_out_transform(coefs + c0p.permute(0, 2, 3, 1))

        outs = [erb_mask, df_coefs, lsnr, h_enc, h_erb, h_df]
        if "s_d3" in st:
            outs.append(torch.cat(prev3[1:] + [x3], dim=0))
        if "s_d0" in st:
            outs.append(torch.cat(prev0[1:] + [x0], dim=0))
        return tuple(outs)


# ----------------------------------------------------------------------------- model loading


def init_from_dir(model_dir: Path) -> nn.Module:
    from df.enhance import init_df

    model, _, _ = init_df(str(model_dir), log_level="ERROR", log_file=None)
    return model.eval().cpu()


def load_std() -> nn.Module:
    d = Path(tempfile.mkdtemp())
    zipfile.ZipFile(fetch("DeepFilterNet3.zip")).extractall(d)
    return init_from_dir(d / "DeepFilterNet3")


def ll_onnx_dir() -> Path:
    d = Path(tempfile.mkdtemp())
    tarfile.open(fetch("DeepFilterNet3_ll_onnx.tar.gz")).extractall(d)
    return next(p.parent for p in d.rglob("config.ini"))


def onnx_tensors(path: Path) -> tuple[dict[str, np.ndarray], list]:
    import onnx
    from onnx import numpy_helper

    g = onnx.load(str(path)).graph
    t = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant" and n.attribute[0].type == onnx.AttributeProto.TENSOR:
            t[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    return t, list(g.node)


def load_ll() -> tuple[nn.Module, Path]:
    """DFN3 low-latency: build the architecture from its config, then recover the weights
    from the ONNX export (BatchNorms are folded into convs there; GRU gates are z,r,h)."""
    onnx_dir = ll_onnx_dir()
    d = Path(tempfile.mkdtemp())
    zipfile.ZipFile(fetch("DeepFilterNet3.zip")).extractall(d)
    model_dir = d / "ll"
    (model_dir / "checkpoints").mkdir(parents=True)
    (model_dir / "config.ini").write_text((onnx_dir / "config.ini").read_text())
    for ck in (d / "DeepFilterNet3/checkpoints").iterdir():
        (model_dir / "checkpoints" / ck.name).write_bytes(ck.read_bytes())
    model = init_from_dir(model_dir)
    sd = {k: v.clone() for k, v in model.state_dict().items()}

    def put(name: str, arr: np.ndarray) -> None:
        assert tuple(sd[name].shape) == tuple(arr.shape), (name, sd[name].shape, arr.shape)
        sd[name] = torch.from_numpy(np.ascontiguousarray(arr)).to(sd[name].dtype)

    def folded(conv: str, bn: str, w: np.ndarray, b: np.ndarray) -> None:
        put(f"{conv}.weight", w)
        n = sd[f"{bn}.weight"].numel()
        eps = 1e-5
        put(f"{bn}.weight", np.ones(n, np.float32))
        put(f"{bn}.bias", b.astype(np.float32))
        put(f"{bn}.running_mean", np.zeros(n, np.float32))
        put(f"{bn}.running_var", np.full(n, 1 - eps, np.float32))

    def gru(prefix: str, layer: int, w: np.ndarray, r: np.ndarray, b: np.ndarray) -> None:
        h = w.shape[1] // 3
        zrh_to_rzn = lambda a: np.concatenate([a[h : 2 * h], a[:h], a[2 * h :]], axis=0)  # noqa: E731
        put(f"{prefix}.weight_ih_l{layer}", zrh_to_rzn(w[0]))
        put(f"{prefix}.weight_hh_l{layer}", zrh_to_rzn(r[0]))
        put(f"{prefix}.bias_ih_l{layer}", zrh_to_rzn(b[0, : 3 * h]))
        put(f"{prefix}.bias_hh_l{layer}", zrh_to_rzn(b[0, 3 * h :]))

    for part in ("enc", "erb_dec", "df_dec"):
        t, nodes = onnx_tensors(onnx_dir / f"{part}.onnx")
        for name, arr in t.items():  # weights exported under their module names
            if f"{part}.{name}" in sd and tuple(sd[f"{part}.{name}"].shape) == arr.shape:
                put(f"{part}.{name}", arr)
        convs = [n for n in nodes if n.op_type == "Conv" and len(n.input) == 3]  # BN-folded convs carry a bias
        grus = [n for n in nodes if n.op_type == "GRU"]
        matmuls = [n for n in nodes if n.op_type == "MatMul" and n.input[1] in t]
        plan = {
            "enc": ["erb_conv0.1:erb_conv0.2", "erb_conv1.2:erb_conv1.3", "erb_conv2.2:erb_conv2.3",
                    "erb_conv3.2:erb_conv3.3", "df_conv0.2:df_conv0.3", "df_conv1.2:df_conv1.3"],
            "erb_dec": ["conv3p.0:conv3p.1", "convt3.2:convt3.3", "conv2p.0:conv2p.1", "convt2.1:convt2.2",
                        "conv1p.0:conv1p.1", "convt1.1:convt1.2", "conv0p.0:conv0p.1", "conv0_out.1:conv0_out.2"],
            "df_dec": ["df_convp.2:df_convp.3"],
        }[part]
        assert len(convs) == len(plan), (part, len(convs), len(plan))
        for node, spec in zip(convs, plan):
            conv, bn = spec.split(":")
            folded(f"{part}.{conv}", f"{part}.{bn}", t[node.input[1]], t[node.input[2]])
        gru_prefix = {"enc": "enc.emb_gru.gru", "erb_dec": "erb_dec.emb_gru.gru", "df_dec": "df_dec.df_gru.gru"}[part]
        for layer, node in enumerate(grus):
            gru(gru_prefix, layer, t[node.input[1]], t[node.input[2]], t[node.input[3]])
        fc = {"enc": "enc.lsnr_fc.0", "df_dec": "df_dec.df_fc_a.0"}.get(part)
        if fc:
            (mm,) = matmuls
            put(f"{fc}.weight", t[mm.input[1]].T)
            add = next(n for n in nodes if n.op_type == "Add" and mm.output[0] in n.input)
            bias = next(t[i] for i in add.input if i in t)
            put(f"{fc}.bias", np.asarray(bias, np.float32).reshape(-1))
    model.load_state_dict(sd)
    return model.eval(), onnx_dir


# ----------------------------------------------------------------------------- validation


def reference_sequence(model: nn.Module, erb: Tensor, spec: Tensor):
    """Upstream full-sequence modules: mask [T,32], coefs [T,5,96,2], lsnr [T]."""
    with torch.inference_mode():
        e0, e1, e2, e3, emb, c0, lsnr = model.enc(erb, spec)
        m = model.erb_dec(emb, e3, e2, e1, e0)
        c = model.df_out_transform(model.df_dec(emb, c0))
    return m[0, 0], c[0].permute(1, 0, 2, 3), lsnr[0, :, 0]


def check_ll_against_onnx(model: nn.Module, onnx_dir: Path, erb: Tensor, spec: Tensor) -> None:
    import onnxruntime as ort

    enc = ort.InferenceSession(str(onnx_dir / "enc.onnx"))
    erb_dec = ort.InferenceSession(str(onnx_dir / "erb_dec.onnx"))
    df_dec = ort.InferenceSession(str(onnx_dir / "df_dec.onnx"))
    e0, e1, e2, e3, emb, c0, lsnr = enc.run(None, {"feat_erb": erb.numpy(), "feat_spec": spec.numpy()})
    m = erb_dec.run(None, {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0})[0]
    coefs = df_dec.run(None, {"emb": emb, "c0": c0})[0]
    with torch.inference_mode():
        te = model.enc(erb, spec)
        tm = model.erb_dec(te[4], te[3], te[2], te[1], te[0])
        tc = model.df_dec(te[4], te[5])
    for name, a, b in (("lsnr", te[6], lsnr), ("erb_mask", tm, m), ("df_coefs", tc, coefs)):
        err = float(np.abs(a.numpy().reshape(-1) - np.asarray(b).reshape(-1)).max())
        print(f"  torch LL vs onnxruntime {name}: max abs err {err:.2e}")
        if err > 1e-3:
            raise RuntimeError(f"recovered LL weights disagree with ONNX on {name}")


def random_features(rng, t: int) -> tuple[Tensor, Tensor]:
    erb = torch.from_numpy((rng.standard_normal((1, 1, t, 32)) * 0.3).astype(np.float32))
    spec = torch.from_numpy((rng.standard_normal((1, 2, t, 96)) * 0.5).astype(np.float32))
    return erb, spec


def stream(net: StreamingDeepFilterNet3, erb: Tensor, spec: Tensor, run) -> tuple[list, list, list]:
    """Feed a feature sequence hop by hop through `run(inputs) -> outputs` (torch or Core ML)."""
    t = erb.shape[2]
    erb_buf = torch.zeros(1, 1, HISTORY, 32)
    spec_buf = torch.zeros(1, 2, HISTORY, 96)
    states = [torch.zeros(s) for s in net.states.values()]
    masks, coefs, lsnrs = [], [], []
    for i in range(t):
        erb_buf = torch.cat([erb_buf[:, :, 1:], erb[:, :, i : i + 1]], dim=2)
        spec_buf = torch.cat([spec_buf[:, :, 1:], spec[:, :, i : i + 1]], dim=2)
        out = run(erb_buf, spec_buf, states, i)
        masks.append(out[0].reshape(32))
        coefs.append(out[1].reshape(5, 96, 2))
        lsnrs.append(out[2].reshape(()))
        states = list(out[3:])
    return masks, coefs, lsnrs



def compare(tag: str, ref, got, tol: float, skip: int = 0) -> None:
    for name, r, g in zip(("erb_mask", "df_coefs", "lsnr"), ref, got):
        r = r[skip:].numpy().reshape(-1)
        g = torch.stack(g[skip:]).numpy().reshape(-1)
        err = float(np.abs(r - g).max())
        corr = float(np.corrcoef(r, g)[0, 1])
        print(f"  {tag} {name}: max abs err {err:.2e}, corr {corr:.6f}")
        if (name != "lsnr" and corr < 1 - tol) or (name == "lsnr" and err > 50 * tol):
            raise RuntimeError(f"{tag} mismatch on {name}")


# ----------------------------------------------------------------------------- export


def convert(model: nn.Module, out: Path, onnx_dir: Path | None) -> None:
    rng = np.random.default_rng(4)
    erb, spec = random_features(rng, 40)
    if onnx_dir is not None:
        check_ll_against_onnx(model, onnx_dir, erb, spec)

    net = StreamingDeepFilterNet3(model).eval()
    print(f"windows: erb {net.erb_frames} frames, spec {net.spec_frames}; states {net.states}")
    ref = reference_sequence(model, erb, spec)

    def run_torch(e, s, st, t):
        with torch.inference_mode():
            return net(e, s, *st, t_now=t)

    compare("streaming torch vs upstream", ref, stream(net, erb, spec, run_torch), 1e-5)

    example = (torch.zeros(1, 1, HISTORY, 32), torch.zeros(1, 2, HISTORY, 96), *(torch.zeros(s) for s in net.states.values()))
    with torch.inference_mode():
        traced = torch.jit.trace(net, example, strict=True)
    fp16 = np.float16
    state_names = list(net.states)
    ml = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        inputs=[ct.TensorType("feat_erb_buf", shape=(1, 1, HISTORY, 32), dtype=fp16),
                ct.TensorType("feat_spec_buf", shape=(1, 2, HISTORY, 96), dtype=fp16)]
        + [ct.TensorType(f"{n}_in", shape=s, dtype=fp16) for n, s in net.states.items()],
        outputs=[ct.TensorType(name=n, dtype=fp16) for n in ("erb_mask", "df_coefs", "lsnr")]
        + [ct.TensorType(name=f"{n}_out", dtype=fp16) for n in state_names],
    )
    if "while" in str(ml._spec.mlProgram).lower():  # noqa: SLF001
        raise RuntimeError("export still contains a loop")

    def run_coreml(e, s, st, t):
        feeds = {"feat_erb_buf": e.numpy().astype(fp16), "feat_spec_buf": s.numpy().astype(fp16)}
        feeds.update({f"{n}_in": x.numpy().astype(fp16) for n, x in zip(state_names, st)})
        o = ml.predict(feeds)
        keys = ["erb_mask", "df_coefs", "lsnr"] + [f"{n}_out" for n in state_names]
        return [torch.from_numpy(np.asarray(o[k], np.float32)) for k in keys]

    # The exported graph has no start-of-stream zeroing; compare it against the torch stream.
    n = 20
    torch_plain = stream(net, erb[:, :, :n], spec[:, :, :n], lambda e, s, st, t: run_torch(e, s, st, None))
    ref_plain = tuple(torch.stack(x) for x in torch_plain)
    compare("Core ML fp16 vs torch stream", ref_plain, stream(net, erb[:, :, :n], spec[:, :, :n], run_coreml), 5e-3)
    out.parent.mkdir(parents=True, exist_ok=True)
    ml.save(str(out))
    print(f"saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("std", "ll"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.variant == "std":
        convert(load_std(), a.out, None)
    else:
        model, onnx_dir = load_ll()
        convert(model, a.out, onnx_dir)


if __name__ == "__main__":
    main()
