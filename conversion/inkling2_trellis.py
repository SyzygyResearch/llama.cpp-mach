"""Majorana 1: an Inkling 2 checkpoint whose weights ship as packed trellis code streams (format inkling_packed_v1).

The codes are written to the GGUF as they are and decoded inside ggml_trellis_mm / ggml_trellis_get_rows (see
ggml.h). Every other tensor of the text model is in extras.safetensors and converts the usual way.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from safetensors import safe_open

FORMAT = "inkling_packed_v1"
TILE = 16
FP4_DEN = 2688.0
CHAT_START = 200000

# v1 codes: two 6-bit multiplicative hashes of the state index a 127-entry symmetric table
V1_HASH = {1: (0x9097, 0x97AE), 2: (0x7AE6, 0xC8B3), 3: (0x7474, 0xAB1D), 4: (0x6A78, 0x85CF)}
V4_RATES = {"v4_050": 0.50, "v4_075": 0.75, "v4_100": 1.00, "v4_125": 1.25, "v4_150": 1.50,
            "v4_175": 1.75, "v4_200": 2.00, "v4_225": 2.25, "v4_250": 2.50}
V1_RATES = {"v1_100": 1, "v1_200": 2, "v1_300": 3, "v1_400": 4}

KIND_HASH, KIND_NVFP4, KIND_VHASH = 0, 2, 3
# computed 4-wide code (codebook v4_kind "cc_m2hi_q256"): the high halves of two 32-bit products of the state give 4 bytes, each indexes one shared 256-entry table; the multipliers, as signed int32 for the desc tensor
V4CC_KIND = "cc_m2hi_q256"
V4CC_HASH = (0x9E3779B1 - (1 << 32), 0x85EBCA6B - (1 << 32))


def is_packed(dir_model: Path) -> bool:
    lp = dir_model / "packed" / "experts" / "L00.safetensors"
    if not lp.is_file():
        return False
    with safe_open(str(lp), framework="numpy") as fh:
        return (fh.metadata() or {}).get("format") == FORMAT


def _load(path: Path) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    with safe_open(str(path), framework="pt") as fh:
        meta = dict(fh.metadata() or {})
        data = {k: fh.get_tensor(k) for k in fh.keys()}
    return meta, data


def _np(t: torch.Tensor, dtype) -> np.ndarray:
    if t.dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    return t.contiguous().numpy().astype(dtype, copy=False) if t.dtype != torch.bfloat16 else t.float().numpy().astype(dtype)


def _e2m5_table(codes: np.ndarray) -> np.ndarray:
    """The 127-entry table of a v1 code from its 64 E2M5 bytes (exact in F16)."""
    u = codes.astype(np.int64)
    mag = u & 0x7F
    e = mag >> 5
    m = (mag & 31).astype(np.float64)
    v = np.where(e == 0, m / 32.0, (1.0 + m / 32.0) * np.power(2.0, e - 1))
    v = np.where(u & 0x80, -v, v) / 2.0
    t_lo = v.astype(np.float32)
    assert t_lo.size == 64, "v1 table must have 64 entries"
    full = np.concatenate([t_lo, -t_lo[:-1][::-1]]).astype(np.float16)
    assert np.array_equal(full.astype(np.float32), np.concatenate([t_lo, -t_lo[:-1][::-1]])), "v1 table not exact in F16"
    return full


def _dequant_u8(q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    lo32, hi32 = lo.astype(np.float32), hi.astype(np.float32)
    span = hi32 - lo32
    out = lo32 + (q.astype(np.float32) / np.float32(255.0)) * span
    return np.where(span < 1e-12, np.broadcast_to(lo32, out.shape), out).astype(np.float32)


def _rot(block: int, dim: int) -> int:
    return dim if block <= 0 else block


class TrellisWeight:
    """The components of one trellis-coded weight: a stack of n_mat matrices of m x n."""

    def __init__(self, m: int, n: int):
        self.m, self.n = m, n
        self.words: list[np.ndarray] = []
        self.n_words = 0
        self.desc: list[list[int]] = []
        self.gamma: list[np.ndarray] = []
        self.signs: list[np.ndarray] = []
        self.scale: list[float] = []

    def add(self, kind: int, bits: int, words: np.ndarray, lut_off: int, hash_ab: tuple[int, int], gamma: np.ndarray,
            su: np.ndarray, sv: np.ndarray, scale: float, gamma_mode: int = 0) -> None:
        words = np.ascontiguousarray(words).reshape(-1).view(np.int16)
        assert self.n_words + words.size < 2**31
        self.desc.append([kind, bits, self.n_words, lut_off, hash_ab[0], hash_ab[1], gamma_mode, 0])
        self.words.append(words)
        self.n_words += words.size
        assert gamma.size == self.m // TILE + self.n // TILE
        self.gamma.append(gamma.astype(np.float16).reshape(-1))
        assert su.size == self.n // 8 and sv.size == self.m // 8
        self.signs.append(np.concatenate([su.reshape(-1), sv.reshape(-1)]).view(np.int8))
        self.scale.append(float(scale))

    def tensors(self, base: str, sfx: str = "") -> dict[str, np.ndarray]:
        return {
            f"{base}.trellis_codes{sfx}": np.concatenate(self.words),
            f"{base}.trellis_desc{sfx}":  np.array(self.desc, dtype=np.int32),
            f"{base}.trellis_gamma{sfx}": np.stack(self.gamma),
            f"{base}.trellis_signs{sfx}": np.stack(self.signs),
            f"{base}.trellis_scale{sfx}": np.array(self.scale, dtype=np.float32),
        }


class InklingPacked:
    """Reads a packed Majorana 1 directory into GGUF trellis tensors."""

    def __init__(self, dir_model: Path, hparams: dict):
        self.dir = dir_model
        self.packed = dir_model / "packed"
        self.n_layer = hparams["num_hidden_layers"]
        self.n_expert = hparams["n_routed_experts"]
        self.hidden = hparams["hidden_size"]
        self.inter = hparams.get("moe_intermediate_size", hparams.get("intermediate_size"))
        self.vocab = hparams["vocab_size"]
        cb_meta, cb = _load(self.packed / "experts" / "codebook.safetensors")
        luts: list[np.ndarray] = []
        self.lut_off: dict[str, int] = {}
        off = 0
        self.v4cc = cb_meta.get("v4_kind") == V4CC_KIND
        if self.v4cc:
            t = _np(cb["v4cc.t256"], np.float16)
            assert t.shape == (256,), ("v4cc.t256", t.shape)
            self.lut_off["v4cc"] = off
            luts.append(t)
            off += t.size
        for K in (1, 2, 3, 4):
            for side in ("e", "s"):
                key = f"v1.{side}.k{K}"
                if key in cb:
                    t = _e2m5_table(_np(cb[key], np.uint8))
                    self.lut_off[key] = off
                    luts.append(t)
                    off += t.size
        self.lut = np.concatenate(luts)
        self.rot: dict[str, tuple[int, int]] = {}

    # ---- experts ------------------------------------------------------------------------------------------------
    def experts(self, il: int) -> dict[str, tuple[TrellisWeight, tuple[int, int]]]:
        meta, data = _load(self.packed / "experts" / f"L{il:02d}.safetensors")
        rot_blocks = json.loads(meta["rot_blocks"])
        H, F = self.hidden, self.inter
        shape = {"gate": (F, H), "up": (F, H), "down": (H, F)}
        entries: dict[tuple[str, int], tuple] = {}
        for g in json.loads(meta["groups"]):
            proj, code = g["proj"], g["code"]
            pfx = f"{proj}.{code}"
            m, n = shape[proj]
            e_ids = _np(data[f"{pfx}.e_ids"], np.int64)
            tr = _np(data[f"{pfx}.trellis"], np.int16)
            wg = _np(data[f"{pfx}.wave_gamma"], np.float16)
            ws = _np(data[f"{pfx}.wscale"], np.float32).reshape(-1)
            su = _np(data[f"{pfx}.su_bits"], np.uint8)
            sv = _np(data[f"{pfx}.sv_bits"], np.uint8)
            if code in V4_RATES:
                if not self.v4cc:
                    raise ValueError(f"L{il} {pfx}: 4-wide codes need the computed codebook (v4_kind {V4CC_KIND!r}); "
                                     "this release uses the older lookup-table code, which is not supported")
                kind, bits, lut, ab = KIND_VHASH, int(round(V4_RATES[code] * 4)), self.lut_off["v4cc"], V4CC_HASH
                steps = 64
            else:
                K = V1_RATES[code]
                kind, bits, lut, ab = KIND_HASH, K, self.lut_off[f"v1.e.k{K}"], V1_HASH[K]
                steps = 256
            assert tr.shape == (e_ids.size, (m // TILE) * (n // TILE), steps * bits // 16), (pfx, tr.shape)
            for j, e in enumerate(e_ids.tolist()):
                key = (proj, e)
                assert key not in entries, f"L{il} {proj} expert {e} coded twice"
                entries[key] = (kind, bits, tr[j], lut, ab, wg[j], su[j], sv[j], float(ws[j]))
        for u in json.loads(meta.get("fp4", "[]")):
            proj, e = u["proj"], int(u["e"])
            pfx = f"fp4.{proj}.{e}"
            m, n = shape[proj]
            q = _np(data[f"{pfx}.codes"], np.uint8).reshape(m, n // 2)
            s = _np(data[f"{pfx}.scales"], np.uint8).reshape(m, n // 16)
            amax = torch.from_numpy(_np(data[f"{pfx}.amax"], np.float32).reshape(-1)[:1])
            scale = float((amax / FP4_DEN).item())
            if f"{pfx}.mult" in data:
                mult = _np(data[f"{pfx}.mult"], np.float32).reshape(-1)
                assert mult.size == 1, f"L{il} {pfx}: only a scalar multiplier is supported"
                scale *= float(mult[0])
            key = (proj, e)
            entries[key] = (KIND_NVFP4, 0, np.concatenate([q.reshape(-1), s.reshape(-1)]), 0, (0, 0),
                            np.ones(m // TILE + n // TILE, np.float16), np.zeros(n // 8, np.uint8), np.zeros(m // 8, np.uint8), scale)
        out = {}
        for name, projs in (("ffn_gate_up_exps", ("gate", "up")), ("ffn_down_exps", ("down",))):
            m, n = shape[projs[0]]
            rots = {tuple(rot_blocks[p]) for p in projs}
            assert len(rots) == 1, f"L{il}: gate and up use different rotations {rots}"
            r_in, r_out = rots.pop()
            w = TrellisWeight(m, n)
            for e in range(self.n_expert):
                for p in projs:
                    assert (p, e) in entries, f"L{il} {p} expert {e} is missing"
                    kind, bits, words, lut, ab, gam, su, sv, sc = entries[(p, e)]
                    w.add(kind, bits, words, lut, ab, gam, su, sv, sc)
            out[name] = (w, (_rot(r_in, n), _rot(r_out, m)))
        return out

    # ---- dense non-expert weights ---------------------------------------------------------------------------------
    def dense(self) -> tuple[dict[str, tuple[TrellisWeight, tuple[int, int], np.ndarray | None, np.ndarray | None]], dict[str, Callable[[], torch.Tensor]]]:
        """Trellis-coded weights by HF key, and the MXFP8 spine tensors as exact BF16 by HF key."""
        coded: dict = {}
        plain: dict[str, Callable[[], torch.Tensor]] = {}
        ameta, adata = _load(self.packed / "ne" / "attn.safetensors")
        smeta, sdata = _load(self.packed / "ne" / "spine.safetensors")
        specs = [(spec, adata) for spec in json.loads(ameta["entries"])] + [(spec, sdata) for spec in json.loads(smeta["trellis"])]
        for spec, d in specs:
            pfx, m, n = spec["pfx"], int(spec["m"]), int(spec["n"])
            tr = _np(d[f"{pfx}.trellis"], np.int16)
            assert tr.shape == (1, (m // TILE) * (n // TILE), 64), (pfx, tr.shape)
            ws = _np(d[f"{pfx}.wscale"], np.float32).reshape(-1)[0]
            w = TrellisWeight(m, n)
            # the release scales the output by the F16 rounding of the weight scale
            w.add(KIND_HASH, 4, tr[0], self.lut_off["v1.s.k4"], V1_HASH[4], _np(d[f"{pfx}.wave_gamma"], np.float16)[0],
                  _np(d[f"{pfx}.su_bits"], np.uint8)[0], _np(d[f"{pfx}.sv_bits"], np.uint8)[0], float(np.float16(ws)))
            in_scale = out_scale = None
            if spec.get("has_rc", False):
                out_scale = _dequant_u8(_np(d[f"{pfx}.r_u8"], np.uint8), _np(d[f"{pfx}.r_lo"], np.float16), _np(d[f"{pfx}.r_hi"], np.float16)).reshape(-1)
                c = _dequant_u8(_np(d[f"{pfx}.c_u8"], np.uint8), _np(d[f"{pfx}.c_lo"], np.float16), _np(d[f"{pfx}.c_hi"], np.float16)).reshape(-1)
                in_scale = np.repeat(c, TILE).astype(np.float32)
                assert out_scale.size == m and in_scale.size == n
            coded[spec["key"]] = (w, (_rot(int(spec["rot_in"]), n), _rot(int(spec["rot_out"]), m)), in_scale, out_scale)
        for spec in json.loads(smeta["mxfp8"]):
            v, s = sdata[f"{spec['pfx']}.v"], sdata[f"{spec['pfx']}.s"]

            def gen(v=v, s=s) -> torch.Tensor:
                vv = v.view(torch.float8_e4m3fn) if v.dtype == torch.uint8 else v
                e = s.to(torch.int32) - 127
                return (vv.float() * torch.exp2(e.float()).repeat_interleave(32, dim=-1)).to(torch.bfloat16)
            plain[spec["key"]] = gen
        return coded, plain

    # ---- token embedding ------------------------------------------------------------------------------------------
    def embedding(self) -> dict[str, np.ndarray]:
        _, d = _load(self.packed / "ne" / "embed.safetensors")
        fmt = _np(d["row_format"], np.int64)
        sc = _np(d["row_scale"], np.float16).copy()
        assert fmt.size == self.vocab, (fmt.size, self.vocab)
        chunks = self.hidden // 256
        rows = np.zeros((fmt.size, 2), np.int32)
        codes, off = [], 0
        luts, desc = [], []
        for K in (1, 2, 3, 4):
            desc.append([KIND_HASH, K, 0, 127 * (K - 1), V1_HASH[K][0], V1_HASH[K][1], 0, 0])
            luts.append(self.lut[self.lut_off[f"v1.s.k{K}"]:][:127])
            idx = np.nonzero(fmt == K)[0]
            if idx.size == 0:
                continue
            pk = _np(d[f"pk.k{K}"], np.int16)
            assert pk.shape == (idx.size * chunks, 16 * K), (K, pk.shape)
            per_row = chunks * 16 * K
            rows[idx, 0] = off + np.arange(idx.size, dtype=np.int64) * per_row
            rows[idx, 1] = K - 1
            codes.append(pk.reshape(-1))
            off += pk.size
        # rows the release leaves undecoded read as zero
        sc[(fmt < 1) | (fmt > 4)] = 0
        assert off < 2**31
        return {
            "token_embd.trellis_codes": np.concatenate(codes),
            "token_embd.trellis_rows":  rows,
            "token_embd.trellis_desc":  np.array(desc, np.int32),
            "token_embd.trellis_scale": sc,
            "token_embd.trellis_signs": _np(d["signs_bits"], np.uint8).view(np.int8),
            "token_embd.trellis_lut":   np.concatenate(luts),
        }

    # ---- output head ----------------------------------------------------------------------------------------------
    def head(self) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
        meta, d = _load(self.packed / "head" / "unembed.safetensors")
        H = self.hidden
        nb = H // TILE
        rot_blk = int(meta["rot_blk"])
        n_rows = int(meta["n_rows"])
        order = _np(d["active_order"], np.int64)
        k_grp = _np(d["k_grp"], np.int64)
        sv = _np(d["sv_f16"], np.float32)
        su_bits = _np(d["signs_bits"], np.uint8)
        gq = np.ones((self.vocab, H // 256), np.float32)
        if "hgs_u8" in d:
            grp, nv = int(meta["hgs_group"]), int(meta["hgs_rows"])
            assert grp == 256
            gq[:nv] = _dequant_u8(_np(d["hgs_u8"], np.uint8), _np(d["hgs_lo"], np.float16)[:, None], _np(d["hgs_hi"], np.float16)[:, None])
        chat = _np(d["chat_bf16"], np.float32)
        out: dict[str, np.ndarray] = {}
        zpos: list[np.ndarray] = []
        rs: list[np.ndarray] = []
        g_out = 0
        for K in (1, 2, 3, 4):
            g_idx = np.nonzero(k_grp == K)[0]
            if g_idx.size == 0:
                continue
            pk = _np(d[f"pk.k{K}"], np.int16).reshape(g_idx.size, nb, 16 * K)
            gam = np.maximum(_np(d[f"col_gammas.k{K}"], np.float16).astype(np.float32), np.float32(1e-7)).astype(np.float16)
            m = g_idx.size * TILE
            r_sorted = (g_idx[:, None] * TILE + np.arange(TILE)[None, :]).reshape(-1)
            w = TrellisWeight(m, H)
            gamma = np.zeros(m // TILE + nb, np.float16)
            gamma[:nb] = gam
            w.add(KIND_HASH, K, pk, self.lut_off[f"v1.s.k{K}"], V1_HASH[K], gamma, su_bits, np.full(m // 8, 0xFF, np.uint8), 1.0, gamma_mode=1)
            out.update(w.tensors("output", f"_{g_out}"))
            vocab_row = np.where(r_sorted < n_rows, order[np.minimum(r_sorted, n_rows - 1)], -1)
            rbs = np.where(vocab_row[:, None] >= 0, gq[np.maximum(vocab_row, 0)], 1.0).astype(np.float32)
            out[f"output.trellis_rbs_{g_out}"] = rbs
            zpos.append(vocab_row)
            rs.append(sv[r_sorted])
            g_out += 1
        vocab_rows = np.concatenate(zpos)
        n_z = vocab_rows.size
        idx = np.full(self.vocab, n_z + chat.shape[0], np.int32)
        live = vocab_rows >= 0
        idx[vocab_rows[live]] = np.nonzero(live)[0]
        idx[CHAT_START:CHAT_START + chat.shape[0]] = n_z + np.arange(chat.shape[0])
        out["output.trellis_rs"] = np.concatenate(rs).astype(np.float32)
        out["output.trellis_idx"] = idx
        out["output.trellis_dense"] = chat
        return out, (_rot(rot_blk, H), 1)
