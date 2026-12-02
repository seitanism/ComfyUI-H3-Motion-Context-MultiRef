"""H3 Latent 0 Attention.

Ported from Geiru Keystone Attention (roycho87/geiru_context_suite, GPL-3.0) for this pack.

Every token's attention is one pie that adds up to 100%: prompt, reference pictures, audio, the new frames,
the carried context (held frames from the last clip) and latent 0 (shot 1's clean latent 0, locked in by
H3 Motion Context Noise's latent 0 protection). This node leaves every slice exactly the size H3 would make it,
except one: the slice shared by latent 0 and the carried context. Inside that slice only, `balance` moves
attention from the carried context to latent 0 (balance > 1) or back (balance < 1). Prompt, references,
audio and the new frames keep exactly what they would normally get.

How it works (per attention call, per token, per head, exact):
- One normal attention pass, with two extra value channels that read out latent 0's share (pK) and the
  context's share (pC) of each token's attention.
- Two small passes over only latent 0 keys and only the context keys give what each part contributes.
- Inside the shared slice S = pK + pC, latent 0 gets S * b*pK / (b*pK + pC) instead of pK; the context
  gets the rest of S. The output is corrected by that shift. Everything outside S is untouched.

Needs H3 Motion Context Noise in front with latent_0_protection on (its latent output goes into `latent`).
With degradation_protection or latent_0_protection off there's no protected latent 0, and this node passes through.
"""

import logging
import math
import re
import types

import torch
import torch.nn.functional as F

import comfy.ldm.modules.attention as comfy_attention
import comfy.model_management
import comfy.patcher_extension
import comfy.quant_ops

WHO = "H3 Latent 0 Attention"

# Which ways of doing the balanced attention work on this machine: None = not tried yet, True / False once known.
_WORKS = {"sage": None, "own": None, "torch": None, "mask": None, "flash": None}
_HAS_FLASH = {}



def _skips_attention(fn):
    """True for a whole-block replacement that does its own attention and never calls the block's attention forward
    (MAINodes' H3 Streamed Blocks), so an attention patch on that block would be skipped."""
    f = getattr(fn, "__func__", fn)
    mod = str(getattr(f, "__module__", "") or "") + " " + str(getattr(getattr(f, "__code__", None), "co_filename", "") or "")
    return "vram_lab" in mod

def _stream_cfg(fn):
    """The settings of a MAINodes H3 Streamed Blocks replacement (read from its closure), or None."""
    f = getattr(fn, "__func__", fn)
    for cell in getattr(f, "__closure__", None) or ():
        try:
            c = cell.cell_contents
        except ValueError:
            continue
        if isinstance(c, dict) and "q_chunk" in c and "kv_block" in c:
            return c
    return None


def _stream_takes_override(cfg):
    """True when the streamed block does its attention through ComfyUI's attention function (its exact bf16 mode),
    where an attention override is honoured. Its approximate K/V stores and kv_block use their own kernels."""
    return cfg is not None and not cfg.get("kv_block") and not any(
        cfg.get(k) for k in ("kv_int8", "kv_sage", "kv_fp4", "kv_mix"))


def _torch_lse(q, k, v, scale):
    """PyTorch's memory-efficient attention kernel, which also returns each row's log-sum-exp. q, k, v: [B, H, T, D]."""
    o, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, False, scale=scale)[:2]
    return o, lse.float()[..., :q.shape[2]]


def _flash_lse(q, k, v, scale):
    """PyTorch's flash attention kernel, which also returns each row's log-sum-exp. It's what ComfyUI's PyTorch
    attention runs on for fp16 / bf16 where PyTorch is built with it (Linux; the Windows builds are not), so the
    balanced attention takes one full pass there instead of two. From claudia (TSC). q, k, v: [B, H, T, D]."""
    r = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False, scale=scale)
    return r[0], r[1].float()[..., :q.shape[2]]


def _has_flash(q):
    """Whether PyTorch's flash kernel runs for this device and dtype (checked once, quietly, with a tiny call)."""
    ck = (str(q.device), str(q.dtype))
    if ck not in _HAS_FLASH:
        try:
            t = torch.zeros(1, 1, 8, 8, device=q.device, dtype=q.dtype)
            _flash_lse(t, t, t, 8 ** -0.5)
            _HAS_FLASH[ck] = True
        except Exception:
            _HAS_FLASH[ck] = False
    return _HAS_FLASH[ck]


def _sage_lse(q, k, v, scale):
    """Sage attention that also returns each row's log-sum-exp (natural log, of the scaled scores)."""
    from sageattention import sageattn
    o, lse = sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=scale, return_lse=True)
    return o, lse.float().reshape(q.shape[0], q.shape[1], -1)[..., :q.shape[2]]


def _sage_plain(q, k, v):
    """Plain Sage attention, for cards where Sage can't return the log-sum-exp. q, k, v and the output: [B, H, T, D]."""
    from sageattention import sageattn
    return sageattn(q, k, v, tensor_layout="HND", is_causal=False)


def _under_sparse(override):
    """ComfyUI's Model Sparse Attention puts its own attention override on the hook. Returns (it is that one,
    the override that was there before it or None)."""
    if not getattr(override, "__module__", "").endswith("nodes_sparse_attention"):
        return False, None
    try:
        under = override.__closure__[override.__code__.co_freevars.index("previous")].cell_contents
    except Exception:
        under = None
    return True, under


def _is_oom(exc):
    return isinstance(exc, getattr(comfy.model_management, "OOM_EXCEPTION", ())) or "out of memory" in str(exc).lower()


_GROUP_CAP = {}     # tokens in the call -> the most heads that fitted at once, learned when the card was full


def _by_head_groups(run, put, sizes, tokens):
    """Do the attention one head group at a time (heads are independent, so the result is the same). When a group
    doesn't fit on the card it is split in two and tried again, down to one head; the size that fitted is kept for
    later calls of the same length, so they start there."""
    cap = _GROUP_CAP.get(tokens)
    work, hs = [], 0
    for size in sizes:
        a, he = hs, hs + size
        while cap and he - a > cap:
            work.append((a, a + cap))
            a += cap
        work.append((a, he))
        hs = he
    while work:
        a, b = work.pop(0)
        full = False
        try:
            o = run(a, b)
        except Exception as exc:
            if not _is_oom(exc) or b - a <= 1:
                raise
            full = True
        if full:
            half = (b - a + 1) // 2
            if _GROUP_CAP.get(tokens) != half:
                logging.info("[%s] the card was full; doing this attention in smaller head groups (%d heads at a "
                             "time instead of %d)", WHO, half, b - a)
            _GROUP_CAP[tokens] = min(half, _GROUP_CAP.get(tokens) or half)
            _make_room(quiet=True)
            # everything still to do in this call is cut to the new size too, so the groups after this one don't
            # each have to fail before they are split
            cap = _GROUP_CAP[tokens]
            todo, work = [(a, b)] + work, []
            for x, y in todo:
                while y - x > cap:
                    work.append((x, x + cap))
                    x += cap
                work.append((x, y))
            continue
        put(a, b, o)
        del o


def _make_room(quiet=False):
    """Give back the memory PyTorch is holding but not using. Models stay where they are: this runs in the middle of
    a block, where moving the model that is running isn't safe."""
    try:
        import gc
        if not quiet:
            logging.info("[%s] the card was full during the balanced attention; clearing unused memory and "
                         "trying again", WHO)
        gc.collect()
        comfy.model_management.soft_empty_cache()
    except Exception as exc:
        logging.warning("[%s] could not clear memory: %s", WHO, exc)


def _try(name, what, fn):
    """Run one way of doing the balanced attention. The first time it fails it's switched off (and the next way is
    used); once it has worked, a later error is a real one and is raised."""
    if _WORKS[name] is False:
        return None
    full = False
    try:
        r = fn()
    except Exception as exc:
        if _is_oom(exc):                              # running out of memory says nothing about whether this way works
            full = True
        elif _WORKS[name]:
            raise
        else:
            _WORKS[name] = False
            logging.warning("[%s] %s doesn't work here (%s), using the next way (slower) until ComfyUI restarts",
                            WHO, what, exc)
            return None
    if full:
        # outside the except block, so the failed attempt's tensors are already let go. The card was full:
        # ask ComfyUI to give some memory back and try this once more; a second failure is raised as usual
        _make_room()
        r = fn()
    if _WORKS[name] is None:
        _WORKS[name] = True
        logging.info("[%s] balanced attention: %s", WHO, what)
    return r


KEY = "h3_latent0_attention"
BLEND_SLICE = 8192      # tokens per slice in the last step of the balance (keeps its temporaries small)

# The blocks found to carry brightness on H3 (block map, NerdNotes test 21, Nov 2026).
BRIGHTNESS_BLOCKS = "31-33, 36-38, 40-41, 44, 47"
BLOCK_MODES = ["brightness blocks", "custom blocks"]
ATTENTION_GROUPS = ["context group", "full attention"]


def parse_blocks(text):
    """'31-33, 36-38, 47' or '31,32,33' or '31 - 33 ,47' -> sorted list of block numbers. Spaces don't matter."""
    text = re.sub(r"\s*-\s*", "-", str(text or ""))
    out = set()
    for part in re.split(r"[,;\s]+", text):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out.update(range(min(a, b), max(a, b) + 1))
        elif part.isdigit():
            out.add(int(part))
        else:
            raise ValueError(f"[{WHO}] can't read '{part}' in blocks. Use numbers and ranges, like 31-33, 36-38, 47")
    return sorted(out)


def _ranges(blocks):
    out, i = [], 0
    while i < len(blocks):
        j = i
        while j + 1 < len(blocks) and blocks[j + 1] == blocks[j] + 1:
            j += 1
        out.append(str(blocks[i]) if i == j else f"{blocks[i]}-{blocks[j]}")
        i = j + 1
    return ", ".join(out)


def _held_video_latents(denoise_mask, latent_t):
    """bool [latent_t, H, W] (latent grid) - True where the video latent is held, or None."""
    if denoise_mask is None:
        return None
    m = denoise_mask[0, 0].to(torch.float32)
    if m.dim() != 3:
        return None
    if m.shape[0] != latent_t:
        return None
    return m < 0.5


class MiniMaxH3Latent0Attention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The model, after your other model patches (right before the guider)."}),
            "latent": ("LATENT", {"tooltip": "H3 Motion Context Noise's latent output. Tells this node which latent is "
                                             "latent 0 (when latent_0_protection is on). Only read: the "
                                             "latent still goes from Motion Context Noise to the sampler as before."}),
            "balance": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 100000.0, "step": 0.01, "round": 0.01,
                "tooltip": "A weight on latent 0. 20 = each latent 0 token counts 20 times as much as it "
                           "normally would when attention is shared out. 1 = off.\n"
                           "context group: shares out only between latent 0 and the other held frames, so 20 ends up as "
                           "about 4x latent 0's normal attention (tops out around 6x).\n"
                           "full attention: shares out with everything, so 20 ends up as about 8x (no limit).\n"
                           "Measured on the brightness blocks; varies by scene. The console shows the exact amount for "
                           "your shot when sampling starts."}),
            "block_mode": (BLOCK_MODES, {"default": "brightness blocks",
                "tooltip": "brightness blocks = the 11 blocks found to carry brightness (31-33, 36-38, 40-41, 44, 47). "
                           "custom blocks = type your own below."}),
            "blocks": ("STRING", {"default": BRIGHTNESS_BLOCKS, "multiline": False,
                "tooltip": "Which transformer blocks (0-49) to apply it in, for custom blocks. Ranges and single "
                           "numbers, commas between: 31-33, 36-38, 47  or  31,32,33. Spaces don't matter."}),
            "enabled": ("BOOLEAN", {"default": True}),
            "attention_group": (ATTENTION_GROUPS, {"default": "context group",
                "tooltip": "Which group gives up attention so latent 0 can pull harder.\n"
                           "context group (default, recommended): only the other held frames give it up; the prompt, "
                           "references, audio and new frames keep their exact share. Holds latent 0's look best, "
                           "at the cost of a slight sampling slowdown (about 5-10%).\n"
                           "full attention: everything gives up a little, like a normal attention change. Close to no speed cost on any attention, but holds "
                           "latent 0's look less well."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "conditioning/minimax"
    DESCRIPTION = ("Moves attention between latent 0 and the carried context only, keeping every other part of "
                   "H3's attention exactly the same. Plug H3 Motion Context Noise's latent into latent (latent_0_protection "
                   "on). Works with any attention setup (plain, Kijai's low "
                   "VRAM or Sage patches): on its own blocks it does the balanced attention itself, only where the balance "
                   "applies, and leaves everything else to whatever attention is set.")

    def patch(self, model, latent, balance, block_mode, blocks, enabled, attention_group="context group", **_old_settings):
        # **_old_settings: start_step / end_step from older workflows are ignored
        whole = str(attention_group).strip().lower().startswith("full")
        if not enabled or abs(balance - 1.0) < 1e-6:
            return (model,)
        slots = sorted(set(int(s) for s in (latent.get("h3_latent0_slots") or []))) if isinstance(latent, dict) else []
        has_back = False
        if not slots:
            print(f"[{WHO}] no protected latent 0 on this shot (first shot, protection off, or Motion Context Noise not in "
                  f"front) - passing through")
            return (model,)

        chosen = parse_blocks(BRIGHTNESS_BLOCKS if block_mode == "brightness blocks" else blocks)
        if not chosen:
            print(f"[{WHO}] no blocks given - passing through")
            return (model,)
        block_set = frozenset(chosen)
        print(f"[{WHO}] balance x{float(balance):g} on {len(chosen)} blocks ({block_mode}): {_ranges(chosen)}"
              f"{', taken from the full attention' if whole else ''}")

        b = float(balance)
        stats = {"logged": False}
        m = model.clone()

        # ComfyUI's Model Sparse Attention swaps a block's whole attention for its sparse one, which would skip this
        # node. On model calls where the balance applies, this node's blocks run with their normal attention instead;
        # every other block stays sparse.
        def keep_dense(topts):
            replace = topts.get("patches_replace")
            dit = replace.get("dit") if isinstance(replace, dict) else None
            if not dit:
                return
            new = None
            for i in chosen:
                fn = dit.get(("double_block", i))
                if fn is None or getattr(fn, "_latent0_keeps_dense", False):
                    continue

                def run(args, extra, _fn=fn, _i=i):
                    original = extra["original_block"]
                    if _skips_attention(_fn):
                        # a whole-block replacement that does its own attention (MAINodes' H3 Streamed Blocks)
                        topts = args.get("transformer_options") or {}
                        st = topts.get(KEY)
                        if not (st and st.get("on", True) and st.get("key") is not None):
                            return _fn(args, extra)
                        idx = indices(topts, args["img"].shape[0], args["img"].device)
                        if idx is None:
                            return _fn(args, extra)
                        if _stream_takes_override(_stream_cfg(_fn)):
                            # the streamed block stays as it is (chunked, low memory); each chunk's attention
                            # comes here through ComfyUI's attention override and gets the balance
                            if not stats.get("stream_note"):
                                stats["stream_note"] = True
                                logging.info("[%s] H3 Streamed Blocks is on: this node's blocks (%s) stay streamed, "
                                             "with the balance applied to each chunk's attention", WHO, _ranges(chosen))
                            ki, ci = idx
                            before = topts.get("optimized_attention_override")
                            if before is not None:
                                sparse, under = _under_sparse(before)
                                if sparse:
                                    before = under

                            def override(func, q, k, v, heads, mask=None, _before=before, **kw):
                                def plain(qg, kg, vg, hh, mk):
                                    if _before is not None:
                                        return _before(func, qg, kg, vg, hh, mask=mk, **kw)
                                    return func(qg, kg, vg, hh, mask=mk, **kw)
                                if mask is not None or not kw.get("skip_reshape") or q.dim() != 4:
                                    return plain(q, k, v, heads, mask)

                                def own(qg, kg, vg, mask=None):
                                    hh = qg.shape[1]
                                    o = plain(qg, kg, vg, hh, mask)
                                    return o.reshape(qg.shape[0], qg.shape[2], hh, -1).transpose(1, 2)
                                name = getattr(func, "__name__", "")
                                if _before is not None:
                                    route = "own"
                                elif name == "attention_sage":
                                    route = "sage"
                                elif name == "attention_pytorch":
                                    # no flash (Windows): PyTorch's efficient kernel in one pass. A little slower
                                    # than two passes of the model's own attention, but it needs no extra
                                    # value-sized tensor per chunk, and streamed blocks are there to save memory
                                    route = "flash" if _has_flash(q) else "torch"
                                else:
                                    route = "own"
                                return balanced(q, k, v, ki, ci, _i, route, own)

                            return _fn({**args, "transformer_options": {**topts, "optimized_attention_override": override}},
                                       extra)
                        # its approximate modes use their own attention kernels: on calls where the balance
                        # applies, this block runs H3's normal block so this node's attention is used (more
                        # memory on those blocks); every other call stays on the replacement
                        if not stats.get("stream_note"):
                            stats["stream_note"] = True
                            logging.info("[%s] H3 Streamed Blocks is on: on latent 0 calls this node's blocks "
                                         "(%s) run H3's normal block so the balance applies (more memory on "
                                         "those blocks); every other block stays streamed", WHO, _ranges(chosen))
                        # run the block itself (not ComfyUI's original_block, which also passes attention=,
                        # a keyword some block patches, e.g. Kijai's Low VRAM block, don't take)
                        blk = m.get_model_object("diffusion_model").blocks[_i]
                        return {"img": blk(args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                           transformer_options=topts)}

                    def plain(a):
                        st = (a.get("transformer_options") or {}).get(KEY)
                        if a.get("attention") is not None and st and st.get("on", True) and st.get("key") is not None:
                            a = {k: v for k, v in a.items() if k != "attention"}
                            if not stats.get("sparse_note"):
                                stats["sparse_note"] = True
                                logging.info("[%s] sparse attention is on: this node's blocks (%s) stay on normal "
                                             "attention so the balance applies; the other blocks stay sparse",
                                             WHO, _ranges(chosen))
                        return original(a)
                    return _fn(args, {**extra, "original_block": plain})
                run._latent0_keeps_dense = True
                if new is None:
                    new = dict(dit)
                new[("double_block", i)] = run
            if new is not None:
                topts["patches_replace"] = {**replace, "dit": new}

        # 1) wrapper: per model call, find latent 0 rows and the context rows (video rows only)
        def wrapper(executor, x, timestep, context, transformer_options={}, *args, **kwargs):
            state = {"key": None, "ctx": None, "cache": {}, "on": True}
            try:
                v = x[0] if isinstance(x, (list, tuple)) else x
                lt, lh, lw = v.shape[2], v.shape[3] + (v.shape[3] % 2), v.shape[4] + (v.shape[4] % 2)
                held = _held_video_latents(kwargs.get("denoise_mask"), lt)
                if held is not None:
                    held = F.pad(held.float(), (0, lw - held.shape[-1], 0, lh - held.shape[-2]), mode="replicate") > 0.5
                    held = held.reshape(lt, lh // 2, 2, lw // 2, 2).all(dim=4).all(dim=2)   # [lt, rows_h, rows_w]
                    anchor = torch.zeros(lt, dtype=torch.bool)
                    for s in slots:
                        if 0 <= s < lt:
                            anchor[s] = True
                    if has_back and held.shape[0] >= 1:
                        anchor[-1] = True
                    anchor &= held.reshape(lt, -1).all(dim=1).cpu()   # only fully held latents count as anchors
                    rows = held.reshape(lt, -1).cpu()
                    key = (anchor[:, None] & rows).reshape(-1)
                    ctx = (~anchor[:, None] & rows).reshape(-1)
                    if bool(key.any()) and bool(ctx.any()):
                        state["key"], state["ctx"] = key, ctx
            except Exception as exc:
                logging.warning("[%s] could not read the noise mask: %s", WHO, exc)
            transformer_options[KEY] = state
            if state["key"] is not None:
                try:
                    keep_dense(transformer_options)
                except Exception as exc:
                    logging.warning("[%s] could not keep its blocks off sparse attention: %s", WHO, exc)
            return executor(x, timestep, context, transformer_options, *args, **kwargs)

        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, wrapper)

        def indices(topts, seq_len, device):
            state = topts.get(KEY)
            layout = topts.get("minimax_h3_layout")
            if not state or not state.get("on", True) or state["key"] is None or layout is None or getattr(layout, "seq_len", None) != seq_len:
                return None
            ck = (id(layout), str(device))
            if ck in state["cache"]:
                return state["cache"][ck]
            res = None
            for a, z, kind in layout.segments:
                if kind == "video" and state["key"].numel() == z - a:
                    ki = torch.nonzero(state["key"]).flatten() + a
                    ci = torch.nonzero(state["ctx"]).flatten() + a
                    res = (ki.to(device), ci.to(device))
                    break
            state["cache"][ck] = res
            return res

        # 2) the balanced attention, for one head group: q, k, v are [1, h, T, D]. Whichever way is used, it needs
        #    the normal output, each token's latent 0 share and context share, and what latent 0 and the context
        #    each contribute (two small passes over only those keys). The ways, fastest that fits first:
        #    - "sage": where Sage is this block's attention. One Sage pass that also returns each row's log-sum-exp;
        #      the shares are exp(log-sum-exp of that part - log-sum-exp of everything).
        #    - "flash": ComfyUI's PyTorch attention where PyTorch has its flash kernel. One flash pass that also returns
        #      each row's log-sum-exp, like Sage.
        #    - "own": any other attention the model is set to (PyTorch, Comfy Kitchen, ...). That attention runs
        #      twice: the normal pass, and once more over two marker channels, which reads the shares straight out.
        #    - "torch": PyTorch's memory-efficient kernel for everything (it returns the log-sum-exp too).
        #    - the old way: PyTorch attention with two extra value channels. Works everywhere, slowest.
        def balanced(qb, kb, vb, ki, ci, blk, route="torch", own=None):
            d = qb.shape[-1]
            scale = d ** -0.5
            B, H, T, _ = qb.shape
            S_len = kb.shape[2]
            if whole and own is not None and route in ("own", "flash", "torch"):
                # full attention, on an attention that takes a bias: latent 0's scores get +log(balance), one pass
                def with_bias():
                    row = torch.zeros([1, S_len], dtype=kb.dtype, device=kb.device)
                    row[0, ki] = math.log(max(b, 1e-6))
                    return own(qb, kb, vb, mask=row)
                out = _try("mask", "a bias on latent 0, in the attention the model is set to", with_bias)
                if out is not None:
                    if not stats["logged"]:
                        stats["logged"] = True
                        try:                                    # one extra measuring pass, once, for the console
                            _, lse = _torch_lse(qb, kb, vb, scale)
                            _, lseK = _torch_lse(qb, kb.index_select(2, ki), vb.index_select(2, ki), scale)
                            pK = torch.exp(lseK - lse)
                            log_shares(blk, ki, pK, b * pK / (1.0 + (b - 1.0) * pK))
                        except Exception:
                            logging.info("[%s] balance x%.2f taken from the full attention on block %s", WHO, b, blk)
                    return out.transpose(1, 2).reshape(B, T, H * d)
            kK, vK = kb.index_select(2, ki), vb.index_select(2, ki)
            kC, vC = (None, None) if whole else (kb.index_select(2, ci), vb.index_select(2, ci))

            def with_lse(main, small=_torch_lse):
                out, lse = main()
                oK, lseK = small(qb, kK, vK, scale)
                if whole:                                # full attention: the context's part isn't needed
                    return out, oK, None, torch.exp(lseK - lse).unsqueeze(-1), None
                oC, lseC = small(qb, kC, vC, scale)
                return out, oK, oC, torch.exp(lseK - lse).unsqueeze(-1), torch.exp(lseC - lse).unsqueeze(-1)

            def with_own():
                out = own(qb, kb, vb)
                mark = vb.new_zeros(B, H, S_len, d)
                mark[:, :, ki, 0] = 1.0
                mark[:, :, ci, 1] = 1.0
                shares = own(qb, kb, mark)
                del mark
                pK = shares[..., 0:1].float().clamp_(0.0, 1.0)
                pC = shares[..., 1:2].float().clamp_(0.0, 1.0)
                del shares
                oK = F.scaled_dot_product_attention(qb, kK, vK, scale=scale)
                oC = None if whole else F.scaled_dot_product_attention(qb, kC, vC, scale=scale)
                return out, oK, oC, pK, pC

            r = None
            if route == "flash":
                r = _try("flash", "PyTorch's flash kernel, one pass",
                         lambda: with_lse(lambda: _flash_lse(qb, kb, vb, scale), _flash_lse))
            if route == "sage":
                r = _try("sage", "Sage", lambda: with_lse(lambda: _sage_lse(qb, kb, vb, scale)))
            if r is None and own is not None and route in ("sage", "own", "flash"):
                r = _try("own", "the attention the model is set to", with_own)
            if r is None:
                r = _try("torch", "PyTorch's memory-efficient kernel", lambda: with_lse(lambda: _torch_lse(qb, kb, vb, scale)))
            if r is not None:
                out, oK, oC, pK, pC = r
                return finish(out, oK, oC, pK, pC, ki, ci, blk, B, T, H, d)
            # the old way: full pass, two extra value channels = latent 0 share and context share
            ind = vb.new_zeros(S_len, 2)
            ind[ki, 0] = 1.0
            ind[ci, 1] = 1.0
            pad = (-(d + 2)) % 8
            v2 = torch.cat([vb, ind.view(1, 1, S_len, 2).expand(B, H, S_len, 2), vb.new_zeros(B, H, S_len, pad)], dim=-1)
            full = F.scaled_dot_product_attention(qb, kb, v2, scale=scale)
            out = full[..., :d]
            pK = full[..., d:d + 1].float()
            pC = full[..., d + 1:d + 2].float()
            del full, v2
            oK = F.scaled_dot_product_attention(qb, kK, vK, scale=scale)
            oC = None if whole else F.scaled_dot_product_attention(qb, kC, vC, scale=scale)
            return finish(out, oK, oC, pK, pC, ki, ci, blk, B, T, H, d)

        def log_shares(blk, ki, pK, new_pK, pC=None, new_pC=None):
            a, n = float(pK.float().mean()), float(new_pK.float().mean())
            msg = (f"[{WHO}] balance x{b:g} ({'full attention' if whole else 'context group'}), block {blk}, first step: "
                   f"latent 0 gets {a * 100:.1f}% -> {n * 100:.1f}% of the attention ({n / max(a, 1e-9):.1f}x)")
            if pC is not None:
                msg += f", carried frames {float(pC.mean()) * 100:.1f}% -> {float(new_pC.mean()) * 100:.1f}%"
            logging.info(msg)

        def finish(out, oK, oC, pK, pC, ki, ci, blk, B, T, H, d):
            if whole:
                # latent 0's weights x balance, then everything renormalised: every other part gives up a little
                z = 1.0 + (b - 1.0) * pK
                # in slices of tokens (from claudia / TSC): the fp32 temporaries stay slice-sized on long shots
                for t0 in range(0, T, BLEND_SLICE):
                    sl = slice(t0, t0 + BLEND_SLICE)
                    o = out[:, :, sl].float()
                    o.add_((b - 1.0) * pK[:, :, sl] * oK[:, :, sl].float()).div_(z[:, :, sl])
                    out[:, :, sl] = o.to(out.dtype)
                    del o
                if not stats["logged"]:
                    stats["logged"] = True
                    log_shares(blk, ki, pK, b * pK / z)
                return out.transpose(1, 2).reshape(B, T, H * d)
            sh = pK + pC
            denom = b * pK + pC
            new_pK = torch.where(denom > 1e-12, sh * b * pK / denom.clamp_min(1e-12), pK)
            delta = new_pK - pK                                         # latent 0 gains delta, context loses delta
            # in slices of tokens (from claudia / TSC): the fp32 temporaries stay slice-sized on long shots
            for t0 in range(0, T, BLEND_SLICE):
                sl = slice(t0, t0 + BLEND_SLICE)
                o = oK[:, :, sl].float()
                o.sub_(oC[:, :, sl].float()).mul_(delta[:, :, sl]).add_(out[:, :, sl].float())
                out[:, :, sl] = o.to(out.dtype)
                del o
            if not stats["logged"]:
                stats["logged"] = True
                log_shares(blk, ki, pK, new_pK, pC, sh - new_pK)
            return out.transpose(1, 2).reshape(B, T, H * d)

        # 3) this node's own attention forward on its blocks. It replaces whatever attention forward is there (H3's,
        #    Kijai's low VRAM or Sage patches, ...), but only acts on calls where the balance applies; every other call
        #    goes to that previous forward untouched. Takes the input as a tensor or as Kijai's one-item list.
        def make_forward(prev, blk, stock):
            prev_fn = getattr(prev, "__func__", prev)
            prev_sage = "sage" in getattr(prev_fn, "__name__", "").lower()                 # Kijai's Sage patch
            through_comfy = stock or bool(getattr(prev_fn, "_uses_optimized_attention", False))  # H3's own / low VRAM

            def how(attn, topts):
                """Which attention this block would use without this node -> (route, own attention or None)."""
                if prev_sage:
                    # a Sage patch (Kijai's, the AMD one): Sage with the log-sum-exp when that works on this card,
                    # else plain Sage twice
                    return "sage", _sage_plain
                if not through_comfy:
                    return "torch", None                 # some other attention patch: can't call it, so PyTorch
                override = topts.get("optimized_attention_override")
                if override is not None:
                    sparse, under = _under_sparse(override)
                    if sparse:                           # this block stays dense: call what is under the sparse override
                        topts = dict(topts)
                        if under is None:
                            topts.pop("optimized_attention_override", None)
                        else:
                            topts["optimized_attention_override"] = under
                pref = getattr(attn, "comfy_attention", None) if stock else None
                kw = {"preferred_attention": pref} if pref is not None else {}

                def own(qg, kg, vg, mask=None):
                    h = qg.shape[1]
                    o = comfy_attention.optimized_attention(qg, kg, vg, h, mask=mask, skip_reshape=True,
                                                            transformer_options=topts, **kw)
                    return o.reshape(qg.shape[0], qg.shape[2], h, -1).transpose(1, 2)

                picked = "optimized_attention_override" in topts or getattr(pref, "function", None) is not None
                default = getattr(comfy_attention.optimized_attention, "__name__", "")
                if not picked and default == "attention_sage":
                    return "sage", own
                # ComfyUI on its PyTorch attention: one pass on the flash kernel where PyTorch has it (the forward
                # below checks), otherwise the same two passes as any other attention
                return ("flash" if not picked and default == "attention_pytorch" else "own"), own

            def forward(self, x, rope_freqs=None, transformer_options={}):
                topts = transformer_options if isinstance(transformer_options, dict) else {}
                state = topts.get(KEY)
                if not state or not state.get("on", True) or state.get("key") is None:
                    return prev(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                xt = x[0] if isinstance(x, list) else x
                s_len = xt.shape[0]
                idx = indices(topts, s_len, xt.device)
                if idx is None:
                    return prev(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                if isinstance(x, list):
                    x = x.pop()                                          # Kijai's low VRAM block hands h over in a list
                ki, ci = idx
                device, dtype = x.device, x.dtype
                q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
                del x
                v = v.view(s_len, self.heads, self.head_dim)
                if rope_freqs is not None:
                    q = q.view(1, s_len, self.heads, self.head_dim)
                    k = k.view(1, s_len, self.heads, self.head_dim)
                    qw = comfy.model_management.cast_to(self.q_norm.weight, device=device)
                    kw = comfy.model_management.cast_to(self.k_norm.weight, device=device)
                    rot = rope_freqs.shape[-3] * 2
                    if comfy.model_management.in_training:
                        q, k = comfy.quant_ops.ck.rms_rope_split_half(
                            q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
                    else:
                        comfy.quant_ops.ck.rms_rope_split_half_(
                            q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
                    q = q[0]
                    k = k[0]
                else:
                    q = self.q_norm(q.view(s_len, self.heads, self.head_dim))
                    k = self.k_norm(k.view(s_len, self.heads, self.head_dim))
                q = q.transpose(0, 1).unsqueeze(0)
                k = k.transpose(0, 1).unsqueeze(0)
                v = v.transpose(0, 1).unsqueeze(0)
                # head groups keep the memory down (heads are independent, so the result is the same);
                # follows Kijai's low VRAM head_chunks when it's set
                n = max(1, min(int(topts.get("minimax_head_chunks", 4) or 4), self.heads))
                route, own = how(self, topts)
                if route == "flash" and not _has_flash(q):
                    route = "own"
                out = torch.empty((s_len, self.heads * self.head_dim), dtype=dtype, device=device)
                hd = self.head_dim

                def run(a, b):
                    return balanced(q[:, a:b], k[:, a:b], v[:, a:b], ki, ci, blk, route, own)

                def put(a, b, o):
                    out[:, a * hd:b * hd] = o.squeeze(0)

                _by_head_groups(run, put, [self.heads // n + (1 if i < self.heads % n else 0) for i in range(n)], s_len)
                del q, k, v
                return self.out_proj(out)
            return forward

        diffusion_model = m.get_model_object("diffusion_model")
        h3_blocks = getattr(diffusion_model, "blocks", None)
        if not h3_blocks or not hasattr(h3_blocks[0], "attn") or not hasattr(h3_blocks[0].attn, "qkv_proj"):
            print(f"[{WHO}] model doesn't look like MiniMax H3 - passing through")
            return (model,)
        others = set()
        for i in chosen:
            if i >= len(h3_blocks):
                continue
            attn = h3_blocks[i].attn
            key_name = f"diffusion_model.blocks.{i}.attn.forward"
            prev = m.object_patches.get(key_name)
            stock = prev is None
            if not stock:
                others.add(getattr(getattr(prev, "__func__", prev), "__name__", "patch"))
            else:
                prev = types.MethodType(type(attn).forward, attn)
            m.add_object_patch(key_name, types.MethodType(make_forward(prev, i, stock), attn))
        if others:
            print(f"[{WHO}] sits on top of the attention patch already on those blocks ({', '.join(sorted(others))}); "
                  f"it takes over only where the balance applies")
        return (m,)


NODE_CLASS_MAPPINGS = {"MiniMaxH3Latent0Attention": MiniMaxH3Latent0Attention}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3Latent0Attention": "H3 Latent 0 Attention"}
