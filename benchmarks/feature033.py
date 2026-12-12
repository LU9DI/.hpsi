"""Feature 033: cheaper moments (einsum/streaming) + eval 2048.

Feature 032 made encode 2.67x faster (124.2 s, PPL-512 3.847 on
Pythia-410m) and left calibration moments as the bottleneck
(182.1 s cal512, 59% of the pipeline); cal256 sampling failed
(PPL 4.233), so moments must get cheaper without fewer tokens.
Micro-benchmarks on this VM (reference system BLAS, no OpenBLAS)
show np.einsum(optimize=False) matmuls run ~3x faster than the
BLAS matmul on the linear shapes, while fp16/int8 numpy matmuls
(no quantized BLAS) are >10x slower -- a declared negative for
the quantized-forward route in pure numpy. This round therefore
computes the full cal512 moments with einsum matmuls and weights
streamed one linear at a time from mmap (fp16/fp32 shard ->
fp32 transposed -> einsum -> discard; no LM head, same math as
Feature 032 up to fp32 reduction order, difference measured),
re-encodes dim2 on the 410m and confirms PPL-512 on the old
eval, times cal512 moments on the 1.4b, and measures PPL on a
new 2048-token eval text (authored for this feature, declared,
no repetition -- the old eval was ~196 unique tokens repeated
x3) through a chunked KV-cache forward (logits streamed, never
materialized whole; attention/head via einsum, linears through
the untouched dim2/INT4 kernels) for dim2 vs INT4 on both
models, reusing the 030/031/032 artifacts outside Git.

Usage: python3 benchmarks/feature033.py --smoke [--out-dir DIR]
       python3 benchmarks/feature033.py --run --model410 DIR
           --artifact410-old DIR --artifact410-int4 DIR
           --model14 DIR --artifact14 DIR --work-dir DIR
           [--out-dir DIR] [--force]
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, resource, subprocess
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import feature027 as F
import feature029 as F29
import feature030 as F30
import feature031 as F31
import feature032 as F32
from hpsi import codec

HIST = dict(moments_cal512_410_s=182.105, encode_dim2_410_s=124.187,
            ppl512_dim2_410=3.847, ppl512_int4_410=4.285,
            moments_14_s=788.604, ppl512_dim2_14=3.180,
            ppl512_int4_14=3.440)
EVAL_TOKENS = 2048
CHUNK = 256

# New eval text, authored for Feature 033 (declared): varied
# prose, no repeated paragraphs, disjoint from the feature027
# CAL/EVAL texts. First 2048 tokens are the eval; the prefix-512
# PPL is reported from the same forward.
EVAL2048 = (
"The harbour town woke before the fishing boats returned. Gulls "
"circled above the fish market, crying over crates of ice, while "
"the baker on the corner dragged sacks of flour across the wet "
"pavement and propped his door open with a brick. Marta, who had "
"run the chandlery for thirty years, swept the step and watched "
"the harbour master chalk the tide times on a blackboard. She "
"remembered when the fleet had numbered forty boats; now there "
"were eleven, and half of them spent the winter under tarpaulins. "
"Still, the town endured, mending nets, repainting hulls, and "
"arguing about the price of diesel as it always had. "
"Photosynthesis is often described as the reverse of respiration, "
"but the comparison hides more than it reveals. Inside a leaf, "
"pigment molecules absorb photons and use the energy to split "
"water, releasing oxygen as a by-product. The electrons freed in "
"that reaction travel through a chain of proteins embedded in a "
"membrane, and their passage pumps protons across it, building a "
"gradient much like water held behind a dam. When the protons "
"flow back through a rotary enzyme, the energy they carry is "
"captured in chemical bonds that the plant can spend later, "
"fixing carbon from the air into sugars. "
"When the committee met on Tuesday, the treasurer presented a "
"budget that nobody had expected. Revenue from the market hall "
"had risen for the third year running, yet the roof repairs had "
"consumed the entire surplus and part of the reserve. Councillor "
"Reed proposed postponing the library extension, while Councillor "
"Vance argued that a town which stopped building for its children "
"had already decided to decline. The mayor, sensing that the "
"argument would outlast the evening, called for a written report "
"and moved the discussion to the state of the river footpath, "
"which the spring floods had undermined near the mill. "
"The old lighthouse keeper kept a journal in a hand so regular "
"that it looked printed. Wind, sea state, passing ships, the "
"condition of the lamp: four lines a day for forty-one years. "
"Only once did the pattern break, on the night of the great "
"storm, when he wrote three pages describing how the waves had "
"struck the gallery and torn the railing away, and how he had "
"kept the light turning by hand until dawn. His grandchildren "
"donated the journal to the maritime museum, where it sits in a "
"glass case beside his brass telescope and a photograph of the "
"tower before the road was built. "
"Learning to throw pottery on a wheel is mostly learning what "
"not to do. Beginners press too hard, chase the clay as it "
"wobbles, and add water until the walls collapse under their own "
"weight. An experienced potter centres the lump with firm, "
"patient hands, opens it slowly, and pulls the walls upward in "
"a few confident movements, accepting that some pieces will "
"fail. The kiln adds its own uncertainty: glazes that promise "
"deep green may fire brown, and a shelf loaded carelessly can "
"ruin a month of work overnight. Yet the failures teach as much "
"as the successes, and most potters keep a shelf of flawed pots "
"to remind themselves how far they have come. "
"The railway reached the valley in 1887, two years after the "
"surveyors had first driven their pegs along the riverbank. "
"Farmers who had carted grain thirty miles to the nearest mill "
"could suddenly sell to buyers in the capital, and the price of "
"land near the station doubled within a season. Not everyone "
"prospered. The coaching inn lost its trade, the blacksmith who "
"had shod the mail horses closed his forge, and the toll road "
"fell into disrepair. But the town that grew around the station "
"built a school, a granary, and eventually a small hospital, and "
"by the turn of the century few residents could imagine the "
"valley without the sound of the morning train. "
"Economists disagree about why some regions grow rich while "
"their neighbours stagnate, but few dispute the importance of "
"institutions that strangers can trust. A merchant who believes "
"a contract will be enforced will lend to people he has never "
"met; a farmer who fears his land will be seized will not plant "
"trees that take a decade to bear fruit. Trust of that kind is "
"slow to build and quick to squander. It accumulates through "
"thousands of small decisions, each one signalling that rules "
"apply to the powerful as well as to the weak, and it can be "
"destroyed by a single conspicuous exception. "
"The violin maker selected spruce for the top plate and maple "
"for the back, judging each billet by weight, grain, and the "
"sound it made when tapped. He carved the arching with gouges "
"that his grandfather had sharpened on the same stone, pausing "
"often to flex the plate between his fingers. A millimetre too "
"thick and the instrument would sound muted; too thin and it "
"might crack under string tension within a year. When the "
"varnish had dried he fitted the bridge, tuned the strings, and "
"played a slow scale in the quiet workshop, listening for the "
"evenness that tells a maker the work is done. "
"High in the mountains, the weather can turn in minutes. A "
"morning of still air and hard blue sky gives way to cloud "
"boiling over the ridge, and the temperature falls as the wind "
"finds the pass. Climbers learn to read these signs and to "
"respect them, because the summit is only half the journey and "
"most accidents happen on the descent, when tired legs meet "
"loose rock. The guides in the village below keep a book of "
"conditions going back decades, noting snow bridges, cornices, "
"and the dates when particular gullies first ran with meltwater. "
"Some entries are terse; others carry warnings underlined twice. "
"The archive occupied the top floor of the university library, "
"where the air smelled of dust and old glue. Its catalogues "
"listed letters from merchants, maps drawn by military "
"engineers, and the notebooks of a botanist who had catalogued "
"every plant along the coast. Researchers arrived with pencils "
"and patience, since the rules forbade pens, and the archivist, "
"a woman of formidable memory, could usually say which box held "
"a given document before the catalogue was opened. Digitisation "
"had begun, slowly, with the most fragile items, but everyone "
"understood that the paper originals would outlast several "
"generations of file formats. "
"Cooking beans from dried requires planning rather than skill. "
"Soak them overnight, discard the water, and simmer gently with "
"an onion, a bay leaf, and whatever herbs the garden offers. "
"Salt added too early toughens the skins, or so grandmothers "
"insist, though experiments suggest the effect is small. What "
"matters more is patience: a bean that is chalky at the centre "
"needs another half hour, and no amount of seasoning will rescue "
"it. Finished with olive oil and a squeeze of lemon, a bowl of "
"beans with good bread is a meal that has sustained labourers, "
"monks, and students across many centuries and several "
"continents. "
"The orchestra had rehearsed the symphony for six weeks, yet "
"the conductor still stopped them at the same transition, "
"where the strings enter after the woodwind passage. She wanted "
"the entrance to feel inevitable rather than merely correct, "
"and she asked the violins to listen across the ensemble "
"instead of counting. On the night of the concert the hall was "
"full, the air warm, and somewhere in the slow movement a "
"quality of attention settled over the audience that musicians "
"recognise and cannot manufacture. The final chord decayed "
"into silence, and for a moment nobody applauded, which the "
"conductor later said was the finest compliment of her career. "
"Glaciers move under their own weight, deforming like very slow "
"rivers of ice. Snow that falls at the head of a glacier may "
"take centuries to reach the terminus, compressed on the way "
"into blue ice that groans and cracks as it bends over bedrock "
"steps. The debris a glacier carries, from fine rock flour to "
"boulders the size of houses, is deposited in ridges when the "
"ice retreats, marking the furthest reach of colder times. "
"Scientists who drill cores from ice sheets read the trapped "
"air bubbles as samples of ancient atmospheres, reconstructing "
"climates far older than any written record. "
"The night bus crossed the desert under a sky crowded with "
"stars. Passengers slept in contorted positions, heads against "
"windows filmed with dust, while the driver hummed along to a "
"radio station that faded in and out between the hills. At a "
"roadside stop lit by a single bulb, a man sold tea and boiled "
"eggs to anyone awake enough to want them. By dawn the bus was "
"descending toward the coast, and the passengers who woke could "
"smell salt in the air before they saw the sea. The driver, who "
"had made the run four hundred times, said the route never "
"repeated itself exactly, and that was why he stayed. "
"In the workshop behind the house, Tomas restored clocks. He "
"liked the older movements, where every wheel and pinion could "
"be understood by looking, and he distrusted sealed units that "
"had to be thrown away when a single tooth broke. Customers "
"brought him mantel clocks that had stopped at the hour of a "
"family death, tower mechanisms rescued from demolished "
"churches, and once a chronometer from a ship that had rounded "
"Cape Horn under sail. He cleaned, adjusted, and occasionally "
"cut a new part on his lathe, charging modestly and recording "
"each repair in a ledger whose first entries were in his "
"father's hand. "
"The committee for the village festival met in the pub, as it "
"had for twenty years, and argued cheerfully about the order "
"of events. The tug of war must not clash with the flower "
"show judging; the children's races needed the field before the "
"morris dancers claimed it; and someone, it was agreed, must "
"persuade the brass band to finish before the fireworks. Rain "
"plans were discussed with the seriousness of military "
"strategy, although everyone knew that if it rained, the "
"festival would simply become a wetter version of itself and "
"the village would attend anyway, in boots. "
"Bees communicate the location of flowers through movements "
"that encode both direction and distance relative to the sun. "
"A returning forager performs on the vertical comb, and her "
"sisters, following in the dark, read the angle and duration "
"of her runs. The system is not perfect, and recruits often "
"search a broad area before finding the patch, but it is "
"astonishingly effective for an insect with a brain smaller "
"than a grain of rice. Beekeepers who watch the entrance of a "
"hive on a warm afternoon, counting arrivals heavy with pollen, "
"are witnessing an economy of information older than farming. "
"The letter arrived three weeks after it was posted, forwarded "
"twice and bearing the stamps of two countries. Inside, in "
"handwriting that had grown shaky, her uncle described the "
"orchard he had planted behind his new house and asked whether "
"the plum tree by the gate still fruited. She read it at the "
"kitchen table, then walked outside to look at the tree, which "
"was heavy with unripe fruit, and decided to answer at length "
"that evening, with photographs. Some correspondence, she "
"thought, is less about news than about confirming that the "
"thread between two lives has not yet been cut."
)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def mm(a, wt):
    """Matmul via einsum (SIMD loops) instead of reference BLAS."""
    return np.einsum('ij,jk->ik', a, wt, optimize=False)


def moments_forward_einsum(store, ids, cfg):
    """Full calibration moments, weights streamed per linear.

    Same math as feature032.moments_forward_fast (pre-transposed
    linears, no LM head) with einsum matmuls; each linear weight
    is copied from the mmap store, transposed, used, discarded.
    """
    hidden = cfg['hidden_size']; heads = cfg['num_attention_heads']
    head_dim = hidden // heads
    rotary_dim = int(head_dim * cfg.get('rotary_pct', 0.25))
    eps = cfg.get('layer_norm_eps', 1e-5)
    seq = len(ids)
    W = store.small_weights(cfg)
    h = W['gpt_neox.embed_in.weight'][ids].astype(np.float32)
    pos = np.arange(seq)
    inv_freq = 1.0 / (cfg.get('rotary_emb_base', 10000)
                      ** (np.arange(0, rotary_dim, 2) / rotary_dim))
    ang = np.outer(pos, inv_freq)
    emb = np.concatenate([ang, ang], axis=-1)
    # fp32 cos/sin: float64 here poisons activations to float64
    # and mixed-dtype einsum is ~8x slower (measured, Feature 033).
    cos = np.cos(emb)[None].astype(np.float32)
    sin = np.sin(emb)[None].astype(np.float32)
    mask = np.triu(np.ones((seq, seq), bool), 1)

    def rotary(x):
        xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
        half = rotary_dim // 2
        rot = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
        return np.concatenate([xr * cos + rot * sin, xp], axis=-1)

    moments = {}

    def linear(name, a):
        moments[name] = codec.diagonal_moments(a)
        wt = np.ascontiguousarray(store.get(name).T)
        return mm(a, wt) + W[name[:-len('.weight')] + '.bias']

    for L in range(cfg['num_hidden_layers']):
        p = f'gpt_neox.layers.{L}.'
        a = F29.ln(h, W[p + 'input_layernorm.weight'],
                   W[p + 'input_layernorm.bias'], eps)
        qkv = linear(p + 'attention.query_key_value.weight', a)
        qkv = qkv.reshape(seq, heads, 3 * head_dim)
        q = rotary(qkv[:, :, :head_dim].transpose(1, 0, 2))
        k = rotary(qkv[:, :, head_dim:2 * head_dim].transpose(1, 0, 2))
        v = qkv[:, :, 2 * head_dim:].transpose(1, 0, 2)
        att = np.einsum('hsd,htd->hst', q, k, optimize=False) \
            / math.sqrt(head_dim)
        att = np.where(mask, -1e30, att)
        att -= att.max(-1, keepdims=True); att = np.exp(att)
        att /= att.sum(-1, keepdims=True)
        ao = (att @ v).transpose(1, 0, 2).reshape(seq, hidden)
        ao = linear(p + 'attention.dense.weight', ao)
        m = F29.ln(h, W[p + 'post_attention_layernorm.weight'],
                   W[p + 'post_attention_layernorm.bias'], eps)
        g = F29.gelu(linear(p + 'mlp.dense_h_to_4h.weight', m))
        m = linear(p + 'mlp.dense_4h_to_h.weight', g)
        h = h + ao + m
    return moments


def micro_quantized():
    """fp16/int8 vs fp32 matmul on a 410m linear shape (declared
    negative expected: numpy has no quantized BLAS here)."""
    rng = np.random.default_rng(33)
    a = rng.standard_normal((128, 1024)).astype(np.float32)
    wt = (rng.standard_normal((1024, 4096)) * 0.02).astype(np.float32)
    gflop = 2 * 128 * 1024 * 4096 / 1e9
    out = {'shape': [128, 1024, 4096], 'gflop': gflop}
    for name, fn in (
            ('fp32_matmul', lambda: a @ wt),
            ('fp32_einsum', lambda: mm(a, wt)),
            ('fp16_matmul',
             lambda: a.astype(np.float16) @ wt.astype(np.float16)),
            ('int8_matmul',
             lambda: np.clip(np.round(a * 10), -127, 127)
             .astype(np.int8)
             @ np.clip(np.round(wt * 500), -127, 127).astype(np.int8))):
        t0 = time.perf_counter(); fn(); dt = time.perf_counter() - t0
        out[name + '_s'] = dt
        out[name + '_gflops'] = gflop / dt
    return out


def chunked_nll(ids, cfg, W, linear, chunk=CHUNK, prefixes=(512,)):
    """Streaming PPL: KV-cache chunks, logits per chunk only.

    Returns dict with nll/ppl for the full sequence and each
    prefix length (prefix P uses positions 0..P-2, as ppl_of).
    """
    hidden = cfg['hidden_size']; heads = cfg['num_attention_heads']
    head_dim = hidden // heads
    rotary_dim = int(head_dim * cfg.get('rotary_pct', 0.25))
    eps = cfg.get('layer_norm_eps', 1e-5)
    head = W['embed_out.weight']
    totals = {p: [0.0, 0] for p in prefixes}
    full = [0.0, 0]
    cache = [None] * cfg['num_hidden_layers']
    for start in range(0, len(ids), chunk):
        part = ids[start:start + chunk]
        seq = len(part)
        h = W['gpt_neox.embed_in.weight'][part].astype(np.float32)
        pos = np.arange(start, start + seq)
        inv_freq = 1.0 / (cfg.get('rotary_emb_base', 10000)
                          ** (np.arange(0, rotary_dim, 2) / rotary_dim))
        ang = np.outer(pos, inv_freq)
        emb = np.concatenate([ang, ang], axis=-1)
        cos = np.cos(emb)[None].astype(np.float32)
        sin = np.sin(emb)[None].astype(np.float32)

        def rotary(x, cos=cos, sin=sin):
            xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
            half = rotary_dim // 2
            rot = np.concatenate([-xr[..., half:], xr[..., :half]],
                                 axis=-1)
            return np.concatenate([xr * cos + rot * sin, xp], axis=-1)

        new_cache = []
        for L in range(cfg['num_hidden_layers']):
            p = f'gpt_neox.layers.{L}.'
            a = F29.ln(h, W[p + 'input_layernorm.weight'],
                       W[p + 'input_layernorm.bias'], eps)
            qkv = linear(p + 'attention.query_key_value.weight', a)
            qkv = qkv.reshape(seq, heads, 3 * head_dim)
            q = rotary(qkv[:, :, :head_dim].transpose(1, 0, 2))
            k = rotary(qkv[:, :, head_dim:2 * head_dim]
                       .transpose(1, 0, 2))
            v = qkv[:, :, 2 * head_dim:].transpose(1, 0, 2)
            if cache[L] is not None:
                k = np.concatenate([cache[L][0], k], axis=1)
                v = np.concatenate([cache[L][1], v], axis=1)
            new_cache.append((k, v))
            att = np.einsum('hsd,htd->hst', q, k, optimize=False) \
                / math.sqrt(head_dim)
            mask = np.triu(np.ones((seq, k.shape[1]), bool),
                           1 + start)
            att = np.where(mask, np.float32(-1e30), att)
            att -= att.max(-1, keepdims=True); att = np.exp(att)
            att /= att.sum(-1, keepdims=True)
            ao = (att @ v).transpose(1, 0, 2).reshape(seq, hidden)
            ao = linear(p + 'attention.dense.weight', ao)
            m = F29.ln(h, W[p + 'post_attention_layernorm.weight'],
                       W[p + 'post_attention_layernorm.bias'], eps)
            g = F29.gelu(linear(p + 'mlp.dense_h_to_4h.weight', m)) \
                .astype(np.float32)
            m = linear(p + 'mlp.dense_4h_to_h.weight', g)
            h = h + ao + m
        cache = new_cache
        h = F29.ln(h, W['gpt_neox.final_layer_norm.weight'],
                   W['gpt_neox.final_layer_norm.bias'], eps)
        logits = np.empty((seq, head.shape[0]), np.float32)
        for s in range(0, head.shape[0], F31.HEAD_SLAB):
            slab = head[s:s + F31.HEAD_SLAB].astype(np.float32)
            logits[:, s:s + F31.HEAD_SLAB] = np.einsum(
                'ij,kj->ik', h, slab, optimize=False)
        # positions start..start+seq-1 predict ids[pos+1]
        for i in range(seq):
            pos_i = start + i
            if pos_i + 1 >= len(ids):
                break
            row = logits[i]
            lp = row - row.max()
            nll = float(np.log(np.exp(lp).sum()) - lp[ids[pos_i + 1]])
            full[0] += nll; full[1] += 1
            for p in prefixes:
                if pos_i < p - 1:
                    totals[p][0] += nll; totals[p][1] += 1
        del logits
    out = {'nll': full[0] / full[1], 'ppl': float(np.exp(full[0]
           / full[1])), 'terms': full[1]}
    for p in prefixes:
        tot, n = totals[p]
        out[f'nll{p}'] = tot / n
        out[f'ppl{p}'] = float(np.exp(tot / n))
        out[f'terms{p}'] = n
    return out


def eval_one(model_dir, artifact_dir, variant, tag):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    store = F31.ShardStore(d)
    W = store.small_weights(cfg)
    encode_text, _ = F31.tokenizer(d)
    ids = np.array(encode_text(EVAL2048)[:EVAL_TOKENS])
    assert len(ids) == EVAL_TOKENS, len(ids)
    if variant == 'dense':  # FP32-from-FP16 sanity baseline
        reps, stats = None, None
        def linear(name, x):
            wt = np.ascontiguousarray(store.get(name).T)
            return mm(np.ascontiguousarray(x, np.float32), wt) \
                + W[name[:-len('.weight')] + '.bias']
    else:
        reps, manifest = F30.load_artifact(artifact_dir, variant)
        stats = codec.KernelStats() if variant == 'dim2' else None
        linear = F31.make_linear(variant, W, reps, stats=stats)
    t0 = time.perf_counter()
    row = chunked_nll(ids, cfg, W, linear)
    row.update(tag=tag, variant=variant,
               eval_s=time.perf_counter() - t0, tokens=EVAL_TOKENS,
               chunk=CHUNK, peak_rss_mb=rss_mb(),
               kernel_dense_bytes=(stats.dense_weight_bytes_materialized
                                   if stats else None),
               loadavg=os.getloadavg())
    print('RESULT_JSON ' + json.dumps(row), flush=True)
    return row


def moments_stage(model_dir, work_dir, tag, ab=False):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    store = F31.ShardStore(d)
    encode_text, _ = F31.tokenizer(d)
    cal_ids = np.array(encode_text(F.CAL)[:512])
    row = dict(tag=tag, loadavg_before=os.getloadavg())
    if ab:
        # Same-run A/B cal128: 032 fast (dense W) vs einsum.
        W = {k: store.get(k) for k in store.weight_map
             if store.meta(k)['dtype'] in ('F32', 'F16')}
        t0 = time.perf_counter()
        old = F32.moments_forward_fast(W, cal_ids[:128], cfg)
        row['moments_cal128_032_s'] = time.perf_counter() - t0
        del W; gc.collect()
        t0 = time.perf_counter()
        new = moments_forward_einsum(store, cal_ids[:128], cfg)
        row['moments_cal128_einsum_s'] = time.perf_counter() - t0
        row['moments_cal128_max_rel_diff'] = float(max(
            np.abs(old[n] - new[n]).max() / np.abs(old[n]).max()
            for n in old))
        row['moments_cal128_mean_rel_diff'] = float(np.mean([
            np.abs(old[n] - new[n]).mean() / np.abs(old[n]).mean()
            for n in old]))
        del old, new; gc.collect()
        row['micro'] = micro_quantized()
        print('ab', row, flush=True)
    t0 = time.perf_counter()
    moments = moments_forward_einsum(store, cal_ids, cfg)
    row['moments_cal512_einsum_s'] = time.perf_counter() - t0
    row['peak_rss_mb'] = rss_mb()
    row['loadavg_after'] = os.getloadavg()
    if work_dir:
        wd = Path(work_dir); wd.mkdir(parents=True, exist_ok=True)
        np.savez(wd / f'moments-{tag}.npz', **moments)
    print('RESULT_JSON ' + json.dumps(row), flush=True)
    return row


def encode410_stage(model_dir, work_dir, artifact_dir):
    d = Path(model_dir)
    cfg = json.loads((d / 'config.json').read_text())
    store = F31.ShardStore(d)
    z = np.load(Path(work_dir) / 'moments-410m.npz')
    moments = {k: z[k] for k in z.files}
    names = F29.linear_names(cfg)
    reps, mse_sum, cnt = [], 0.0, 0
    t0 = time.perf_counter()
    for name in names:
        w = store.get(name)
        rep = codec.train_scaled_additive(
            w, 1, dim=2, group=128, moments=moments[name],
            moments_power=0.5, sample_size=F29.SAMPLE_SIZE,
            iterations=F29.ITERATIONS, init='kmeans++')
        dec = codec.decode_scaled_additive_reference(rep)
        mse_sum += float(((dec - w) ** 2).sum()); cnt += w.size
        reps.append((name, rep))
        del w, dec
    encode_s = time.perf_counter() - t0
    art = sum(r.artifact_bytes for _, r in reps)
    manifest = dict(model='EleutherAI/pythia-410m-deduped',
                    license=F29.LICENSE,
                    encode_s=dict(dim2=encode_s),
                    linears=[dict(name=n, shape=list(
                        store.meta(n)['shape'])) for n in names])
    F30.save_artifact(artifact_dir, {'dim2': reps}, manifest)
    # PPL-512 on the OLD eval (bridge to 032: 3.847), chunked.
    W = store.small_weights(cfg)
    encode_text, _ = F31.tokenizer(d)
    eval_ids = np.array(encode_text(F.EVAL)[:512])
    reps_d = dict(reps)
    stats = codec.KernelStats()
    linear = F31.make_linear('dim2', W, reps_d, stats=stats)
    t0 = time.perf_counter()
    ppl = chunked_nll(eval_ids, cfg, W, linear, prefixes=())
    row = dict(encode_dim2_s=encode_s, weight_mse=mse_sum / cnt,
               artifact_mb=art / 1e6, bpw=art * 8 / cnt,
               ppl512_old_eval=ppl['ppl'], nll512_old_eval=ppl['nll'],
               ppl512_old_forward_s=time.perf_counter() - t0,
               kernel_dense_bytes=stats.dense_weight_bytes_materialized,
               peak_rss_mb=rss_mb(), loadavg=os.getloadavg())
    print('RESULT_JSON ' + json.dumps(row), flush=True)
    return row


def run_stage(cmd, timeout=7200):
    proc = subprocess.run([sys.executable, __file__] + cmd,
                          capture_output=True, text=True,
                          timeout=timeout)
    print(proc.stdout[-3000:], flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f'{cmd} failed:\n{proc.stderr[-3000:]}')
    line = [l for l in proc.stdout.splitlines()
            if l.startswith('RESULT_JSON ')][-1]
    return json.loads(line[len('RESULT_JSON '):])


def run_pair(jobs):
    """Run eval subprocesses in parallel (single-thread kernels)."""
    procs = [(tag, subprocess.Popen(
        [sys.executable, __file__] + cmd,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        for tag, cmd in jobs]
    rows = {}
    for tag, proc in procs:
        out, err = proc.communicate(timeout=7200)
        print(tag, out[-1000:], flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f'{tag} failed:\n{err[-3000:]}')
        line = [l for l in out.splitlines()
                if l.startswith('RESULT_JSON ')][-1]
        rows[tag] = json.loads(line[len('RESULT_JSON '):])
    return rows


def run(args):
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    partial_path = out / 'feature033-partial.json'
    result = {}
    if partial_path.exists() and not args.force:
        result = json.loads(partial_path.read_text())
        print('resuming partial stages:', sorted(result), flush=True)
    result.setdefault('historical', HIST)
    result['eval_text'] = dict(
        provenance='authored for Feature 033 (declared), no '
                   'repetition, disjoint from feature027 CAL/EVAL',
        sha256=hashlib.sha256(EVAL2048.encode()).hexdigest(),
        chars=len(EVAL2048), words=len(EVAL2048.split()),
        tokens=EVAL_TOKENS)
    result['cpu_count'] = os.cpu_count()

    def save():
        partial_path.write_text(json.dumps(result, indent=2))

    if 'moments410' not in result:
        result['moments410'] = run_stage(
            ['--moments', '--model-dir', args.model410,
             '--work-dir', args.work_dir, '--tag', '410m', '--ab'])
        save()
    if 'encode410' not in result:
        result['encode410'] = run_stage(
            ['--encode410', '--model-dir', args.model410,
             '--work-dir', args.work_dir,
             '--artifact-dir', str(Path(args.work_dir)
                                   / 'artifact410-033')])
        save()
    if 'moments14' not in result:
        result['moments14'] = run_stage(
            ['--moments', '--model-dir', args.model14,
             '--tag', '1.4b'])
        save()
    if 'eval410' not in result:
        result['eval410'] = run_pair([
            ('dim2', ['--eval-one', '--model-dir', args.model410,
                      '--artifact-dir', args.artifact410_old,
                      '--variant', 'dim2', '--tag', '410m']),
            ('int4', ['--eval-one', '--model-dir', args.model410,
                      '--artifact-dir', args.artifact410_int4,
                      '--variant', 'int4', '--tag', '410m'])])
        save()
    if 'eval410_dense' not in result:
        result['eval410_dense'] = run_stage(
            ['--eval-one', '--model-dir', args.model410,
             '--variant', 'dense', '--tag', '410m'])
        save()
    if 'eval14' not in result and not args.skip_eval14:
        result['eval14'] = run_pair([
            ('dim2', ['--eval-one', '--model-dir', args.model14,
                      '--artifact-dir', args.artifact14,
                      '--variant', 'dim2', '--tag', '1.4b']),
            ('int4', ['--eval-one', '--model-dir', args.model14,
                      '--artifact-dir', args.artifact14,
                      '--variant', 'int4', '--tag', '1.4b'])])
        save()
    result['smoke'] = False
    result['loadavg_after'] = os.getloadavg()
    (out / 'feature033.json').write_text(json.dumps(result, indent=2))
    write_report(result, out)
    return result


def write_report(r, out):
    m, e = r['moments410'], r['encode410']
    lines = [
        '# Feature 033 results (einsum moments + eval 2048)', '',
        '- models EleutherAI/pythia-410m-deduped + '
        'pythia-1.4b-deduped (Apache-2.0), artifacts 030/031/032 '
        'reused for eval, numpy CPU, shared VM (same-run ratios '
        'are the signal)',
        f"- eval text: authored for 033, {r['eval_text']['words']} "
        f"words, sha256 {r['eval_text']['sha256'][:16]}..., first "
        '2048 tokens, chunked KV forward, prefix-512 from same '
        'forward', '',
        f"- moments cal128 410m: 032 fast "
        f"{m['moments_cal128_032_s']:.1f} s vs einsum streaming "
        f"{m['moments_cal128_einsum_s']:.1f} s same-run, max rel "
        f"diff {m['moments_cal128_max_rel_diff']:.2e}",
        f"- moments cal512 einsum: 410m "
        f"{m['moments_cal512_einsum_s']:.1f} s vs 032 historical "
        f"{HIST['moments_cal512_410_s']:.1f} s; 1.4b "
        f"{r['moments14']['moments_cal512_einsum_s']:.1f} s vs "
        f"031 historical {HIST['moments_14_s']:.1f} s",
        '- micro 128x1024x4096 GFLOPS: ' + ', '.join(
            f"{k.replace('_gflops', '')} {v:.2f}"
            for k, v in m['micro'].items() if k.endswith('_gflops')),
        f"- re-encode dim2 410m (einsum moments): "
        f"{e['encode_dim2_s']:.1f} s, PPL512 old eval "
        f"{e['ppl512_old_eval']:.3f} vs 032 {HIST['ppl512_dim2_410']}"
        f", bpw {e['bpw']:.3f}, MSE {e['weight_mse']:.3e}, "
        f"kernel dense bytes {e['kernel_dense_bytes']}", '',
        '| model | variant | PPL2048 | PPL512 prefix | eval s | '
        'peak RSS MB |', '|---|---|---:|---:|---:|---:|']
    if 'eval410_dense' in r:
        v = r['eval410_dense']
        lines.append(f"| 410m | dense | {v['ppl']:.3f} | "
                     f"{v['ppl512']:.3f} | {v['eval_s']:.0f} | "
                     f"{v['peak_rss_mb']:.0f} |")
    for tag, key in (('410m', 'eval410'), ('1.4b', 'eval14')):
        if key not in r:
            lines.append(f'- {tag} eval2048 not run this round '
                         '(declared: CPU cost on shared VM; '
                         'moments14 measured, eval resumable '
                         'from partial)')
            continue
        for variant in ('dim2', 'int4'):
            v = r[key][variant]
            lines.append(f"| {tag} | {variant} | {v['ppl']:.3f} | "
                         f"{v['ppl512']:.3f} | {v['eval_s']:.0f} | "
                         f"{v['peak_rss_mb']:.0f} |")
    (out / 'feature033.md').write_text("\n".join(lines) + "\n")
    print('wrote', out / 'feature033.json')


def smoke():
    rng = np.random.default_rng(33)
    checks = {}
    a = rng.standard_normal((64, 128)).astype(np.float32)
    wt = (rng.standard_normal((128, 256)) * 0.05).astype(np.float32)
    checks['einsum_max_rel_diff'] = float(
        np.abs(mm(a, wt) - a @ wt).max() / np.abs(a @ wt).max())
    assert checks['einsum_max_rel_diff'] < 1e-5
    # Tiny GPT-NeoX: chunked NLL vs full forward ppl_of.
    cfg = dict(hidden_size=64, num_hidden_layers=2,
               num_attention_heads=4, intermediate_size=256,
               vocab_size=200, rotary_pct=0.25, layer_norm_eps=1e-5)
    W = {'gpt_neox.embed_in.weight':
         (rng.standard_normal((200, 64)) * 0.1).astype(np.float32),
         'embed_out.weight':
         (rng.standard_normal((200, 64)) * 0.1).astype(np.float32),
         'gpt_neox.final_layer_norm.weight': np.ones(64, np.float32),
         'gpt_neox.final_layer_norm.bias': np.zeros(64, np.float32)}
    for L in range(2):
        p = f'gpt_neox.layers.{L}.'
        for s, shape in (('attention.query_key_value.weight',
                          (192, 64)), ('attention.dense.weight',
                          (64, 64)), ('mlp.dense_h_to_4h.weight',
                          (256, 64)), ('mlp.dense_4h_to_h.weight',
                          (64, 256))):
            W[p + s] = (rng.standard_normal(shape)
                        * 0.05).astype(np.float32)
            W[p + s[:-len('.weight')] + '.bias'] = \
                np.zeros(shape[0], np.float32)
        for s in ('input_layernorm', 'post_attention_layernorm'):
            W[p + s + '.weight'] = np.ones(64, np.float32)
            W[p + s + '.bias'] = np.zeros(64, np.float32)

    def linear(name, x):
        return mm(np.ascontiguousarray(x, np.float32),
                  np.ascontiguousarray(W[name].T)) \
            + W[name[:-len('.weight')] + '.bias']

    ids = rng.integers(0, 200, 96)
    got = chunked_nll(ids, cfg, W, linear, chunk=32, prefixes=(48,))
    logits = F31.forward(ids, cfg, W, linear)
    p_full, nll_full = F31.ppl_of(logits, ids)
    p48, nll48 = F31.ppl_of(logits[:48], ids[:48])
    checks['chunked_nll_diff'] = abs(got['nll'] - nll_full)
    checks['chunked_nll48_diff'] = abs(got['nll48'] - nll48)
    assert checks['chunked_nll_diff'] < 1e-4, checks
    assert checks['chunked_nll48_diff'] < 1e-4, checks
    checks['eval_words'] = len(EVAL2048.split())
    assert checks['eval_words'] > 1400
    return dict(smoke=True, checks=checks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir'); ap.add_argument('--artifact-dir')
    ap.add_argument('--model410'); ap.add_argument('--model14')
    ap.add_argument('--artifact410-old')
    ap.add_argument('--artifact410-int4')
    ap.add_argument('--artifact14'); ap.add_argument('--work-dir')
    ap.add_argument('--variant'); ap.add_argument('--tag')
    ap.add_argument('--ab', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--skip-eval14', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--moments', action='store_true')
    ap.add_argument('--encode410', action='store_true')
    ap.add_argument('--eval-one', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out-dir',
                    default=str(Path(__file__).parent / 'results'))
    a = ap.parse_args()
    if a.smoke:
        result = smoke()
        out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
        (out / 'feature033.json').write_text(json.dumps(result,
                                                       indent=2))
        print('smoke ok', result)
    elif a.moments:
        moments_stage(a.model_dir, a.work_dir, a.tag, ab=a.ab)
    elif a.encode410:
        encode410_stage(a.model_dir, a.work_dir, a.artifact_dir)
    elif a.eval_one:
        eval_one(a.model_dir, a.artifact_dir, a.variant, a.tag)
    elif a.run:
        run(a)
    else:
        ap.error('one of --smoke/--run/--moments/--encode410/'
                 '--eval-one required')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
