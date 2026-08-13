"""Beam search decoding."""

import torch

from model.tokenizers import tokenize_text, SOS, EOS, UNK


@torch.no_grad()
def generate_beam(model, description, src_stoi, tgt_stoi, tgt_itos,
                  device, beam_size=5, max_len=200, length_penalty=1.0):
    model.eval()

    src_ids = [src_stoi[SOS]] + [
        src_stoi.get(w, src_stoi[UNK]) for w in tokenize_text(description)
    ] + [src_stoi[EOS]]
    src = torch.tensor([src_ids], device=device)

    src_mask = model.make_pad_mask(src)
    hidden = model.encode(src, src_mask)

    beams = [([tgt_stoi[SOS]], 0.0)]
    finished = []

    for _ in range(max_len):
        if not beams:
            break

        candidates = []
        for tokens, score in beams:
            tgt = torch.tensor([tokens], device=device)
            tgt_mask = model.make_causal_mask(tgt)
            decoded = model.decode(tgt, hidden, tgt_mask, src_mask)
            log_probs = torch.log_softmax(model.output(decoded)[:, -1], dim=-1)[0]

            top_lp, top_ids = log_probs.topk(beam_size)
            for lp, tok_id in zip(top_lp.tolist(), top_ids.tolist()):
                candidates.append((tokens + [tok_id], score + lp))

        candidates.sort(key=lambda c: c[1], reverse=True)

        beams = []
        for tokens, score in candidates:
            if tokens[-1] == tgt_stoi[EOS]:
                finished.append((tokens, score / (len(tokens) ** length_penalty)))
            else:
                beams.append((tokens, score))
            if len(beams) >= beam_size:
                break

        if len(finished) >= beam_size:
            break

    if not finished:
        finished = [(t, s / (len(t) ** length_penalty)) for t, s in beams]

    best = max(finished, key=lambda f: f[1])[0]
    return "".join(tgt_itos[i] for i in best[1:] if i != tgt_stoi[EOS])