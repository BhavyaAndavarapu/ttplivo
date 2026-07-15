"""Search skeleton: random walk over voice-tensor space. Runs as-is, but
the fitness function and search strategy are deliberately naive — that is
your hour.

    python search.py --reference_dir ../reference --start blend_baseline.pt \
        --iters 150 --out voice.pt

Ideas the skeleton does NOT do for you:
  * fitness beyond raw similarity (naturalness terms, self-similarity
    across sentences, spectral sanity checks) — see the warning in
    similarity.py
  * evaluating on 2-3 DIFFERENT sentences per candidate (one sentence
    overfits)
  * annealing the step size; accepting sideways moves; restarts
  * structured perturbations: are all 256 dimensions doing the same kind
    of work? Perturb halves separately and find out.
  * the tensor is 510 rows of 256 dims — synthesizing a given text uses ONE
    row, picked by the text's phoneme count. Which rows does your fitness
    actually test, and what is randn_like doing to all the others? (This is
    why a local gain can evaporate on sentences you never evaluated.)
  * listening checkpoints: dump audio every N accepted steps and USE YOUR EARS
"""
import argparse
import glob
import os

import librosa
import numpy as np
import soundfile as sf
import torch

import synth
import similarity as sim

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Please confirm your order number after the beep.",
    "I will call you back tomorrow at three thirty.",
]


def _audio_features(wav, sr=synth.SR):
    """Capture a small set of acoustic traits that roughly reflect tone and
    smoothness: pitch, energy, and spectral shape."""
    y = wav.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    f0, voiced_flag, _ = librosa.pyin(y, fmin=60, fmax=260, sr=sr)
    voiced_f0 = f0[voiced_flag]
    mean_f0 = float(np.nanmean(voiced_f0)) if voiced_f0.size else 0.0
    std_f0 = float(np.nanstd(voiced_f0)) if voiced_f0.size else 0.0
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=256)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    return np.array([
        mean_f0,
        std_f0,
        float(np.mean(rms)),
        float(np.std(rms)),
        float(np.mean(centroid)),
        float(np.std(centroid)),
    ], dtype=np.float32)


def load_reference_texts(reference_dir):
    transcript_path = os.path.join(reference_dir, "transcripts.txt")
    if os.path.exists(transcript_path):
        with open(transcript_path, "r", encoding="utf-8") as fh:
            texts = [line.strip() for line in fh if line.strip()]
        if texts:
            return texts[:3]
    return SENTENCES


def load_reference_features(reference_dir):
    files = sorted(glob.glob(os.path.join(reference_dir, "*.wav")))
    if not files:
        return None
    stats = []
    for path in files:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        stats.append(_audio_features(wav, sr))
    stats = np.stack(stats)
    return stats.mean(axis=0), stats.std(axis=0)


def fitness(voice, target_emb, texts, ref_stats=None):
    """Balance speaker similarity with acoustic stability so the voice stays
    smoother and less harsh than a raw similarity-only search."""
    scores = []
    feature_penalties = []
    for t in texts:
        wav = synth.synthesize(t, voice)
        score = sim.similarity_to_target(wav, target_emb)
        scores.append(float(score))
        if ref_stats is not None:
            mean_ref, std_ref = ref_stats
            feats = _audio_features(wav, synth.SR)
            # Penalize candidates whose pitch/energy/spectral shape diverges from
            # the reference clips. This keeps the search from drifting into an
            # over-sharpened or unstable voice.
            diff = np.abs(feats - mean_ref) / (std_ref + 1e-6)
            feature_penalties.append(float(np.mean(diff)))
    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores))
    feature_penalty = float(np.mean(feature_penalties)) if feature_penalties else 0.0
    return mean_score - 0.08 * std_score - 0.003 * feature_penalty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", required=True, help="starting .pt tensor")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--step", type=float, default=0.03)
    ap.add_argument("--out", default="voice.pt")
    ap.add_argument("--listen_every", type=int, default=5)
    args = ap.parse_args()

    target = sim.target_embedding(args.reference_dir)
    texts = load_reference_texts(args.reference_dir)
    ref_stats = load_reference_features(args.reference_dir)
    best = synth.load_voice(args.start).clone()
    best_f = fitness(best, target, texts, ref_stats)
    print(f"start fitness: {best_f:.4f}")

    accepted = 0
    current_step = float(args.step)
    for i in range(1, args.iters + 1):
        # Anneal the step size over time so the search explores broadly first,
        # then fine-tunes later. A small random mask makes the perturbation
        # a little more structured than a full-rank Gaussian step.
        current_step = max(0.005, args.step / (1.0 + 0.01 * i))
        cand = best.clone()
        noise = torch.randn_like(cand) * current_step
        mask = torch.rand_like(cand) < 0.35
        cand[mask] = cand[mask] + noise[mask]

        f = fitness(cand, target, texts, ref_stats)
        if f > best_f + 1e-6:
            best, best_f, accepted = cand, f, accepted + 1
            print(f"iter {i:4d}  accepted #{accepted}  fitness {best_f:.4f}  step {current_step:.4f}")
            if accepted % args.listen_every == 0:
                import soundfile as sf
                out_path = os.path.join(os.getcwd(), f"listen_{accepted}.wav")
                sf.write(out_path, synth.synthesize(texts[0], best), synth.SR)
                print(f"  -> wrote {out_path} — GO LISTEN")
        else:
            print(f"iter {i:4d}  rejected  fitness {f:.4f}  step {current_step:.4f}")

    torch.save(best, args.out)
    import soundfile as sf
    final_path = os.path.join(os.getcwd(), "listen_final.wav")
    sf.write(final_path, synth.synthesize(texts[0], best), synth.SR)
    print(f"final fitness {best_f:.4f} -> saved {args.out}")
    print(f"wrote {final_path} — LISTEN BEFORE YOU SUBMIT")


if __name__ == "__main__":
    main()
