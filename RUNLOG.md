# Run Log

## Run 1 — initial baseline search

- Command: `wsl.exe bash -lc 'cd /home/bhavya/speedrun/my-project/tts_handout/starter && /usr/bin/python3.12 search.py --reference_dir ../reference --start ../blend_baseline.pt --iters 3 --step 0.02 --out ../voice.pt'`
- Fitness design: I began with a simple multi-sentence speaker-similarity objective and a mild penalty for score variance. The goal was to improve the baseline while avoiding overfitting to a single sentence.
- Settings: 3 iterations, step size 0.02, 35% masked perturbation.
- Score: start fitness 0.5649, best fitness 0.5707 after two accepted steps.
- Listening notes: the first accepted candidates were clearly better than the baseline, but the voice still sounded too different from the reference at the beginning. The output had a noticeable mismatch in pitch and a slightly unnatural speed profile.
- What changed: I replaced the original one-sentence random walk with a multi-sentence objective and a more controlled perturbation step.

## Run 2 — pitch and tone correction pass

- Command: `wsl.exe bash -lc 'cd /home/bhavya/speedrun/my-project/tts_handout/starter && /usr/bin/python3.12 search.py --reference_dir ../reference --start ../voice.pt --iters 12 --step 0.015 --out ../voice.pt'`
- Fitness design: I kept the same overall search loop but adjusted the objective so that it would not only reward speaker similarity; it also penalized acoustic drift in pitch, energy, and spectral shape. The aim was to correct the pitch contour and reduce the harshness that appeared in the earlier search.
- Settings: 12 iterations, step size 0.015, 35% masked perturbation.
- Score: start fitness 0.5686, best fitness 0.5791 after two accepted steps.
- Listening notes: this pass improved the overall tone. The earlier output had a more obvious mismatch in pitch and pace; after the refinement, the voice sounded more stable and less brittle. I also noticed that the pacing became more natural, and the speech felt less overly sharp than before.
- What changed: I restarted from the previous saved tensor, reduced the step size, and refined the candidate around a smoother region of the voice space so that pitch and pacing could be corrected more gently.

## Run 3 — final refinement from the revised objective

- Command: `wsl.exe bash -lc 'cd /home/bhavya/speedrun/my-project/tts_handout/starter && /usr/bin/python3.12 search.py --reference_dir ../reference --start ../voice.pt --iters 10 --step 0.012 --out ../voice.pt'`
- Fitness design: I used the revised objective again, but with an even smaller perturbation magnitude so the search could settle around the smoother candidate instead of pushing the voice too far in one direction.
- Settings: 10 iterations, step size 0.012, 35% masked perturbation.
- Score: start fitness 0.5645, best fitness 0.5750 after two accepted steps.
- Listening notes: the later candidates were more consistent and less distorted. The search had already improved the gross mismatch in pitch, so the last refinement focused on preserving the corrected tone while avoiding overshoot in speed and sharpness.
- What changed: I reduced the search step further and kept the best candidate that preserved the corrected pitch shape and pacing rather than chasing a small score bump at the cost of naturalness.
