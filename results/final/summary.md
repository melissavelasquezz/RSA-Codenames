# Automated evaluation results

Boards use 380 wordlist entries known to every meaning model (glove, numberbatch, swow); dropped: antarctica, atlantis, aztec, beijing, bermuda, centaur, czech, greece, himalayas, moscow, olympus, pants, roulette, smuggler, tokyo, undertaker.

## crossplay

| speaker | listener | meanings (S/L) | games | win rate [95% CI] | clues to win (±SE) | cards/clue | assassin [95% CI] | opponent | neutral |
|---|---|---|---|---|---|---|---|---|---|
| baseline | L0 | glove/glove | 200 | 1.00 [0.98, 1.00] | 4.61 ± 0.05 | 1.95 | 0.00 [0.00, 0.02] | 0.00 | 0.00 |
| baseline | L1 | glove/glove | 200 | 1.00 [0.98, 1.00] | 4.61 ± 0.05 | 1.95 | 0.00 [0.00, 0.02] | 0.00 | 0.00 |
| rsa | L0 | glove/glove | 200 | 1.00 [0.98, 1.00] | 3.65 ± 0.04 | 2.46 | 0.00 [0.00, 0.02] | 0.00 | 0.04 |
| rsa | L1 | glove/glove | 200 | 1.00 [0.98, 1.00] | 3.65 ± 0.04 | 2.46 | 0.00 [0.00, 0.02] | 0.00 | 0.03 |
| a | L0 | swow/glove | 200 | 0.52 [0.45, 0.59] | 8.62 ± 0.25 | 0.95 | 0.48 [0.41, 0.55] | 0.22 | 0.21 |
| a | L1 | swow/glove | 200 | 0.51 [0.44, 0.57] | 8.81 ± 0.26 | 0.94 | 0.49 [0.43, 0.56] | 0.24 | 0.20 |

## lm-crossplay

| speaker | listener | meanings (S/L) | games | win rate [95% CI] | clues to win (±SE) | cards/clue | assassin [95% CI] | opponent | neutral |
|---|---|---|---|---|---|---|---|---|---|
| rsa | lm | glove/LM | 10 | 0.10 [0.02, 0.40] | 12.00 ± – | 0.53 | 0.90 [0.60, 0.98] | 0.27 | 0.27 |
| b | L0 | glove/glove | 30 | 0.87 [0.70, 0.95] | 6.46 ± 0.50 | 1.31 | 0.13 [0.05, 0.30] | 0.08 | 0.11 |
| b | L1 | glove/glove | 30 | 0.90 [0.74, 0.97] | 6.22 ± 0.52 | 1.38 | 0.10 [0.03, 0.26] | 0.06 | 0.11 |
| a+b | L0 | swow/glove | 10 | 0.40 [0.17, 0.69] | 9.75 ± 0.75 | 0.74 | 0.60 [0.31, 0.83] | 0.27 | 0.21 |
| c | L0 | LM/glove | 10 | 0.10 [0.02, 0.40] | 22.00 ± – | 0.39 | 0.90 [0.60, 0.98] | 0.27 | 0.32 |
| c | lm | LM/LM | 5 | 0.20 [0.04, 0.62] | 16.00 ± – | 0.39 | 0.80 [0.38, 0.96] | 0.33 | 0.30 |

## mismatch

| speaker | listener | meanings (S/L) | games | win rate [95% CI] | clues to win (±SE) | cards/clue | assassin [95% CI] | opponent | neutral |
|---|---|---|---|---|---|---|---|---|---|
| baseline | L0 | glove/numberbatch | 200 | 0.81 [0.74, 0.85] | 6.20 ± 0.10 | 1.43 | 0.20 [0.15, 0.26] | 0.11 | 0.10 |
| baseline | L0 | glove/swow | 200 | 0.49 [0.42, 0.56] | 8.97 ± 0.26 | 0.88 | 0.51 [0.44, 0.58] | 0.22 | 0.20 |
| baseline | L1 | glove/numberbatch | 200 | 0.72 [0.66, 0.78] | 7.32 ± 0.14 | 1.22 | 0.28 [0.22, 0.34] | 0.15 | 0.12 |
| baseline | L1 | glove/swow | 200 | 0.49 [0.43, 0.56] | 8.97 ± 0.27 | 0.88 | 0.51 [0.44, 0.57] | 0.23 | 0.19 |
| rsa | L0 | glove/numberbatch | 200 | 0.81 [0.74, 0.85] | 5.81 ± 0.11 | 1.49 | 0.20 [0.15, 0.26] | 0.14 | 0.15 |
| rsa | L0 | glove/swow | 200 | 0.47 [0.40, 0.53] | 8.43 ± 0.27 | 0.95 | 0.54 [0.47, 0.60] | 0.23 | 0.20 |
| rsa | L1 | glove/numberbatch | 200 | 0.70 [0.64, 0.76] | 6.58 ± 0.14 | 1.36 | 0.29 [0.24, 0.36] | 0.17 | 0.15 |
| rsa | L1 | glove/swow | 200 | 0.45 [0.38, 0.52] | 8.39 ± 0.26 | 0.95 | 0.55 [0.48, 0.62] | 0.23 | 0.20 |

## swow-matched

| speaker | listener | meanings (S/L) | games | win rate [95% CI] | clues to win (±SE) | cards/clue | assassin [95% CI] | opponent | neutral |
|---|---|---|---|---|---|---|---|---|---|
| a | L0 | swow/swow | 200 | 1.00 [0.98, 1.00] | 3.62 ± 0.04 | 2.49 | 0.00 [0.00, 0.02] | 0.00 | 0.03 |
| a | L1 | swow/swow | 200 | 1.00 [0.98, 1.00] | 3.58 ± 0.04 | 2.51 | 0.00 [0.00, 0.02] | 0.00 | 0.02 |

## Clue style (per speaker, pooled over its listeners)

| speaker | clues | mean clue number | distinct-clue ratio | mean Zipf frequency |
|---|---|---|---|---|
| baseline | 1844 | 1.95 | 0.77 | 4.23 |
| rsa | 1541 | 2.59 | 0.90 | 3.94 |
| a | 4363 | 2.84 | 0.69 | 3.93 |
| b | 380 | 1.71 | 0.76 | 4.11 |
| a+b | 87 | 2.26 | 0.59 | 4.08 |
| c | 191 | 1.45 | 0.03 | 5.37 |

## Paired comparisons (same boards)

Clues used by the cell minus clues used by the reference on each board (a loss counts as 25); negative = fewer clues. 95% bootstrap CI.

| cell | reference | boards | mean difference [95% CI] | fewer clues | more clues |
|---|---|---|---|---|---|
| rsa__L0 | baseline__L0 | 200 | -0.95 [-1.06, -0.84] | 70% | 0% |
| rsa__L1 | baseline__L1 | 200 | -0.95 [-1.06, -0.84] | 72% | 1% |
| a__L0 | baseline__L0 | 200 | +11.87 [+10.74, +13.03] | 1% | 97% |
| a__L1 | baseline__L1 | 200 | +12.21 [+11.10, +13.30] | 2% | 97% |
| b__L0 | baseline__L0 | 30 | +4.33 [+2.23, +7.03] | 7% | 70% |
| b__L1 | baseline__L1 | 30 | +3.50 [+1.53, +5.90] | 13% | 67% |
| aplusb__L0 | baseline__L0 | 10 | +13.80 [+9.10, +18.10] | 0% | 100% |
| c__L0 | baseline__L0 | 10 | +19.60 [+18.50, +20.30] | 0% | 100% |
| baseline@glove__L0@numberbatch | baseline__L0 | 200 | +5.26 [+4.19, +6.30] | 0% | 82% |
| baseline@glove__L0@swow | baseline__L0 | 200 | +12.54 [+11.42, +13.62] | 1% | 98% |
| baseline@glove__L1@numberbatch | baseline__L1 | 200 | +7.57 [+6.53, +8.69] | 0% | 97% |
| baseline@glove__L1@swow | baseline__L1 | 200 | +12.46 [+11.30, +13.58] | 0% | 98% |
| rsa@glove__L0@numberbatch | rsa__L0 | 200 | +5.90 [+4.87, +6.92] | 0% | 92% |
| rsa@glove__L0@swow | rsa__L0 | 200 | +13.64 [+12.47, +14.81] | 0% | 100% |
| rsa@glove__L1@numberbatch | rsa__L1 | 200 | +8.36 [+7.15, +9.58] | 0% | 96% |
| rsa@glove__L1@swow | rsa__L1 | 200 | +13.87 [+12.65, +15.07] | 0% | 98% |
| a__L0@swow | rsa__L0 | 200 | -0.04 [-0.15, +0.08] | 28% | 24% |
| a__L1@swow | rsa__L1 | 200 | -0.07 [-0.18, +0.04] | 30% | 24% |

## LM reliability

| cell | counters |
|---|---|
| rsa__lm | listener_n_fallbacks=9 |
| b__L0 | speaker_candidate_fallbacks=29 |
| b__L1 | speaker_candidate_fallbacks=28 |
| aplusb__L0 | speaker_candidate_fallbacks=6 |
| c__L0 | speaker_n_invalid=38, speaker_n_fallbacks=9 |
| c__lm | speaker_n_invalid=39, speaker_n_fallbacks=4, listener_n_fallbacks=0 |

## Exact vs approximate RSA (small boards)

50 boards; exact clue vocabulary = 7338 words (frequent common words + every approximate candidate).

- Speaker: the approximate clue is optimal under exact RSA on 6% of boards; mean regret 0.419 (in expected cards, exact model).
- Listener: same most likely target set on 100% of boards.

| | TV distance | KL(exact ‖ approx) | exact mass pruned away |
|---|---|---|---|
| speaker S1 (clue) | 0.956 | 17.193 | 0.956 |
| listener L1 (targets) | 0.241 | 3.520 | 0.158 |

## Figures

![](figures/crossplay_clues.png)
![](figures/clues_by_speaker.png)
![](figures/paired_differences.png)
![](figures/mismatch_win_rate.png)
