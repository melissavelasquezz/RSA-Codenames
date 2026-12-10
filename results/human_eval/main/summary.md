# Human evaluation results

Source: `results/human_eval/main.jsonl`. 10 participants & 60 boards.

## By condition

| condition | participants | games | win rate [95% CI] | clues to win (±SE) | cards/clue | assassin [95% CI] | opponent | neutral | rating [95% CI] | median s/guess |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 10 | 30 | 0.33 [0.19, 0.51] | 9.60 ± 0.58 | 0.74 | 0.50 [0.33, 0.67] | 0.25 | 0.19 | 2.41 [2.21, 2.77] | 6.48 |
| rsa | 10 | 30 | 0.40 [0.25, 0.58] | 9.75 ± 0.52 | 0.90 | 0.50 [0.33, 0.67] | 0.21 | 0.17 | 2.62 [2.41, 2.88] | 6.23 |

Clues to win counts won boards only. Win and assassin intervals are Wilson and treat games as independent; the rating interval is a bootstrap over participants.

## Paired comparisons (within participant)

Each participant's average in the condition minus their average in the reference. 95% bootstrap CI over participants; a lost board counts as the clue cap (12).

| condition | reference | measure | participants | mean difference [95% CI] |
|---|---|---|---|---|
| rsa | baseline | clues per board (loss = cap) | 10 | -0.10 [-0.57, +0.40] |
| rsa | baseline | win rate | 10 | +0.07 [-0.10, +0.20] |
| rsa | baseline | cards per clue | 10 | +0.18 [+0.05, +0.32] |
| rsa | baseline | clue rating (1-5) | 10 | +0.15 [-0.12, +0.37] |

## By participant

| participant | baseline | rsa |
|---|---|---|
| P01 | 2/3 won, 9.3 clues, rating 3.1 | 1/3 won, 10.3 clues, rating 2.6 |
| P02 | 1/3 won, 12.0 clues, rating 2.3 | 1/3 won, 11.3 clues, rating 2.5 |
| P03 | 1/3 won, 10.3 clues, rating 3.1 | 2/3 won, 9.7 clues, rating 3.4 |
| P04 | 1/3 won, 12.0 clues, rating 2.8 | 2/3 won, 10.3 clues, rating 2.7 |
| P05 | 1/3 won, 11.7 clues, rating 2.3 | 2/3 won, 12.0 clues, rating 2.8 |
| P06 | 1/3 won, 11.0 clues, rating 2.9 | 0/3 won, 12.0 clues, rating 2.3 |
| P07 | 0/3 won, 12.0 clues, rating 1.8 | 1/3 won, 11.3 clues, rating 2.2 |
| P08 | 1/3 won, 11.3 clues, rating 2.4 | 1/3 won, 12.0 clues, rating 3.1 |
| P09 | 1/3 won, 10.7 clues, rating 2.6 | 1/3 won, 10.3 clues, rating 2.8 |
| P10 | 1/3 won, 11.7 clues, rating 1.7 | 1/3 won, 11.7 clues, rating 2.1 |

## By board

| board | baseline | rsa |
|---|---|---|
| 1000 | 2/5 won, 10.2 clues, rating 3.0 | 0/5 won, 12.0 clues, rating 3.3 |
| 1001 | 2/5 won, 11.6 clues, rating 2.4 | 3/5 won, 10.8 clues, rating 2.6 |
| 1002 | 1/5 won, 11.2 clues, rating 1.5 | 1/5 won, 11.6 clues, rating 2.4 |
| 1003 | 1/5 won, 12.0 clues, rating 2.3 | 3/5 won, 9.4 clues, rating 2.9 |
| 1004 | 2/5 won, 11.0 clues, rating 2.8 | 4/5 won, 10.8 clues, rating 2.5 |
| 1005 | 2/5 won, 11.2 clues, rating 2.4 | 1/5 won, 12.0 clues, rating 2.5 |

In the two tables above a lost board counts as the clue cap (12).

## Figures

![](figures/outcomes.png)
![](figures/by_participant.png)
![](figures/ratings.png)
