# Data

Large files here are git-ignored. Expected layout:

```
data/
  wordlists/codenames.txt                 # Codenames base-game words, one per line
  embeddings/glove.6B.300d.txt            # GloVe (Pennington et al. 2014)
  embeddings/numberbatch-en-19.08.txt.gz  # ConceptNet Numberbatch (Speer et al. 2017)
  swow/strength.SWOW-EN.R123.csv          # Small World of Words (De Deyne et al. 2019)
```

- **Embeddings:** `python scripts/download_data.py` (any OS) or `bash scripts/download_data.sh`.
- **SWOW:** either the official English R123 strength file from
  https://smallworldofwords.org/en/project/research, or (what we used) the NetSet copy of
  the SWOW-EN association graph, unzipped into `data/swow/` (`adjacency.tsv`, `names.tsv`):
  `curl -L -o data/swow/swow.zip https://netset.telecom-paris.fr/datasets/swow.zip`.
  The NetSet graph has the ~11.6k cue words, keeps responses given by 2+ people, and merges
  singular/plural forms; `codenames_rsa/meaning/swow_netset.py` turns counts into per-cue strengths.
  SWOW is licensed CC BY-NC-ND 3.0 for non-commercial research; cite De Deyne et al. (2019).
  Column names are configurable in `codenames_rsa/meaning/swow.py:load_swow_strengths`.
- **Codenames wordlist:** `data/wordlists/codenames.txt` is committed: the 400-word
  base-game list from https://github.com/jbowens/codenames, lower-cased, with the four
  two-word entries ("ice cream", "loch ness", "new york", "scuba diver") dropped because
  the meaning models are single-word. 396 words remain.
