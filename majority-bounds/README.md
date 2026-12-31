# Majority accuracy ranges

Code and results for "Pairwise Correlation Does Not Determine Majority Accuracy: Exact Ranges for AI Agent Panels" (Gupta, 2026).

Run: `pip install -r requirements.txt`, then `python bounds.py` (writes `bounds.csv`, about a minute) and `python verify.py`.

- `bounds.py` finds the lowest and highest majority accuracy by linear programming, for 855 settings.
- `verify.py` checks every exchangeable bound again by exact enumeration.
- `bounds.csv` columns: agents, accuracy, correlation, range for any exchangeable law, range for mixture laws, beta-binomial value.

The results are mathematical. No language models were run. Claude (Anthropic) wrote and ran the code.
