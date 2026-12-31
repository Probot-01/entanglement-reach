# Preparation settings fixed before the wheat and SAPFLUXNET training data were looked at (2026-12-25)
PLAN.md left these open:
- Ridge penalties 1, 10, 100, 1,000, 10,000; averages removed first. Features: cos and sin of 2 arctan(standardised input) and their products over up to 3 inputs of one date.
- One row = one season (wheat) or one day with its 7 previous days (SAPFLUXNET). A SAPFLUXNET day needs 3 of 4 of its readings, column by column.
- First-level region: province or state for AR, IN, US; NUTS-1 for DE, FR, IT, HU.
- 20% of training-group rows are set aside for the shift check and not used here.
- Signal check: up to 5 folds of whole countries or places, penalty chosen inside each fold, order = that repeat's pick. Constant guess = average of the other folds. Errors averaged over countries or places, then repeats.
- Maize has one saved K from all 3 turns together. All maize sites were already seen in pilots.
Check of the code: simulated targets of order 1, 2, 3 were picked right in 12 of 12 runs; the data builder gives the same rows as Part 1 on two opened maize countries.
