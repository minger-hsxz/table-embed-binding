# Idea: teach embeddings to notice row–column bindings

> Preliminary idea only. The pilots in this package are small diagnostics, not a
> finished training recipe.

Dense table retrievers often match **topic / schema / shared entities** well, but
can stay weak on **which values belong together in the same logical record**.
The sketch here is: if a cell value is unique in a table, you can auto-build
contrastive pairs that keep the same surface atoms while flipping ownership.

Illustrative toy table:

| trip | from | to | depart |
| --- | --- | --- | --- |
| A17 | K7 | N2 | 08:10 |
| B42 | M3 | V5 | 09:20 |

Three related signals from the same table:

1. **Value → column.** Ask which column contains `K7`. After swapping `K7` with
   `N2` in the same row, the correct column flips, while headers and value
   multisets stay matched.
2. **Same-row / cross-column.** Ask for another field in the row that contains
   `K7`. After swapping two values inside one column across rows, the answer
   flips even though each column’s value set is unchanged.
3. **Question → whole table.** Ask a natural constraint over two bindings
   (e.g. from `K7` to `N2`). The ownership-flipped table still contains the
   same atoms, but no longer answers the question, so it is a hard negative for
   offline dual-encoder retrieval.

The hope is that such **structure-generated** supervision could make the
embedding space more sensitive to bindings, beyond bag-of-cells similarity.
Whether that transfers to real table retrieval is exactly what the preliminary
pilots try to probe — so far only locally, and only at small scale.

Related benchmark context for table answerability retrieval:
[TCR-Bench](https://github.com/minger-hsxz/TCR-Bench-Open).
