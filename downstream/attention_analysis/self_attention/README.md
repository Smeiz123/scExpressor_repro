# Self-attention and STRING PPI

Supplementary tables for the self-attention partners of six surface markers (CD3, CD4, CD19, CD20, CD45RA, and CD56), compared with STRING protein–protein interactions.

## data

- `CD3_with_ppi.txt`, `CD4_with_ppi.txt`, `CD19_with_ppi.txt`, `CD20_with_ppi.txt`, `CD45RA_with_ppi.txt`, `CD56_with_ppi.txt`: one row per self-attention partner. `score_mean` is the attention score, `combined_score` is the STRING score, `in_ppi` marks a STRING interaction, and `protein_*_old` are the panel names. These tables are the input of `cd3_ppi` and of the numerators in the two bar charts.
- `NameMapping.txt`: panel name (`Old`), gene symbol (`New`), and STRING protein ID.
- `STRING_enrichment_fisher.csv`: two-sided Fisher's exact test for each marker. The candidate set is the top 15% of partners by self-attention. A pair is STRING-supported when `combined_score` is at least 0.4. `candidate_supported` and `other_supported` are supported / tested counts in the candidate set and in the remaining partners.
