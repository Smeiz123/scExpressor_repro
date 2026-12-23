# scExpressor figure reproduction

This repository contains the notebooks and supporting files for reproducing the figures in the scExpressor paper.

## Original data and benchmark results

**Zenodo dataset DOI** [10.5281/zenodo.25179540](https://doi.org/10.5281/zenodo.25179540)

| Archive                           | Contents                                                                                                                                                                                                                                                            |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `feature_expansion_GSE253721.zip` | Partial-panel protein expansion for [Figure 2](downstream/feature_expansion/Fig2.ipynb). Includes both references, the GSE253721 query.                                                                                                                             |
| `missing_imputation.zip`          | Recovery of under-detected proteins for [Figure 4](downstream/missing_imputation/Fig4.ipynb). Includes predictions, ground truth, and simulation masks for BMMC-Granja, CBMC-Stoeckius, PBMC-Granja, and PBMC-He, with the PBMC-He quantile series from 0.1 to 0.5. |
| `perturbation.zip`                | Perturb-CITE-seq protein prediction for [Figure 5](downstream/perturbation/Fig5.ipynb).                                                                                                                                                                             |
| `scExpressor_spatial.zip`         | Spatial protein prediction for [Figure 3](scExpressor_spatial/Fig3.ipynb).                                                                                                                                                                                          |
| `comprehensive_benchmark.zip`     | Bidirectional BMMC–PBMC (GSE139369) and CBMC–PBMC (GSE100866) transfer benchmarks, with aligned results, cell barcodes, and metric tables.                                                                                                                          |
| `HIA_benchmark_data.zip` | Human Cell Atlas data for the HIA benchmark. |
| `HIA_benchmark_Blood.zip` | Per-method benchmark results for the Human Cell Atlas blood dataset. |
| `HIA_benchmark_Bone_Marrow.zip` | Per-method benchmark results for the Human Cell Atlas bone marrow dataset. |
| `HIA_benchmark_Lung.zip` | Per-method benchmark results for the Human Cell Atlas lung dataset. |
| `HIA_benchmark_Spleen.zip` | Per-method benchmark results for the Human Cell Atlas spleen dataset. |                                                                                                                                                             |

## Benchmark workflows and prediction results

The benchmark repository provides workflows for running each method and notebooks for loading and visualizing the saved protein predictions. [scExpressor Benchmark](https://github.com/Smeiz123/scExpressor_Benchmark)
