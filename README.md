# Multi-source Heterogeneous Data Fusion with Graph-Aware Dual Contrastive Learning for Drug–Drug Interaction Prediction


# Installation & Dependencies


MHGCL is mainly tested in a Linux environment, and its dependencies are listed below.


| Package         | Version  |
|-----------------|----------|
| python          | 3.9.21   |
| rdkit           | 2024.3.6 |
| pytorch         | 2.5.0    |
| cuda            | 12.4     |
| torch-geometric | 2.0.2    |
| torch-scatter   | 2.1.2    |
| torch-sparse    | 0.6.18   |
| torchvision     | 0.20.0   |
| scikit-learn    | 1.5.1    |
| tqdm            | 4.67.1   |
| networkx        | 3.2.1    |
| matplotlib      | 3.9.4    |
| pandas          | 2.2.3    |
| numpy           | 1.26.4   |

## Run MHGCL

Run the commands from the repository root. The default command `python main.py` trains on DrugBank with adaptive subgraph extraction.

### One-time setup on Linux

The loader expects `drugbank_target_embeddings.pt` in each dataset directory. Create links to the KEGG and OGB-biokg embeddings and prepare the directories for probability sampling.

```bash
ln -s kegg_target_embeddings.pt dataset/kegg/drugbank_target_embeddings.pt
ln -s ogbl_target_embeddings.pt dataset/ogbl-biokg/drugbank_target_embeddings.pt
mkdir -p data/drugbank/probability data/kegg/probability
```

Without cached subgraphs or PageRank data, the first run on DrugBank or KEGG builds a dense matrix in system RAM. The matrix alone requires about 126 GiB for KEGG.

### Training

Choose one command for the dataset you want to train on.

```bash
# DrugBank
python main.py --dataset drugbank --extractor adaptive

# KEGG
python main.py --dataset kegg --extractor adaptive

# OGB-biokg
python main.py --dataset ogbl-biokg --extractor adaptive
```
