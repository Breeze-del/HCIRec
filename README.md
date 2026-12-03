# HCIRec

HCIRec models each item as a geodesic interval between its visual and textual endpoints. It combines history-calibrated endpoint affinity, midpoint affinity and the exact arc-length average with user-specific mixture weights.

## Project layout and use

The original framework layout is retained. The model is in `src/models/hcirec.py`; its configuration is in `src/configs/model/HCIRec.yaml`. The four dataset aliases are `baby`, `sports`, `clothing` and `elec`. Place pre-split interactions and aligned, frozen feature matrices under `data/<alias>/` (see data/README.md). From this directory:

    cd src
    python main.py -m HCIRec -d baby

The main code path requires Python, PyTorch, NumPy, SciPy, pandas, PyYAML and matplotlib. Use the same split and feature files across methods.

## Method and training

The symmetric normalized training graph includes self-loops. Two Lorentz propagation layers produce collaborative anchors. The same modality projections construct the anchored endpoints and compare normalized candidate features against projected raw history means. For each ranking triple the positive is removed from the history of both candidates. Evaluation uses the full training history and masks training interactions.

Scoring implements the closed-form interval average, including the coincident-endpoint limit. The auxiliary branch ranks the union of the two raw-feature nearest-neighbor sets, samples one valid reversal uniformly per eligible positive occurrence and weights it by the smaller normalized rank gap. Equal similarities within a pool share a rank. Only this branch detaches the collaborative item anchors. A single Adam update optimizes ranking, modality order and squared parameter norms.

## Configuration and selection

The model uses dimension 64, batch size 1024, up to 250 epochs and patience 5. Validation Recall@20 selects checkpoints and hyperparameter settings; evaluation reports Recall and NDCG at 10 and 20. Each run writes its best parameters and configuration to a distinct directory beneath `src/saved/`. To score a checkpoint, construct the model with the same catalog, features and training split before loading its state dictionary.

The supplied YAML contains one illustrative setting. To search the paper's ranges, expand its YAML lists: learning rate [0.00005, 0.0001, 0.0005, 0.001], regularization [0.0000001, 0.000001, 0.00001, 0.0001], order weight [0, 0.01, 0.1, 0.3, 0.6, 1] and neighbors per modality [5, 10, 15, 20, 25, 30]. The framework evaluates the Cartesian product. The default seed is inherited from the supplied framework.

## Framework attribution

The data-loading, configuration, training and evaluation scaffolding is adapted from the supplied CRANE framework. The upstream notice for that code is: “No commercial use. License reserved by authors.”
