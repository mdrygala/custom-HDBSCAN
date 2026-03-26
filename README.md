# A From-Scratch Implementation of HDBSCAN

## Overview

This repository contains an exploratory, from-scratch implementation of the HDBSCAN clustering algorithm in Python. The goal of the project was to develop a deeper understanding of the algorithm’s structure, including its hierarchical construction, stability-based cluster selection, and the role of mutual reachability distances.

The implementation focuses on transparency and experimentation, with all intermediate steps exposed for inspection and modification.

This is a work-in-progress implementation intended for learning and experimentation rather than production use.

## Status

The main components of the HDBSCAN pipeline are implemented, including:

- mutual reachability graph construction  
- minimum spanning tree (MST) computation  
- hierarchy and condensed tree generation  
- cluster stability calculation and selection (EOM)

Some components (e.g., aspects of MST construction and cluster consistency) are still being refined, and the implementation may differ from reference libraries in certain edge cases.


## Introduction / Motivation

This repository contains a complete from-scratch implementation of HDBSCAN, created in order to understand the algorithm deeply for research purposes, experimentation, and curiosity. The official library is powerful, but it hides most of the internal structure. I found that understanding the algorithm from the available materials was surprisingly difficult.

By reimplementing every part myself, I discovered several conceptual points that I had originally misunderstood. The process gave me a clear, step-by-step view of how the hierarchy is built, how clusters persist or disappear as $\lambda$ changes, how stability accumulates in the condensed tree, and how the final clusters are actually selected. This project gives me full control over the algorithm, and it provides a transparent version that can be studied or modified for research.


---

## Implementation Features

- Full from-scratch implementation of HDBSCAN in Python
- Exact k-nearest neighbor search (FAISS or manual batched distance computation)
- Mutual reachability construction and inspection
- Minimum spanning tree built from mutual reachability weights
- Complete hierarchy reconstruction from the MST
- Condensed hierarchy generation with direct access to all intermediate data
- Cluster stability computation based on lambda values
- Excess of Mass (EOM) cluster selection implemented in a transparent way
- Custom metrics supported through user-provided distance functions
- All helper functions exposed so the user can inspect or modify each stage
- Simple and clear code structure designed for research and experimentation

---

## Notebook Contents

The notebook `hdbscan_from_scratch.ipynb` provides a full walkthrough of the algorithm. It includes both theoretical explanations and practical demonstrations.

The notebook is organized as follows:

1. **Background and Algorithm Overview**  
   A detailed explanation of HDBSCAN, including the key definitions and a
   step-by-step walkthrough of how each part of the algorithm is implemented.
   This section also references the corresponding functions in the code.

2. **Experimental Setup**  
   Description of the data used for testing, such as latent MNIST embeddings
   (2-dimensional or higher-dimensional representations).

3. **Results**  
    - t-SNE visual comparison with the official HDBSCAN library  
   - Agreement statistics (e.g., Adjusted Rand Index, cluster size comparison)


##  Minimal Usage Example -->

```python
from HDBSCAN import HDBSCAN_Reimpl

# Create the model
model = HDBSCAN_Reimpl(
    min_pts=10,
    min_cluster_size=20
)

# Fit on data X
model.fit(X)

# Extract labels and any other information
labels = model.result_.labels
condensed_hierarcy = model.result_.condensed_hierarchy
mst_edges = model.result_.mst_edges
stabilities = model.result_.stabilities
```

## Notes

- `labels` is a NumPy array containing the final cluster assignment for each point.
- `condensed_hierarchy` gives access to the condensed tree, including lambda values, cluster sizes, and the parent to children relationships.
- `mst_edges` is a tuple `(i_s, j_s, weights)` that represents the minimum spanning tree built from mutual reachability distances.
- `stabilities` contains stability scores for all clusters that appear in the condensed hierarchy. These values help describe how persistent each cluster is as lambda changes.
