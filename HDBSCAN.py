from dataclasses import dataclass
import torch
from typing import Optional, Callable, Tuple, List
import faiss
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
import math
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import numpy as np
from KNN import KNN_Methods
import time
from tqdm import tqdm
from termcolor import cprint
from collections import defaultdict
import hdbscan

"""Note: need to fix confidence scores and assignment of labels"""


@dataclass
class ClusterHierarchy:
    # Tree structure
    parents: np.ndarray            # (num_nodes,) parent pointer; -1 for root(s)
    cluster_sizes: np.ndarray      # (num_nodes,) size of each node's cluster
    children: List[Tuple[int,int]] # for internal nodes: list of (left_child_id, right_child_id) by creation order

    # Lifetimes / weights (HDBSCAN uses 1/lambda convention; store the weights you actually use)
    weight_appearance: np.ndarray  # (num_nodes,) weight at which node is created (merge edge)
    weight_consumed:  np.ndarray   # (num_nodes,) weight at which node is merged into parent; +inf for final root

@dataclass
class CondensedHierarchy:
    # parents: np.ndarray
    # sizes: np.ndarray
    # children: List[Tuple[int,int]]
    # lambdas: np.ndarray
    children_dict: dict[int, list[int]]
    lambda_dict: dict[int, float]
    size_dict: dict[int, int]  
    

    

@dataclass
class HDBSCANResult:
    labels: np.ndarray # Cluster labels for each point
    confidence: Optional[np.ndarray] = None # confidence scores for each point that its correctly clustered
    condensed_hierarchy: Optional[CondensedHierarchy] = None # condensed hierarchy of clusters
    mst_edges: Optional[np.ndarray] = None # edges in the minimum spanning tree
    stabilities: Optional[np.ndarray] = None # stability scores for each cluster
    selected_clusters: Optional[List[int]] = None # list of selected cluster IDs


def safe_inverse(w):
    # If input is exactly zero, return infinity.
    # (avoids ZeroDivisionError when computing 1/w)
    if w == 0:
        return float('inf')

    # If input itself is infinite, return 0.
    # (since 1/∞ should be 0 in the limit)
    elif math.isinf(w):
        return 0
    # Otherwise, return the reciprocal of the input.
    else:
        return 1 / w


        
def excess_of_mass(
    hierarchy: CondensedHierarchy,
    stability_dict: np.ndarray,
    n: int
    ) -> List[int]:
        """
        Compute cluster selection using the Excess of Mass (EOM) method.
        Given a condensed hierarchy and stability values, this function
        returns the list of cluster IDs selected by EOM.

        EOM selects a cluster C if:
            EOM(C) = stability(C)    (i.e., selecting C beats selecting its children)
        and no ancestor of C is also selected.
        """

        children_dict = hierarchy.children_dict
        size_dict = hierarchy.size_dict
        lambda_dict = hierarchy.lambda_dict

        # Identify root nodes (those that never appear as children)
        parent_nodes = set(children_dict.keys())
        child_nodes = set()

        for ch_list in children_dict.values():
            child_nodes.update(ch_list)

        root_nodes = parent_nodes - child_nodes

        is_leaf = lambda u: u < n
        is_internal = lambda u: u >= n
        eps = 1e-12 # numerical tolerance


        locally_selected = {} # locally_selected[C] = True means EOM chooses C
        EOM_values = defaultdict(lambda: 0.0)  # EOM_values[C] = computed EOM value of cluster C

        stack = list(root_nodes)
        order = []

        # post-order traversal computing childrens EOM before parents
        while stack:
            parent = stack.pop()
            order.append(parent)
            for child in children_dict.get(parent, []):
                 # Only traverse clusters with size > 1 (non-singletons)
                if size_dict[child] > 1:
                    stack.append(child)
        order = order[::-1]  # reverse to get post-order

        # post-order DP to compute optimal subtree stability and local selection values

        
        for parent in order:
             # Compute sum of children's EOM values
            EOM_SUM_children = sum(EOM_values[child] for child in children_dict.get(parent, []))
            # EOM(parent) = best of selecting parent or selecting its subtree
            EOM_value = max(stability_dict.get(parent, 0.0), EOM_SUM_children)
            EOM_values[parent] = EOM_value

            # Check if selecting the parent is strictly better
            if EOM_value - EOM_SUM_children > eps:
                locally_selected[parent] = True


        # Final pass:
        # Traverse from roots downward; pick a cluster if:
        #   - it is locally selected, AND
        #   - none of its ancestors were selected.
        selected_clusters = []
        stack = list(root_nodes)
        while stack:
            cluster = stack.pop()
            if cluster in locally_selected:
                # If cluster is locally selected, record it and do NOT explore children
                selected_clusters.append(cluster)
            else:
                # Otherwise explore children (if non-singleton)
                for child in children_dict.get(cluster, []):
                    if size_dict[child] > 1:
                        stack.append(child)


      

        return selected_clusters






class HDBSCAN_Reimpl(KNN_Methods):
    def __init__(
        self,
        min_pts: int,
        min_cluster_size: int,
        metric: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        chunk_size: int = 512,
        cluster_selection_method: Callable = excess_of_mass,
        use_hdbscan_slt: bool = False
    ):
        """
        Initialize an HDBSCAN clustering object.

        Args:
            min_pts (int): Number of neighbors used to compute core distances.
            min_cluster_size (int): Minimum number of points required for a cluster to be considered valid.
            metric (Callable): Optional custom distance function. Defaults to L2 distance.
            device (str): 'cpu' or 'cuda'. If None, defaults to 'cpu'.
            chunk_size (int): Number of points processed at a time when computing pairwise distances.
            use_faiss (bool): If True, uses FAISS for kNN search, otherwise computers kNN exactly.
        """
        self.min_pts = min_pts
        self.min_cluster_size = min_cluster_size
        self.metric = metric
        self.k = min_pts  # Alias for min_points in kNN search
        self.chunk_size = chunk_size
        self.cluster_selection_method = cluster_selection_method
        self.use_hdbscan_slt = use_hdbscan_slt

        # Outputs after fitting
        self.labels_ = None             # Final cluster labels
        self.confidence_ = None         # Confidence scores in [0, 1] per point)
        self.mst_ = None                # Edges in the mutual reachability MST
        self.result_ = None             # Stores full result (HDBSCANResult object)
        self.knn_ = None
        self.mst_j_s = None
        self.mst_i_s_ = None
        self.selected_clusters_ = None

    

    def fit(self, X: np.ndarray, log_var: Optional[np.ndarray] = None) -> 'HDBSCAN_Reimpl':
        """
        Run the HDBSCAN clustering algorithm on input data X.
        Stores results in self.labels_, self.confidence_, self.mst_ and self.result_.
        
        """
        n = X.shape[0]
        X = np.ascontiguousarray(X, dtype=np.float64)
        if log_var is not None:
            log_var = _as_numpy_f32(log_var)
            if log_var.shape != X.shape:
                raise ValueError(f"log_var shape {log_var.shape} must match X shape {X.shape}")

        # Step 1: Compute k-nearest neighbors
        if self.metric is None:
            knn_dist, knn_idx = self._knn_faiss(X, k=self.k)
        else:
            knn_dist, knn_idx = self._knn(X, log_var=log_var, k=self.k)

        self.knn_ = (knn_dist, knn_idx)


        # Step 2: Compute core distances (distance to kth nearest neighbor)
        core_distances = self._core_distances(knn_dist, min_pts=self.min_pts)

        # Step 3: Compute mutual reachability distances
        i_indicies, j_indicies, mreach = self._mutual_reachability(knn_dist, knn_idx, core_distances)

        # Step 4: Build MST from mutual reachability graph
        if self.use_hdbscan_slt:
            hdb_ref = hdbscan.HDBSCAN(min_cluster_size=self.min_cluster_size, min_samples=self.min_pts, metric="euclidean", gen_min_span_tree=True)
            labels_ref = hdb_ref.fit_predict(X)
            slt = hdb_ref.single_linkage_tree_
            df_slt = slt.to_pandas()
            mst_arr = hdb_ref.minimum_spanning_tree_.to_numpy()
            mst_i_s = mst_arr[:, 0].astype(int)
            mst_j_s = mst_arr[:, 1].astype(int)
            mst_edge_weights = mst_arr[:, 2].astype(float)

            my_cluster_hierarchy = self._build_hierarchy(
                                    mst_i_s,
                                    mst_j_s,
                                    mst_edge_weights,
                                    n
                                    )

            children_my_hierarchy = my_cluster_hierarchy.children
            n_nodes = 2 * n - 1
            their_parents = np.arange(n_nodes, dtype=np.int64) 
            their_cluster_sizes = np.zeros(n_nodes, dtype=np.int64)
            their_cluster_sizes[:n] = 1
            their_children = [(-1, -1) for _ in range(n-1)] # Children list for each internal node in the dendrogram

            their_weight_appearance = np.full(n_nodes, np.nan, dtype=np.float64) # Weight at which each cluster appears
            their_weight_appearance[:n] = 0.0  # Leaf nodes appear at weight 0
            their_weight_consumed = np.full(n_nodes, np.inf, dtype=np.float64)
            
            for i in range(n, 2*n-1):
                their_left_child = int(df_slt[df_slt['parent'] == i]['left_child'])
                their_right_child = int(df_slt[df_slt['parent'] == i]['right_child'])
                their_dist = df_slt[df_slt['parent'] == i]['distance'].iloc[0]
                their_children_i = set((their_left_child, their_right_child))
                my_left_child, my_right_child = children_my_hierarchy[i - n]
                my_children = set((int(my_left_child), int(my_right_child)))
                their_parents[their_left_child] = i
                their_parents[their_right_child] = i
                their_children[i-n]=(their_left_child, their_right_child)
                their_weight_appearance[i] = their_dist
                their_weight_consumed[my_left_child] = their_dist
                their_weight_consumed[my_right_child] = their_dist
                their_cluster_sizes[i] = df_slt[df_slt['parent'] == i]['size'].iloc[0]


            their_parents[-1] = -1

            their_hierarchy = ClusterHierarchy(parents=their_parents,
                    cluster_sizes=their_cluster_sizes,
                    children=their_children,
                    weight_appearance=their_weight_appearance,
                    weight_consumed=their_weight_consumed)
            cluster_hierarchy = their_hierarchy

        else:
            mst_i_s, mst_j_s, mst_edge_weights = self._mst(mreach, i_indicies, j_indicies, n)
            # Step 5: Build hierarchy of cluster merges from MST
            cluster_hierarchy = self._build_hierarchy(mst_i_s, mst_j_s, mst_edge_weights, n)
        self.mst_ = mst_edge_weights
        self.mst_i_s_ = mst_i_s
        self.mst_j_s_ = mst_j_s

        
        

        # Step 6: Condense hierarchy based on min_cluster_size
        condensed_hierarchy = self._condense_hierarchy(cluster_hierarchy, n)

        # Step 7: Compute stabilities for each cluster in condensed hierarchy
        stabilities = self._compute_stabilities_points(condensed_hierarchy, n)
        
        # Step 8: Traverse hierarchy to extract locally chosen clusters
        selected_clusters = self.cluster_selection_method(condensed_hierarchy, stabilities, n)
        self.selected_clusters_ = selected_clusters

        # Step 9: Traverse hierarchy to extract final clusters
        labels, confidence = self._find_clustering(
            condensed_hierarchy,
            stabilities,
            n
        )

        self.labels_ = labels
        self.confidence_ = confidence



        # Step 8: Store all results in dataclass
        self.result_ = HDBSCANResult(
            labels=labels,
            confidence=confidence,
            condensed_hierarchy=condensed_hierarchy,
            mst_edges=(mst_i_s, mst_j_s, mst_edge_weights),
            selected_clusters=selected_clusters,
        )
        return self

    
    def _core_distances(self, knn_dist: np.ndarray, min_pts: int) -> np.ndarray:
        """
        Compute core distances for each point in the dataset.

        """
        core_distances = knn_dist[:, min_pts - 1] # distance to the k-th nearest neighbor
        return core_distances
    
    def _mutual_reachability(
        self,
        knn_dist: np.ndarray,
        knn_idx: np.ndarray,
        core_distances: np.ndarray
    ) -> np.ndarray:
        """
        Compute the mutual reachability distances for all k-NN edges in the dataset. mreach(i,j) = max(core(i), core(j), dist(i,j)

        """
        if knn_dist.ndim != 2 or knn_idx.ndim != 2:
            raise ValueError("knn_dist and knn_idx must be 2D (n, k)")
        n, k = knn_idx.shape

        if knn_dist.shape != (n, k):
            raise ValueError(f"knn_dist shape {knn_dist.shape} != knn_idx shape {(n, k)}")
        if core_distances.shape != (n,):
            raise ValueError(f"core_distances must be shape ({n},), got {core_distances.shape}")

        # Create source indices for each vertex (k copies needed for each neighbour)
        i_indices = np.repeat(np.arange(n, dtype=np.int64), k)
        # Flatten the neighbor indices
        j_indices = knn_idx.ravel().astype(np.int64) 
        # Flatten the distances to get edge-wise distances
        wij = knn_dist.ravel().astype(np.float64) 

        # Get core distances for each endpoint of each edge
        core_i = core_distances[i_indices].astype(np.float64)
        core_j = core_distances[j_indices].astype(np.float64)

        # Mutual reachability distance = max(core_i, core_j, actual_distance)
        mreach = np.maximum.reduce([core_i, core_j, wij]) .astype(np.float64)
        return i_indices, j_indices, mreach

    def _mst(
        self,
        mreach: np.ndarray,
        i_indices: np.ndarray,
        j_indices: np.ndarray,
        n: int,
        symmetrize = None     # make graph undirected 
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the Minimum Spanning Tree (MST) of the mutual reachability graph.


        symmetrize:
            - 'max' (safe for asymmetric distances) : W <- max(W, W^T)
            - 'min' (optimistic, can over-connect)  : W <- min(W, W^T)
            - 'avg'                                 : W <- (W + W^T)/2
             - None                                  : use directed weights as-is (MST then runs on that)

        """
        # Construct sparse mutual reachability graph in COO format
        mreach = np.asarray(mreach, dtype=np.float64)
        i_indices = np.asarray(i_indices, dtype=np.int64)
        j_indices = np.asarray(j_indices, dtype=np.int64)

        G = coo_matrix((mreach, (i_indices, j_indices)), shape=(n, n))


        # symmetrize if requested
        if symmetrize == "max":
            G = G.maximum(G.T)
        elif symmetrize == "min":
            G = G.minimum(G.T)
        elif symmetrize == "avg":
            # (G + G.T)/2 while preserving sparsity pattern
            # sum then scale; coalesce duplicates by converting to CSR/COO
            G = (G + G.T) * 0.5
        elif symmetrize is None:
            pass  # use directed weights as-is
        else:
            raise ValueError(f"symmetrize must be one of 'max','min','avg',None; got {symmetrize!r}")

        # Compute the MST using SciPy's implementation
        mst = minimum_spanning_tree(G).tocoo()

        # Extract edges and weights from the MST
        i_s = mst.row.astype(np.int64)
        j_s = mst.col.astype(np.int64)
        mst_edge_weights = mst.data.astype(np.float64)

        return i_s, j_s, mst_edge_weights





    def _build_hierarchy(
        self,
        i_s: np.ndarray,
        j_s: np.ndarray,
        mst_edge_weights: np.ndarray,
        n: int
    ) -> ClusterHierarchy:
        """
        Construct the dendrogram from the MST.

        This function processes the edges of a Minimum Spanning Tree (MST) in order of increasing weight 
        and builds a binary clustering tree (dendrogram), where each merge corresponds to an edge 
        in the MST. Each merge creates a new internal cluster node, assigning it a unique cluster ID.

        Args:
            i_s (np.ndarray): (num_edges,) source node indices of edges in the MST
            j_s (np.ndarray): (num_edges,) target node indices of edges in the MST
            mst_edge_weights (np.ndarray): (num_edges,) weights of the MST edges
            n (int): number of original data points (leaf nodes)
        """

        # Sort edges by ascending weight
        order = np.lexsort([np.maximum(i_s, j_s), np.minimum(i_s, j_s), mst_edge_weights])
        u_sorted = i_s[order].astype(np.int64,   copy=False)
        v_sorted = j_s[order].astype(np.int64,   copy=False)
        w_sorted = mst_edge_weights[order].astype(np.float64, copy=False)

        # Initialize information for union-find structure and cluster data
        n_nodes = 2 * n - 1
        parents = np.arange(n_nodes, dtype=np.int64) # Parent pointer for each cluster node
        cluster_sizes = np.zeros(n_nodes, dtype=np.int64) # Size of each cluster
        cluster_sizes[:n] = 1  # Leaf nodes (original points) have size 1

        curr_cluster_id = n  # Next available ID for internal cluster nodes

        children = [(-1, -1) for _ in range(n-1)] # Children list for each internal node in the dendrogram

        weight_appearance = np.full(n_nodes, np.nan, dtype=np.float64) # Weight at which each cluster appears
        weight_appearance[:n] = 0.0  # Leaf nodes appear at weight 0
        weight_consumed = np.full(n_nodes, np.inf, dtype=np.float64) # Weight at which each cluster is merged into parent

        # Union-find with path compression
        def find_parent(u):
            while parents[u] != u:
                parents[u] = parents[parents[u]]
                u = parents[u]
            return u

        # Process each edge in non-decreasing order of weight
        for u, v, weight in zip(u_sorted, v_sorted, w_sorted):
            # Find current cluster representatives for endpoints
            cluster_id_u = find_parent(u)
            cluster_id_v = find_parent(v)

             # Skip if already in the same cluster (edge would create a cycle)
            if cluster_id_u == cluster_id_v:
                continue
            
            # Merge clusters: assign a new parent ID
            parents[cluster_id_u] = curr_cluster_id
            parents[cluster_id_v] = curr_cluster_id
            parents[curr_cluster_id] = curr_cluster_id  # parent of new cluster is itself

            # Update new cluster size
            size = cluster_sizes[cluster_id_u] + cluster_sizes[cluster_id_v]
            cluster_sizes[curr_cluster_id] = size
    

            # Record weight of appearance and consumption for each cluster
            weight_appearance[curr_cluster_id] = weight
            weight_consumed[cluster_id_u] = weight
            weight_consumed[cluster_id_v] = weight


             # Register child clusters under current merged cluster
            children[curr_cluster_id-n] = (cluster_id_u, cluster_id_v)


             # Update ID for next internal node
            curr_cluster_id += 1
            if curr_cluster_id >= n_nodes:
                break

        # mark top node(s): convert self-parent to -1
        for node in range(n_nodes):
            if parents[node] == node:
                parents[node] = -1
        

        return ClusterHierarchy(
            parents=parents,
            cluster_sizes=cluster_sizes,
            children=children,
            weight_appearance=weight_appearance,
            weight_consumed=weight_consumed
            )

    def _condense_hierarchy(self, hierarchy: ClusterHierarchy, n: int) -> CondensedHierarchy:

        """
        Build the condensed hierarchy D′ from the full hierarchy D.

        This implements the HDBSCAN condensation rule:
            - Only clusters of size >= min_cluster_size are kept as "stable" nodes
            - Small clusters (< m) are recursively pushed down until they attach to
            the next valid ancestor
            - lambda_birth values determine persistence
            - Leaves (points) always appear in the condensed tree

        The condensed tree is represented by:
            children_dict : parent → list of child clusters
            size_dict     : cluster_id → cluster size
            lambda_dict   : cluster_id → λ_birth(cluster)
        """
        
        children = hierarchy.children
        cluster_sizes = hierarchy.cluster_sizes
        weight_appearance = hierarchy.weight_appearance
        weight_consumed = hierarchy.weight_consumed
        
         # Root cluster ID in the full hierarchy D
        root = 2*n-2
        is_leaf = lambda u: u < n

        # The condensed hierarchy data structures we will fill
        children_dict: dict[int, list[int]] = defaultdict(list)  # parent_id → list[row_indices]
        lambda_dict: dict[int, float] = {}        # cluster_id → lambda(cluster)
        size_dict: dict[int, int] = {}            # cluster_id → size(cluster)

        stack = [(root, root, None)]

        def add_to_condensed(id, parent_id, size, lam):

            children_dict[parent_id].append(id) if parent_id is not None else None
            size_dict[id] = size
            lambda_dict[id] = lam

       

        while stack:
            curr_id, lowest_anc_condensed, sig_anc_in_hierarchy = stack.pop()
             
            if is_leaf(curr_id):
                lam_birth = 0.0 if sig_anc_in_hierarchy is None else safe_inverse(weight_appearance[sig_anc_in_hierarchy])
                add_to_condensed(curr_id, lowest_anc_condensed, 1, lam_birth)
                continue
            
            left_child_id, right_child_id = children[curr_id-n]
            if cluster_sizes[curr_id] < self.min_cluster_size:     
                stack.append((left_child_id, lowest_anc_condensed, sig_anc_in_hierarchy))
                stack.append((right_child_id, lowest_anc_condensed, sig_anc_in_hierarchy))

            else:
                l_size = cluster_sizes[left_child_id]
                r_size = cluster_sizes[right_child_id]

                
                
                
                if l_size >= self.min_cluster_size and r_size >= self.min_cluster_size:
                    
                    stack.append((left_child_id, left_child_id, curr_id))
                    stack.append((right_child_id, right_child_id, curr_id))
                    safe_lambda = safe_inverse(weight_appearance[curr_id])
                    add_to_condensed(left_child_id, lowest_anc_condensed, cluster_sizes[left_child_id], safe_lambda)
                    add_to_condensed(right_child_id, lowest_anc_condensed, cluster_sizes[right_child_id], safe_lambda)
                
                else:
                    stack.append((left_child_id, lowest_anc_condensed, curr_id))
                    stack.append((right_child_id, lowest_anc_condensed, curr_id))
            

        return CondensedHierarchy(
            lambda_dict = lambda_dict,
            size_dict = size_dict,
            children_dict = children_dict
        )
                




    def _compute_stabilities_points(self, hierarchy: CondensedHierarchy, n: int) -> np.ndarray:
        """
        Compute lambda values for each point in each cluster based on the hierarchy.
        """

        children_dict = hierarchy.children_dict
        lambda_dict = hierarchy.lambda_dict
        size_dict = hierarchy.size_dict
        

        is_leaf = lambda u: u < n

        stability_dict = {}
        root_nodes  = set(children_dict.keys()) - set(size_dict.keys()) 
        for parent, children in children_dict.items():
            if parent not in root_nodes:
                stability = 0.0
                for child in children:
                    stability += size_dict[child] * lambda_dict[child]
                stability -= size_dict[parent] * lambda_dict[parent]
                stability_dict[parent] = stability

        
        return stability_dict



       

        
        

    def _find_clustering(self, hierarchy: CondensedHierarchy,  selected_clusters: List, n: int) -> Tuple[np.ndarray, np.ndarray]:

        """
        Selects clusters from the hierarchy by maximizing stability, following the HDBSCAN approach.

        Node indexing convention:
            - Leaves (points): 0 .. n-1
            - Internal clusters: n .. 2n-2
            z- Root: 2n-2

        """


        children_dict = hierarchy.children_dict
        size_dict = hierarchy.size_dict
        lambda_dict = hierarchy.lambda_dict

        parent_nodes = set(children_dict.keys())
        child_nodes = set()

        for ch_list in children_dict.values():
            child_nodes.update(ch_list)

        labels = np.full(n, -1, dtype=np.int64)  # -1 means noise
        confidence = np.zeros(n, dtype=np.float64)

        root_nodes = parent_nodes - child_nodes

        for index, cluster_id in enumerate(selected_clusters):
            descendants = children_dict.get(cluster_id, [])
            while descendants:
                descendant_id = descendants.pop()

                if size_dict[descendant_id] > 1:
                    descendants.extend(children_dict.get(descendant_id, []))
                else:
                    labels[descendant_id] = index
        
        return labels, confidence


        



        
                    

