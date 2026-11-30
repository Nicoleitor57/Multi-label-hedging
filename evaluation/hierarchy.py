"""
Hierarchical distance matrices over the label ontology: Graph Distance Error (GDE),
Wu-Palmer (WUP) similarity, LCA heights and the Kosmopoulos hP/hR/hF1.
"""

import torch

def build_hierarchy_data(label_dict, id_to_idx, outside_idx, return_lca=False):
    """
    Constructs the distance matrices and ancestor sets used by the hierarchical metrics
    (hF1, WUP, GDE).

    Args:
        label_dict (dict): Mapping from variable ID to its hierarchical path string.
        id_to_idx (dict): Mapping from variable ID to tensor index.
        outside_idx (int): The index corresponding to the 'Outside' / null class.
        return_lca (bool): also return the LCA leg matrix.

    Returns:
        tuple: (graph_dist_matrix, wup_matrix, ancestors_map)
               or, with return_lca=True,
               (graph_dist_matrix, wup_matrix, ancestors_map, lca_leg_matrix)

    The fourth element is the longer leg of the path, max(depth_i, depth_j) - depth(LCA),
    not the height of the LCA node used by Bertinetto et al. (CVPR 2020); that one is
    `lca_node_height_matrix` below, and `height >= leg` always. GDE sums both legs, the
    leg keeps only the longer one, so the two rank errors differently.

    `ancestors_map` includes the root prefix: depths, GDE and WUP are defined from it.
    The root-excluded sets for hP/hR come from `augmented_sets()`.

    Classes with no path (Outside, unmapped) keep a distance row of zeros, so they read
    as identical to every class. Callers that turn distance into a similarity
    (`exp(-beta*d)`) must mask those rows.
    """
    num_classes = max(max(id_to_idx.values()), outside_idx) + 1
    # Keeps the root prefix (see docstring); hP/hR use `augmented_sets(ancestors_map)`.
    ancestors_map = {i: set() for i in range(num_classes)}

    # Parse hierarchical paths to build ancestor sets for each class
    for var_id, idx in id_to_idx.items():
        path = label_dict.get(var_id, "")
        if not path:
            continue
        parts = path.split("_")
        # e.g., for "A_B_C", ancestors are {"A", "A_B", "A_B_C"}
        anc_set = set(["_".join(parts[:i + 1]) for i in range(len(parts))])
        ancestors_map[idx] = anc_set

    # Initialize matrices
    graph_dist_matrix = torch.zeros(num_classes, num_classes)
    wup_matrix = torch.zeros(num_classes, num_classes)
    lca_leg_matrix = torch.zeros(num_classes, num_classes)   # longer leg, not the LCA height

    # Compute pairwise structural distances
    for i in range(num_classes):
        for j in range(num_classes):
            anc_i = ancestors_map[i]
            anc_j = ancestors_map[j]

            if not anc_i or not anc_j:
                continue

            intersection = anc_i.intersection(anc_j)
            lca_depth = max([len(a.split('_')) for a in intersection]) if intersection else 0

            depth_i = len(anc_i)
            depth_j = len(anc_j)

            # Wu-Palmer Similarity
            if depth_i + depth_j > 0:
                wup_matrix[i, j] = (2.0 * lca_depth) / (depth_i + depth_j)

            # Graph Distance (Shortest path via Lowest Common Ancestor)
            graph_dist_matrix[i, j] = (depth_i - lca_depth) + (depth_j - lca_depth)

            # Longer leg: distance from the deeper node up to the LCA. Not the sum (GDE)
            # and not the LCA node height (`lca_node_height_matrix`).
            lca_leg_matrix[i, j] = max(depth_i, depth_j) - lca_depth

    if return_lca:
        return graph_dist_matrix, wup_matrix, ancestors_map, lca_leg_matrix
    return graph_dist_matrix, wup_matrix, ancestors_map


# --- Kosmopoulos hP / hR / hF1 ---
def n_components(path_str):
    """Number of path components, i.e. the node's depth counting the root as 1."""
    return path_str.count('_') + 1


def augmented_sets(ancestors_map, drop_root=True):
    """Kosmopoulos et al. (DMKD 2015) augmented sets: node + ancestors, minus the root.

    `hP = |Yhat_aug ∩ Y_aug| / |Yhat_aug|` and `hR = |...| / |Y_aug|` exclude the root,
    which every node shares. All paths in `spaces/mama/tree_dict_hier_mama.json` start
    with the template name, so with the root even unrelated nodes (`301` vs `901`) get
    hF1 > 0.

    `drop_root=False` keeps the root, as used by the `hf1` series. In a forest each
    node's own root (every prefix of length 1) is excluded.
    """
    if not drop_root:
        return {i: set(s) for i, s in ancestors_map.items()}
    return {i: {a for a in s if n_components(a) > 1} for i, s in ancestors_map.items()}


def hf1_pair(pred_idx, gold_idx, aug_map):
    """(intersection, |aug(pred)|, |aug(gold)|) for one pair. The micro building block."""
    ap = aug_map.get(int(pred_idx)) or set()
    at = aug_map.get(int(gold_idx)) or set()
    return len(ap & at), len(ap), len(at)


def hf1_scores(preds, golds, aug_map):
    """hP/hR/hF1 over a sequence of (pred, gold) pairs, aggregated two ways.

    `*_micro` is Kosmopoulos' aggregation: sum the intersections and the set sizes over
    all pairs, then divide once (as in HEMKit and the BioASQ Evaluation-Measures).
    `*_macro` averages the per-pair ratios and combines the two averages with the F1
    formula (the F1 of the means); it matches the `hf1` series.
    """
    I = P = T = 0
    hp_sum = hr_sum = 0.0
    n = 0
    for p_, t_ in zip(preds, golds):
        inter, lp, lt = hf1_pair(p_, t_, aug_map)
        n += 1
        I += inter
        P += lp
        T += lt
        if lp:
            hp_sum += inter / lp
        if lt:
            hr_sum += inter / lt
    if n == 0:
        nan = float('nan')
        return {'hp_micro': nan, 'hr_micro': nan, 'hf1_micro': nan,
                'hp_macro': nan, 'hr_macro': nan, 'hf1_macro': nan, 'n': 0}

    def _f1(a, b):
        return (2 * a * b / (a + b)) if (a + b) > 0 else 0.0

    hp_u = I / P if P else 0.0
    hr_u = I / T if T else 0.0
    hp_m = hp_sum / n
    hr_m = hr_sum / n
    return {'hp_micro': hp_u, 'hr_micro': hr_u, 'hf1_micro': _f1(hp_u, hr_u),
            'hp_macro': hp_m, 'hr_macro': hr_m, 'hf1_macro': _f1(hp_m, hr_m),
            'n': n}


# --- Bertinetto mistake severity: height of the LCA node ---
def node_heights(ancestors_map):
    """{path_string: height} over the tree induced by the paths in `ancestors_map`.

    height(n) = length of the longest downward path from n to a leaf of its subtree;
    a leaf has height 0. This is Bertinetto et al.'s mistake-severity primitive.

    The induced tree is every prefix that appears in any ancestor set, including the
    template root and structural nodes that are not classes: the nodes an LCA can be.
    """
    nodes = set()
    for s in ancestors_map.values():
        nodes |= s
    children = {}
    for n in nodes:
        if n_components(n) > 1:
            par = n.rsplit('_', 1)[0]
            children.setdefault(par, []).append(n)
    h = {}

    def _h(n):
        if n in h:
            return h[n]
        kids = children.get(n)
        # iterative-free recursion is safe: max depth here is 5
        h[n] = 0 if not kids else 1 + max(_h(k) for k in kids)
        return h[n]

    for n in nodes:
        _h(n)
    return h


def lca_node_height_matrix(ancestors_map, num_classes=None):
    """[C, C] matrix of Bertinetto severity: the height of the LCA node.

    `height >= leg` (see `build_hierarchy_data(..., return_lca=True)`). Rows for classes
    with no path stay zero, as in `graph_dist_matrix`.

    The height tends to saturate: the template root is the LCA of every cross-family
    pair, so most pairs score the root's height and the leg is the more discriminative
    of the two. Both are reported.
    """
    C = num_classes if num_classes is not None else (max(ancestors_map) + 1)
    H = node_heights(ancestors_map)
    M = torch.zeros(C, C)
    for i in range(C):
        ai = ancestors_map.get(i)
        if not ai:
            continue
        for j in range(C):
            aj = ancestors_map.get(j)
            if not aj:
                continue
            inter = ai & aj
            if not inter:
                continue
            lca = max(inter, key=n_components)
            M[i, j] = H[lca]
    return M