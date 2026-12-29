import torch
import json
import numpy as np
import scanpy as sc
import anndata as ad
from tqdm import tqdm
from dataset import ViT_HER2ST, ViT_cSCC
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
import datetime
import os

def pk_load(fold,mode='train',flatten=False,dataset='her2st',r=4,ori=True,adj=True,prune='Grid',neighs=4, use_cache=False, evidence_neighbor_grid=0, smooth=False):
    assert dataset in ['her2st','cscc','dlpfc']
    if dataset=='her2st':
        dataset = ViT_HER2ST(
            train=(mode=='train'),fold=fold,flatten=flatten,
            ori=ori,neighs=neighs,adj=adj,prune=prune,r=r,
            use_cache=use_cache, evidence_neighbor_grid=evidence_neighbor_grid,
            smooth=smooth,
        )
    elif dataset=='cscc':
        dataset = ViT_cSCC(
            train=(mode=='train'),fold=fold,flatten=flatten,
            ori=ori,neighs=neighs,adj=adj,prune=prune,r=r,
            use_cache=use_cache, evidence_neighbor_grid=evidence_neighbor_grid,
            smooth=smooth,
        )
    elif dataset=='dlpfc':
        from dataset import ViT_DLPFC
        dataset = ViT_DLPFC(
            train=(mode=='train'),fold=fold,flatten=flatten,
            ori=ori,neighs=neighs,adj=adj,prune=prune,r=r,
            use_cache=use_cache, evidence_neighbor_grid=evidence_neighbor_grid,
            smooth=smooth,
        )
    return dataset

def test(model, test, device='cuda'):
    model = model.to(device)
    model.eval()
    pred_batches = []
    center_batches = []
    gt_batches = []
    loss = 0
    with torch.no_grad():
        for batch in tqdm(test):
            # Extract sample_id (last element due to dataset modification)
            sample_id = batch[-1]
            if isinstance(sample_id, (list, tuple)):
                sample_id = sample_id[0]
            
            neighbor_patches = None
            neighbor_mask = None
            has_evidence_neighbors = (
                len(batch) >= 4
                and torch.is_tensor(batch[-3])
                and torch.is_tensor(batch[-2])
                and batch[-3].dim() == 6
                and batch[-2].dim() == 3
            )
            if has_evidence_neighbors:
                neighbor_patches = batch[-3]
                neighbor_mask = batch[-2]
                center = batch[-4]
            else:
                # Extract center (spatial coords) - second to last
                center = batch[-2]
            
            # Extract other inputs
            patch, position, exp, adj = batch[0], batch[1], batch[2], batch[3]
            
            patch, position, adj = patch.to(device), position.to(device), adj.to(device).squeeze(0)
            if neighbor_patches is not None:
                neighbor_patches = neighbor_patches.to(device)
                neighbor_mask = neighbor_mask.to(device)
            
            outputs = model(
                patch,
                position,
                adj,
                sample_id=sample_id,
                neighbor_patches=neighbor_patches,
                neighbor_mask=neighbor_mask,
            )
            pred = outputs[0]
            
            pred_batches.append(pred.squeeze(0).cpu().numpy())
            center_batches.append(center.squeeze(0).cpu().numpy())
            gt_batches.append(exp.squeeze(0).cpu().numpy())
    if not pred_batches:
        raise ValueError("Prediction loader produced no batches")
    preds = np.concatenate(pred_batches, axis=0)
    ct = np.concatenate(center_batches, axis=0)
    gt = np.concatenate(gt_batches, axis=0)
    adata = ad.AnnData(preds)
    adata.obsm['spatial'] = ct
    adata_gt = ad.AnnData(gt)
    adata_gt.obsm['spatial'] = ct
    return adata, adata_gt

def get_R(data1,data2,dim=1,func=pearsonr):
    adata1=data1.X
    adata2=data2.X
    r1,p1=[],[]
    for g in range(data1.shape[dim]):
        if dim==1:
            r,pv=func(adata1[:,g],adata2[:,g])
        elif dim==0:
            r,pv=func(adata1[g,:],adata2[g,:])
        r1.append(r)
        p1.append(pv)
    r1=np.array(r1)
    p1=np.array(p1)
    return r1,p1

def get_top_genes_by_variance(adata_gt):
    """Get gene indices sorted by variance (HVG), highest first"""
    gene_var = np.var(adata_gt.X, axis=0)
    top_indices = np.argsort(gene_var)[::-1]
    return top_indices

def get_top_genes_by_expression(adata_gt):
    """Get gene indices sorted by mean expression (HEG), highest first"""
    gene_mean = np.mean(adata_gt.X, axis=0)
    top_indices = np.argsort(gene_mean)[::-1]
    return top_indices

def get_genes_sorted_by_pcc(pcc_all):
    """Get gene indices sorted by PCC, highest first, handling NaNs"""
    # Replace NaNs with -1 for sorting purposes (so they appear at the bottom)
    pcc_clean = np.nan_to_num(pcc_all, nan=-1.0)
    return np.argsort(pcc_clean)[::-1]

def get_metrics_for_indices(data1, data2, indices, func=pearsonr):
    """Compute mean PCC and MSE for a specific list of gene indices"""
    indices = np.asarray(indices, dtype=int)
    if indices.size == 0:
        return np.nan, np.nan
    adata1 = data1.X[:, indices]
    adata2 = data2.X[:, indices]
    
    # Compute PCCs
    r_list = []
    for i in range(len(indices)):
        # Calculate for each gene column
        r, _ = func(adata1[:, i], adata2[:, i])
        r_list.append(r)
    
    mean_pcc = np.nanmean(r_list)
    mse = np.nanmean((adata1 - adata2) ** 2)
    return mean_pcc, mse

def compute_main_performance_metrics(
    pred,
    gt,
    gene_group_sizes=(50, 100, 300),
    hvg_indices=None,
    heg_indices=None,
    gene_subset_ranking_source="evaluation_ground_truth",
):
    """
    Compute the main paper/reporting metrics in one stable schema.

    Gene PCC is computed across spots for each gene. Spot PCC is computed across
    genes for each spot. HVG/HEG use top variance/expression genes; LVG/LEG use
    the bottom-variance/bottom-expression genes.
    """
    n_genes = pred.shape[1]
    gene_group_sizes = [int(k) for k in gene_group_sizes if int(k) > 0]

    pcc_gene, _ = get_R(pred, gt, dim=1, func=pearsonr)
    pcc_spot, _ = get_R(pred, gt, dim=0, func=pearsonr)
    if (hvg_indices is None) != (heg_indices is None):
        raise ValueError("hvg_indices and heg_indices must be provided together")
    if hvg_indices is None:
        hvg_indices = get_top_genes_by_variance(gt)
        heg_indices = get_top_genes_by_expression(gt)
    else:
        hvg_indices = np.asarray(hvg_indices, dtype=int)
        heg_indices = np.asarray(heg_indices, dtype=int)
        if hvg_indices.size != n_genes or heg_indices.size != n_genes:
            raise ValueError(
                "Frozen HVG/HEG rankings must each contain one index per evaluated gene"
            )
        expected = np.arange(n_genes)
        if not np.array_equal(np.sort(hvg_indices), expected):
            raise ValueError("hvg_indices must be a permutation of evaluated gene indices")
        if not np.array_equal(np.sort(heg_indices), expected):
            raise ValueError("heg_indices must be a permutation of evaluated gene indices")

    metrics = {
        'pcc_all': pcc_gene,
        'pcc_gene': pcc_gene,
        'pcc_spot': pcc_spot,
        'pcc_all_mean': float(np.nanmean(pcc_gene)),
        'gene_pcc_mean': float(np.nanmean(pcc_gene)),
        'spot_pcc_mean': float(np.nanmean(pcc_spot)),
        'pcc_spot_mean': float(np.nanmean(pcc_spot)),
        'mse_all': float(np.nanmean((pred.X - gt.X) ** 2)),
        'n_spots': int(pred.shape[0]),
        'n_genes': int(n_genes),
        'gene_subset_ranking_source': str(gene_subset_ranking_source),
    }

    for k in gene_group_sizes:
        kk = min(k, n_genes)
        hvg_key = f'hvg{k}'
        heg_key = f'heg{k}'
        pcc_hvg, mse_hvg = get_metrics_for_indices(pred, gt, hvg_indices[:kk])
        pcc_heg, mse_heg = get_metrics_for_indices(pred, gt, heg_indices[:kk])
        metrics[f'{hvg_key}_pcc'] = float(pcc_hvg)
        metrics[f'{hvg_key}_mse'] = float(mse_hvg)
        metrics[f'{heg_key}_pcc'] = float(pcc_heg)
        metrics[f'{heg_key}_mse'] = float(mse_heg)
        metrics[f'top{k}_hvg_indices'] = hvg_indices[:kk]
        metrics[f'top{k}_heg_indices'] = heg_indices[:kk]

    lvg_k = min(300, n_genes)
    pcc_lvg, mse_lvg = get_metrics_for_indices(pred, gt, hvg_indices[-lvg_k:])
    pcc_leg, mse_leg = get_metrics_for_indices(pred, gt, heg_indices[-lvg_k:])
    metrics['lvg300_pcc'] = float(pcc_lvg)
    metrics['lvg300_mse'] = float(mse_lvg)
    metrics['leg300_pcc'] = float(pcc_leg)
    metrics['leg300_mse'] = float(mse_leg)
    metrics['bottom300_hvg_pcc'] = float(pcc_lvg)
    metrics['bottom300_hvg_mse'] = float(mse_lvg)
    metrics['bottom300_heg_pcc'] = float(pcc_leg)
    metrics['bottom300_heg_mse'] = float(mse_leg)
    metrics['lvg300_indices'] = hvg_indices[-lvg_k:]
    metrics['leg300_indices'] = heg_indices[-lvg_k:]

    if 50 in gene_group_sizes:
        metrics['pcc_top50_hvg'] = metrics['hvg50_pcc']
        metrics['pcc_top50_hvg_mean'] = metrics['hvg50_pcc']
        metrics['pcc_top50_heg'] = metrics['heg50_pcc']
        metrics['pcc_top50_heg_mean'] = metrics['heg50_pcc']
        metrics['mse_top50_hvg'] = metrics['hvg50_mse']
        metrics['mse_top50_heg'] = metrics['heg50_mse']

    return metrics

def detailed_evaluation_report(pred, gt, fold, run_name="experiment", gene_list=None, save_dir="results", output_path=None):
    """
    Generates a detailed evaluation report and saves it to a file.
    
    Args:
        pred: AnnData object with predictions
        gt: AnnData object with ground truth
        fold: Fold number
        run_name: Name of the run for filename
        gene_list: Optional list of gene names corresponding to columns
        save_dir: Directory to save the report (default: "results")
    """
    # 1. Basic Setup
    n_genes = pred.shape[1]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{run_name}_{timestamp}_evaluation.txt"
    filepath = output_path if output_path is not None else os.path.join(save_dir, filename)
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. Calculate All-Gene and Spot Metrics
    main_metrics = compute_main_performance_metrics(pred, gt)
    pcc_all = main_metrics['pcc_all']
    pcc_all_mean = main_metrics['pcc_all_mean']
    pcc_spot_mean = main_metrics['spot_pcc_mean']
    mse_all = main_metrics['mse_all']
    
    # 3. Get Sorted Indices
    hvg_indices = get_top_genes_by_variance(gt)
    heg_indices = get_top_genes_by_expression(gt)
    pcc_sorted_indices = get_genes_sorted_by_pcc(pcc_all)
    
    # 4. Define Thresholds
    k_list = [10, 30, 50, 100, 300]
    
    # 5. Helper function to format sections
    def format_k_metrics(title, indices, k_list):
        lines = [f"{title}:"]
        # Top K
        for k in k_list:
            if k > n_genes: continue
            curr_indices = indices[:k]
            pcc, mse = get_metrics_for_indices(pred, gt, curr_indices)
            lines.append(f"  Top {k:3d} - PCC: {pcc:.4f}, MSE: {mse:.6f}")
        
        # Bottom K
        for k in k_list:
            if k > n_genes: continue
            curr_indices = indices[-k:]
            pcc, mse = get_metrics_for_indices(pred, gt, curr_indices)
            lines.append(f"  Bottom {k:3d} - PCC: {pcc:.4f}, MSE: {mse:.6f}")
        lines.append("")
        return "\n".join(lines)
    
    # 6. Build Report Content
    lines = []
    lines.append("=" * 60)
    lines.append(f"Final Test Results (Fold {fold})")
    lines.append("=" * 60)
    lines.append("")
    
    lines.append(f"All {n_genes} Genes:")
    lines.append(f"  - PCC Mean: {pcc_all_mean:.4f}")
    lines.append(f"  - Spot PCC Mean: {pcc_spot_mean:.4f}")
    lines.append(f"  - MSE: {mse_all:.6f}")
    lines.append("")
    
    lines.append(format_k_metrics("High Variance Genes (HVG)", hvg_indices, k_list))
    lines.append(format_k_metrics("High Expression Genes (HEG)", heg_indices, k_list))
    lines.append(format_k_metrics("Top PCC Genes", pcc_sorted_indices, k_list))
    
    # 7. Top 20 Genes Detail
    lines.append("=" * 60)
    lines.append("Top 20 Genes Ranked by PCC:")
    lines.append("=" * 60)
    lines.append(f"{'Rank':4s} {'Gene Name':30s} {'PCC':10s} {'MSE':10s}")
    lines.append("-" * 60)
    
    for i in range(min(20, n_genes)):
        idx = pcc_sorted_indices[i]
        gene_name = gene_list[idx] if gene_list is not None else f"Gene_{idx}"
        pcc_val = pcc_all[idx]
        # Calculate MSE for this specific gene
        mse_val = np.mean((pred.X[:, idx] - gt.X[:, idx]) ** 2)
        
        pcc_str = f"{pcc_val:.4f}" if not np.isnan(pcc_val) else "nan"
        lines.append(f"{i+1:4d} {gene_name:30s} {pcc_str:10s}     {mse_val:.6f}")
    
    lines.append("=" * 60)
    
    report_text = "\n".join(lines)
    
    # 8. Print and Save
    print(report_text)
    with open(filepath, "w") as f:
        f.write(report_text)
    print(f"\n[INFO] Detailed evaluation report saved to: {filepath}")


def _dataset_results_name(dataset):
    if dataset.lower() == 'cscc':
        return 'cSCC'
    return dataset


def save_fold_outputs(pred, gt, dataset, fold, gene_list=None, output_root="results", run_tag=None):
    timestamp = run_tag or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_dir = _dataset_results_name(dataset)
    run_dir = os.path.join(output_root, dataset_dir, f"fold{fold}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    pred_arr = pred.X if isinstance(pred, ad.AnnData) else np.asarray(pred)
    gt_arr = gt.X if isinstance(gt, ad.AnnData) else np.asarray(gt)

    pred_path = os.path.join(run_dir, f"{fold}-{timestamp}_pred.npy")
    gt_path = os.path.join(run_dir, f"{fold}-{timestamp}_gt.npy")
    np.save(pred_path, pred_arr)
    np.save(gt_path, gt_arr)

    gene_list_path = None
    if gene_list is not None:
        gene_list = list(gene_list)
        gene_list_path = os.path.join(run_dir, "gene_list.txt")
        with open(gene_list_path, "w") as f:
            f.write("\n".join(gene_list))
        np.save(os.path.join(run_dir, "gene_list.npy"), np.array(gene_list))

    config = {
        "dataset": dataset,
        "fold": fold,
        "timestamp": timestamp,
        "n_spots": int(pred_arr.shape[0]),
        "n_genes": int(pred_arr.shape[1]),
        "pred_path": pred_path,
        "gt_path": gt_path,
        "gene_list_path": gene_list_path,
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    return run_dir, pred_path, gt_path

def cluster(adata,label):
    idx=label!='undetermined'
    tmp=adata[idx]
    l=label[idx]
    sc.pp.pca(tmp)
    sc.tl.tsne(tmp)
    kmeans = KMeans(n_clusters=len(set(l)), init="k-means++", random_state=0).fit(tmp.obsm['X_pca'])
    p=kmeans.labels_.astype(str)
    lbl=np.full(len(adata),str(len(set(l))))
    lbl[idx]=p
    adata.obs['kmeans']=lbl
    return p,round(ari_score(p,l),3)

def compute_all_metrics(
    pred,
    gt,
    top_k=50,
    hvg_indices=None,
    heg_indices=None,
    gene_subset_ranking_source="evaluation_ground_truth",
):
    """
    Backward-compatible wrapper around the main paper/reporting metric schema.
    """
    sizes = sorted({50, 100, 300, int(top_k)})
    return compute_main_performance_metrics(
        pred,
        gt,
        gene_group_sizes=sizes,
        hvg_indices=hvg_indices,
        heg_indices=heg_indices,
        gene_subset_ranking_source=gene_subset_ranking_source,
    )
