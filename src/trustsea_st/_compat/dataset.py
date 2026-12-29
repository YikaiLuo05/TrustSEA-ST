import os
import json
import glob
import gzip
import io
import torch
import torchvision
import numpy as np
import scanpy as sc
import pandas as pd 
import scprep as scp
import anndata as ad
import seaborn as sns
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import ImageFile, Image
from utils import read_tiff, get_data
from graph_construction import calcADJ
from collections import defaultdict as dfd
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

def _crop_patch_with_padding(im, center, radius):
    """Crop a square patch from an HWC tensor, zero-padding outside image bounds."""
    x, y = int(center[0]), int(center[1])
    size = int(2 * radius)
    height, width = int(im.shape[0]), int(im.shape[1])
    channels = int(im.shape[2])
    patch_dtype = torch.uint8 if torch.is_floating_point(im) else im.dtype
    patch = torch.zeros((size, size, channels), dtype=patch_dtype, device=im.device)

    x0, x1 = x - radius, x + radius
    y0, y1 = y - radius, y + radius
    src_x0, src_x1 = max(x0, 0), min(x1, height)
    src_y0, src_y1 = max(y0, 0), min(y1, width)

    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        src = im[src_x0:src_x1, src_y0:src_y1, :]
        if patch_dtype == torch.uint8 and torch.is_floating_point(src):
            src = src.clamp(0, 255).round().to(torch.uint8)
        patch[
            dst_x0:dst_x0 + (src_x1 - src_x0),
            dst_y0:dst_y0 + (src_y1 - src_y0),
            :
        ] = src.to(patch_dtype)

    fully_inside = x0 >= 0 and y0 >= 0 and x1 <= height and y1 <= width
    return patch, fully_inside


def _build_neighbor_patch_grid(im, centers, radius, grid_size):
    """Build grid-based image-neighborhood patches for each spot."""
    if grid_size <= 1:
        return None, None
    if grid_size % 2 != 1:
        raise ValueError("evidence_neighbor_grid must be an odd integer.")

    n_spots = len(centers)
    size = int(2 * radius)
    half = grid_size // 2
    step = size
    patch_dtype = torch.uint8 if torch.is_floating_point(im) else im.dtype
    patches = torch.zeros((n_spots, grid_size * grid_size, 3, size, size), dtype=patch_dtype)
    mask = torch.zeros((n_spots, grid_size * grid_size), dtype=torch.float32)

    for i, center in enumerate(centers):
        k = 0
        for dx in range(-half, half + 1):
            for dy in range(-half, half + 1):
                shifted = (int(center[0]) + dx * step, int(center[1]) + dy * step)
                patch, valid = _crop_patch_with_padding(im, shifted, radius)
                patches[i, k] = patch.permute(2, 0, 1)
                mask[i, k] = 1.0 if valid else 0.0
                k += 1

    return patches, mask


def _smooth_expression_3x3(expr, coords):
    """Average each spot with its 3x3 coordinate neighborhood, grid-based."""
    expr = np.asarray(expr, dtype=np.float32)
    coords = np.asarray(coords)
    if expr.ndim != 2:
        raise ValueError(f"Expected expression matrix [N,G], got shape {expr.shape}")
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"Expected coordinates [N,2], got shape {coords.shape}")

    coords = np.rint(coords).astype(int)
    coord_to_indices = dfd(list)
    for idx, (row, col) in enumerate(coords):
        coord_to_indices[(int(row), int(col))].append(idx)

    smoothed = np.empty_like(expr, dtype=np.float32)
    for idx, (row, col) in enumerate(coords):
        neighbors = []
        for d_row in (-1, 0, 1):
            for d_col in (-1, 0, 1):
                neighbors.extend(coord_to_indices.get((int(row) + d_row, int(col) + d_col), []))
        if not neighbors:
            neighbors = [idx]
        smoothed[idx] = expr[neighbors].mean(axis=0)
    return smoothed


class ViT_HER2ST(torch.utils.data.Dataset):
    """Some Information about HER2ST"""
    def __init__(self,train=True,fold=0,r=4,flatten=True,ori=False,adj=False,prune='Grid',neighs=4,use_cache=False,evidence_neighbor_grid=0,smooth=False):
        super(ViT_HER2ST, self).__init__()
        
        self.use_cache = use_cache
        self.evidence_neighbor_grid = int(evidence_neighbor_grid or 0)
        self.smooth = bool(smooth)
        if self.use_cache and self.evidence_neighbor_grid > 1:
            raise ValueError("evidence_neighbor_grid requires image loading; use_cache must be False.")
        self.cnt_dir = 'data/her2st/data/ST-cnts'
        self.img_dir = 'data/her2st/data/ST-imgs'
        self.pos_dir = 'data/her2st/data/ST-spotfiles'
        self.lbl_dir = 'data/her2st/data/ST-pat/lbl'
        self.r = 224//r

        # gene_list = list(np.load('data/her_hvg.npy',allow_pickle=True))
        gene_list = list(np.load('data/her_hvg_cut_1000.npy',allow_pickle=True))
        self.gene_list = gene_list
        names = os.listdir(self.cnt_dir)
        names.sort()
        names = [i[:2] for i in names]
        self.train = train
        self.ori = ori
        self.adj = adj
        target_samples = [f"A{i}" for i in range(1, 7)] + [f"B{i}" for i in range(1, 7)]
        # Keep only those that actually exist in cnt_dir
        samples = [s for s in target_samples if s in names]

        te_names = [samples[fold]]
        print(te_names)
        tr_names = list(set(samples)-set(te_names))

        if train:
            self.names = tr_names
        else:
            self.names = te_names

        if not self.use_cache:
            print('Loading imgs...')
            self.img_dict = {i:torch.Tensor(np.array(self.get_img(i))) for i in self.names}
        else:
            print('Using cache, skipping image loading...')
            self.img_dict = {i:None for i in self.names}
        print('Loading metadata...')
        self.meta_dict = {i:self.get_meta(i) for i in self.names}
        self.label={i:None for i in self.names}
        self.lbl2id={
            'invasive cancer':0, 'breast glands':1, 'immune infiltrate':2, 
            'cancer in situ':3, 'connective tissue':4, 'adipose tissue':5, 'undetermined':-1
        }
        if not train and self.names[0] in ['A1','B1','C1','D1','E1','F1','G2','H1','J1']:
            self.lbl_dict={i:self.get_lbl(i) for i in self.names}
            # self.label={i:m['label'].values for i,m in self.lbl_dict.items()}
            idx=self.meta_dict[self.names[0]].index
            lbl=self.lbl_dict[self.names[0]]
            lbl=lbl.loc[idx,:]['label'].values
            # lbl=torch.Tensor(list(map(lambda i:self.lbl2id[i],lbl)))
            self.label[self.names[0]]=lbl
        elif train:
            for i in self.names:
                idx=self.meta_dict[i].index
                if i in ['A1','B1','C1','D1','E1','F1','G2','H1','J1']:
                    lbl=self.get_lbl(i)
                    lbl=lbl.loc[idx,:]['label'].values
                    lbl=torch.Tensor(list(map(lambda i:self.lbl2id[i],lbl)))
                    self.label[i]=lbl
                else:
                    self.label[i]=torch.full((len(idx),),-1)
        self.gene_set = list(gene_list)
        self.exp_dict = {
            i:scp.transform.log(scp.normalize.library_size_normalize(m[self.gene_set].values)) 
            for i,m in self.meta_dict.items()
        }
        if self.smooth:
            self.exp_dict = {
                i: _smooth_expression_3x3(exp, self.meta_dict[i][['x', 'y']].values)
                for i, exp in self.exp_dict.items()
            }
        if self.ori:
            self.ori_dict = {i:m[self.gene_set].values for i,m in self.meta_dict.items()}
            self.counts_dict={}
            for i,m in self.ori_dict.items():
                n_counts=m.sum(1)
                sf = n_counts / np.median(n_counts)
                self.counts_dict[i]=sf
        self.center_dict = {
            i:np.floor(m[['pixel_x','pixel_y']].values).astype(int) 
            for i,m in self.meta_dict.items()
        }
        self.loc_dict = {i:m[['x','y']].values for i,m in self.meta_dict.items()}
        self.adj_dict = {
            i:calcADJ(m,neighs,pruneTag=prune)
            for i,m in self.loc_dict.items()
        }
        self.patch_dict=dfd(lambda :None)
        self.neighbor_patch_dict=dfd(lambda :None)
        self.neighbor_mask_dict=dfd(lambda :None)
        self.lengths = [len(i) for i in self.meta_dict.values()]
        self.cumlen = np.cumsum(self.lengths)
        self.id2name = dict(enumerate(self.names))
        self.flatten=flatten
    def __getitem__(self, index):
        ID=self.id2name[index]
        if not self.use_cache:
            im = self.img_dict[ID]
            im = im.permute(1,0,2)
        # im = torch.Tensor(np.array(self.im))
        exps = self.exp_dict[ID]
        if self.ori:
            oris = self.ori_dict[ID]
            sfs = self.counts_dict[ID]
        centers = self.center_dict[ID]
        loc = self.loc_dict[ID]
        adj = self.adj_dict[ID]
        patches = self.patch_dict[ID]
        neighbor_patches = self.neighbor_patch_dict[ID]
        neighbor_mask = self.neighbor_mask_dict[ID]
        positions = torch.LongTensor(loc)
        patch_dim = 3 * self.r * self.r * 4
        label=self.label[ID]
        exps = torch.Tensor(exps)
        if patches is None:
            n_patches = len(centers)
            if self.flatten:
                patches = torch.zeros((n_patches,patch_dim))
            else:
                patches = torch.zeros((n_patches,3,2*self.r,2*self.r))
            if not self.use_cache:
                for i in range(n_patches):
                    center = centers[i]
                    x, y = center
                    patch = im[(x-self.r):(x+self.r),(y-self.r):(y+self.r),:]
                    if self.flatten:
                        patches[i] = patch.flatten()
                    else:
                        patches[i]=patch.permute(2,0,1)
            self.patch_dict[ID]=patches
        if self.evidence_neighbor_grid > 1 and neighbor_patches is None:
            neighbor_patches, neighbor_mask = _build_neighbor_patch_grid(
                im, centers, self.r, self.evidence_neighbor_grid
            )
            self.neighbor_patch_dict[ID] = neighbor_patches
            self.neighbor_mask_dict[ID] = neighbor_mask
        data=[patches, positions, exps]
        if self.adj:
            data.append(adj)
        if self.ori:
            data+=[torch.Tensor(oris),torch.Tensor(sfs)]
        data.append(torch.Tensor(centers))
        if self.evidence_neighbor_grid > 1:
            data += [neighbor_patches, neighbor_mask]
        data.append(ID)  # Add sample_id for UNI cache lookup
        return data
        
    def __len__(self):
        return len(self.exp_dict)

    def get_img(self,name):
        pre = self.img_dir+'/'+name[0]+'/'+name
        fig_name = os.listdir(pre)[0]
        path = pre+'/'+fig_name
        im = Image.open(path)
        return im

    def get_cnt(self,name):
        path = self.cnt_dir+'/'+name+'.tsv'
        df = pd.read_csv(path,sep='\t',index_col=0)

        return df

    def get_pos(self,name):
        path = self.pos_dir+'/'+name+'_selection.tsv'
        # path = self.pos_dir+'/'+name+'_labeled_coordinates.tsv'
        df = pd.read_csv(path,sep='\t')

        x = df['x'].values
        y = df['y'].values
        x = np.around(x).astype(int)
        y = np.around(y).astype(int)
        id = []
        for i in range(len(x)):
            id.append(str(x[i])+'x'+str(y[i])) 
        df['id'] = id

        return df

    def get_meta(self,name,gene_list=None):
        cnt = self.get_cnt(name)
        pos = self.get_pos(name)
        meta = cnt.join((pos.set_index('id')))

        return meta

    def get_lbl(self,name):
        # path = self.pos_dir+'/'+name+'_selection.tsv'
        path = self.lbl_dir+'/'+name+'_labeled_coordinates.tsv'
        df = pd.read_csv(path,sep='\t')

        x = df['x'].values
        y = df['y'].values
        x = np.around(x).astype(int)
        y = np.around(y).astype(int)
        id = []
        for i in range(len(x)):
            id.append(str(x[i])+'x'+str(y[i])) 
        df['id'] = id
        df.drop('pixel_x', inplace=True, axis=1)
        df.drop('pixel_y', inplace=True, axis=1)
        df.drop('x', inplace=True, axis=1)
        df.drop('y', inplace=True, axis=1)
        df.set_index('id',inplace=True)
        return df

class ViT_cSCC(torch.utils.data.Dataset):
    """cSCC (GSE144239) Dataset - 12 samples, HVG1000"""
    def __init__(self, train=True, r=4, norm=False, fold=0, flatten=True, ori=False, adj=False, prune='NA', neighs=4, use_cache=False, evidence_neighbor_grid=0, smooth=False):
        super(ViT_cSCC, self).__init__()
        self.use_cache = use_cache
        self.evidence_neighbor_grid = int(evidence_neighbor_grid or 0)
        self.smooth = bool(smooth)
        if self.use_cache and self.evidence_neighbor_grid > 1:
            raise ValueError("evidence_neighbor_grid requires image loading; use_cache must be False.")
        self.dir = './data/cSCC/GSE144239_RAW'
        self.r = 224 // r

        patients = ['P2', 'P5', 'P9', 'P10']
        reps = ['rep1', 'rep2', 'rep3']
        names = []
        for p in patients:
            for rep in reps:
                names.append(f"{p}_ST_{rep}")

        self.all_samples = names

        hvg_path = 'data/cSCC_hvg_cut_1000.npy'
        if os.path.exists(hvg_path):
            gene_list = list(np.load(hvg_path, allow_pickle=True))
        else:
            print(f"Warning: {hvg_path} not found, will generate on first run")
            gene_list = None

        self.ori = ori
        self.adj = adj
        self.norm = norm
        self.train = train
        self.flatten = flatten
        self.gene_list = gene_list

        if fold >= len(self.all_samples):
            raise ValueError(f"Fold {fold} exceeds available samples ({len(self.all_samples)})")

        te_names = [self.all_samples[fold]]
        tr_names = list(set(self.all_samples) - set(te_names))

        if train:
            self.names = tr_names
        else:
            self.names = te_names

        print(te_names)
        if not self.use_cache:
            print('Loading imgs...')
            self.img_dict = {i: torch.Tensor(np.array(self.get_img(i))) for i in self.names}
        else:
            print('Using cache, skipping image loading...')
            self.img_dict = {i: None for i in self.names}
        print('Loading metadata...')
        self.meta_dict = {i: self.get_meta(i) for i in self.names}

        if self.gene_list is None:
            self.gene_list = self._compute_hvg(n_top_genes=1000)
            np.save(hvg_path, np.array(self.gene_list))
            print(f"Saved HVG list to {hvg_path}")

        self.gene_set = list(self.gene_list)
        available_genes = set(self.meta_dict[self.names[0]].columns)
        self.gene_set = [g for g in self.gene_set if g in available_genes]

        self.exp_dict = {}
        for i, m in self.meta_dict.items():
            data = m[self.gene_set].values
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            data = scp.normalize.library_size_normalize(data)
            data = scp.transform.log(data)
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            if self.norm:
                data = sc.pp.scale(data)
            self.exp_dict[i] = data

        if self.ori:
            self.ori_dict = {i: m[self.gene_set].values for i, m in self.meta_dict.items()}
            self.counts_dict = {}
            for i, m in self.ori_dict.items():
                n_counts = m.sum(1)
                sf = n_counts / np.median(n_counts)
                self.counts_dict[i] = sf

        self.center_dict = {
            i: np.floor(m[['pixel_x', 'pixel_y']].values).astype(int)
            for i, m in self.meta_dict.items()
        }
        self.loc_dict = {i: m[['x', 'y']].values for i, m in self.meta_dict.items()}
        if self.smooth:
            self.exp_dict = {
                i: _smooth_expression_3x3(exp, self.loc_dict[i])
                for i, exp in self.exp_dict.items()
            }
        self.adj_dict = {
            i: calcADJ(m, neighs, pruneTag=prune)
            for i, m in self.loc_dict.items()
        }
        self.patch_dict = dfd(lambda: None)
        self.neighbor_patch_dict = dfd(lambda: None)
        self.neighbor_mask_dict = dfd(lambda: None)
        self.lengths = [len(i) for i in self.meta_dict.values()]
        self.cumlen = np.cumsum(self.lengths)
        self.id2name = dict(enumerate(self.names))

    def _compute_hvg(self, n_top_genes=1000):
        gene_names = None
        common_genes = None

        # Pass 1: find common genes across samples
        for name in self.all_samples:
            df = self.get_cnt(name)
            cols = df.columns.tolist()
            if gene_names is None:
                gene_names = cols
                common_genes = set(cols)
            else:
                common_genes &= set(cols)

        if not common_genes:
            raise RuntimeError("No common genes found across cSCC samples.")

        # Keep original order from first sample
        common_genes = [g for g in gene_names if g in common_genes]

        mean = np.zeros(len(common_genes), dtype=np.float64)
        m2 = np.zeros(len(common_genes), dtype=np.float64)
        n_total = 0

        # Pass 2: Welford variance on aligned data
        for name in self.all_samples:
            df = self.get_cnt(name)
            df = df.reindex(columns=common_genes, fill_value=0)
            data = df.values.astype(np.float64)
            n_batch = data.shape[0]
            batch_mean = np.mean(data, axis=0)
            batch_m2 = np.sum((data - batch_mean) ** 2, axis=0)

            if n_total == 0:
                mean = batch_mean
                m2 = batch_m2
                n_total = n_batch
                continue

            delta = batch_mean - mean
            total = n_total + n_batch
            mean = mean + delta * n_batch / total
            m2 = m2 + batch_m2 + (delta ** 2) * n_total * n_batch / total
            n_total = total

        var = m2 / max(n_total - 1, 1)
        top_idx = np.argsort(var)[-n_top_genes:][::-1]
        return [common_genes[i] for i in top_idx]

    def __getitem__(self, index):
        ID = self.id2name[index]
        if not self.use_cache:
            im = self.img_dict[ID].permute(1, 0, 2)

        exps = self.exp_dict[ID]
        if self.ori:
            oris = self.ori_dict[ID]
            sfs = self.counts_dict[ID]
        adj = self.adj_dict[ID]
        centers = self.center_dict[ID]
        loc = self.loc_dict[ID]
        patches = self.patch_dict[ID]
        neighbor_patches = self.neighbor_patch_dict[ID]
        neighbor_mask = self.neighbor_mask_dict[ID]
        positions = torch.LongTensor(loc)
        patch_dim = 3 * self.r * self.r * 4
        exps = torch.Tensor(exps)

        if patches is None:
            n_patches = len(centers)
            if self.flatten:
                patches = torch.zeros((n_patches, patch_dim))
            else:
                patches = torch.zeros((n_patches, 3, 2 * self.r, 2 * self.r))

            if not self.use_cache:
                for i in range(n_patches):
                    center = centers[i]
                    x, y = center
                    patch = im[(x - self.r):(x + self.r), (y - self.r):(y + self.r), :]
                    if self.flatten:
                        patches[i] = patch.flatten()
                    else:
                        patches[i] = patch.permute(2, 0, 1)
            patches = patches / 255.0
            self.patch_dict[ID] = patches
        if self.evidence_neighbor_grid > 1 and neighbor_patches is None:
            neighbor_patches, neighbor_mask = _build_neighbor_patch_grid(
                im, centers, self.r, self.evidence_neighbor_grid
            )
            self.neighbor_patch_dict[ID] = neighbor_patches
            self.neighbor_mask_dict[ID] = neighbor_mask

        data = [patches, positions, exps]
        if self.adj:
            data.append(adj)
        if self.ori:
            data += [torch.Tensor(oris), torch.Tensor(sfs)]
        data.append(torch.Tensor(centers))
        if self.evidence_neighbor_grid > 1:
            data += [neighbor_patches, neighbor_mask]
        data.append(ID)
        return data

    def __len__(self):
        return len(self.exp_dict)

    def _find_file(self, pattern):
        matches = glob.glob(os.path.join(self.dir, pattern))
        if not matches:
            raise FileNotFoundError(f"No file matched pattern: {pattern}")
        return matches[0]

    def get_img(self, name):
        path = self._find_file(f"*_{name}.jpg*")
        if path.endswith('.gz'):
            with gzip.open(path, 'rb') as f:
                img_bytes = f.read()
            im = Image.open(io.BytesIO(img_bytes))
        else:
            im = Image.open(path)
        return im

    def get_cnt(self, name):
        path = self._find_file(f"*_{name}_stdata.tsv*")
        df = pd.read_csv(path, sep='\t', index_col=0, compression='infer')
        return df

    def get_pos(self, name):
        path = self._find_file(f"*spot_data-selection-{name}.tsv*")
        df = pd.read_csv(path, sep='\t', compression='infer')

        x = df['x'].values
        y = df['y'].values
        x = np.around(x).astype(int)
        y = np.around(y).astype(int)
        ids = [f"{x[i]}x{y[i]}" for i in range(len(x))]
        df['id'] = ids
        return df

    def get_meta(self, name):
        cnt = self.get_cnt(name)
        pos = self.get_pos(name)
        meta = cnt.join(pos.set_index('id'), how='inner')
        return meta


class ViT_DLPFC(torch.utils.data.Dataset):
    """DLPFC (Dorsolateral Prefrontal Cortex) Dataset - 12 samples"""
    def __init__(self, train=True, fold=0, r=4, flatten=True, ori=False, adj=False, prune='Grid', neighs=4, use_cache=False, evidence_neighbor_grid=0, smooth=False):
        super(ViT_DLPFC, self).__init__()
        self.use_cache = use_cache
        self.evidence_neighbor_grid = int(evidence_neighbor_grid or 0)
        self.smooth = bool(smooth)
        if self.use_cache and self.evidence_neighbor_grid > 1:
            raise ValueError("evidence_neighbor_grid requires image loading; use_cache must be False.")
        self.dir = 'data/dlpfc'
        self.r = 224 // r
        
        # All 12 DLPFC samples
        self.all_samples = ['151507', '151508', '151509', '151510', 
                           '151669', '151670', '151671', '151672',
                           '151673', '151674', '151675', '151676']
        
        # Generate HVG list on first use if not exists
        hvg_path = 'data/dlpfc_hvg_cut_1000.npy'
        if os.path.exists(hvg_path):
            gene_list = list(np.load(hvg_path, allow_pickle=True))
        else:
            print(f"Warning: {hvg_path} not found, will generate on first run")
            gene_list = None  # Will be computed from data
        
        self.gene_list = gene_list
        self.train = train
        self.ori = ori
        self.adj = adj
        self.flatten = flatten
        
        # Leave-one-out cross-validation
        samples = self.all_samples
        te_names = [samples[fold]]
        tr_names = list(set(samples) - set(te_names))
        
        if train:
            self.names = tr_names
        else:
            self.names = te_names
        
        print(f"DLPFC fold {fold}: test={te_names}")
        if not self.use_cache:
            print('Loading imgs...')
            self.img_dict = {i: torch.Tensor(np.array(self.get_img(i))) for i in self.names}
        else:
            print('Using cache, skipping image loading...')
            self.img_dict = {i: None for i in self.names}
        print('Loading metadata...')
        self.meta_dict = {i: self.get_meta(i) for i in self.names}
        
        # If gene_list was None, compute HVGs now
        if self.gene_list is None:
            self.gene_list = self._compute_hvg()
            np.save(hvg_path, np.array(self.gene_list))
            print(f"Saved HVG list to {hvg_path}")
        
        self.gene_set = list(self.gene_list)
        
        # Filter to genes present in data
        available_genes = set(self.meta_dict[self.names[0]].columns)
        self.gene_set = [g for g in self.gene_set if g in available_genes]
        
        self.exp_dict = {}
        for i, m in self.meta_dict.items():
            data = m[self.gene_set].values
            # Handle zeros before log transform
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            data = scp.normalize.library_size_normalize(data)
            data = scp.transform.log(data)
            # Replace any remaining NaN/Inf with 0
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            self.exp_dict[i] = data
        
        if self.ori:
            self.ori_dict = {i: m[self.gene_set].values for i, m in self.meta_dict.items()}
            self.counts_dict = {}
            for i, m in self.ori_dict.items():
                n_counts = m.sum(1)
                sf = n_counts / np.median(n_counts)
                self.counts_dict[i] = sf
        
        self.center_dict = {
            i: np.floor(m[['pixel_x', 'pixel_y']].values).astype(int)
            for i, m in self.meta_dict.items()
        }
        self.loc_dict = {i: m[['x', 'y']].values for i, m in self.meta_dict.items()}
        if self.smooth:
            self.exp_dict = {
                i: _smooth_expression_3x3(exp, self.loc_dict[i])
                for i, exp in self.exp_dict.items()
            }
        self.adj_dict = {
            i: calcADJ(m, neighs, pruneTag=prune)
            for i, m in self.loc_dict.items()
        }
        self.patch_dict = dfd(lambda: None)
        self.neighbor_patch_dict = dfd(lambda: None)
        self.neighbor_mask_dict = dfd(lambda: None)
        self.lengths = [len(i) for i in self.meta_dict.values()]
        self.cumlen = np.cumsum(self.lengths)
        self.id2name = dict(enumerate(self.names))
        
        # Labels (DLPFC has layer annotations)
        self.label = {i: None for i in self.names}
    
    def _compute_hvg(self, n_top_genes=1000):
        """Compute highly variable genes from loaded data."""
        import scanpy as sc_hvg
        
        all_expr = []
        for name in self.names:
            all_expr.append(self.meta_dict[name].select_dtypes(include=[np.number]).values)
        
        # Simple variance-based HVG selection
        combined = np.vstack(all_expr)
        gene_vars = np.var(combined, axis=0)
        gene_names = self.meta_dict[self.names[0]].select_dtypes(include=[np.number]).columns.tolist()
        
        top_idx = np.argsort(gene_vars)[-n_top_genes:][::-1]
        return [gene_names[i] for i in top_idx]
    
    def __getitem__(self, index):
        ID = self.id2name[index]
        if not self.use_cache:
            im = self.img_dict[ID]
            im = im.permute(1, 0, 2)
        exps = self.exp_dict[ID]
        if self.ori:
            oris = self.ori_dict[ID]
            sfs = self.counts_dict[ID]
        centers = self.center_dict[ID]
        loc = self.loc_dict[ID]
        adj = self.adj_dict[ID]
        patches = self.patch_dict[ID]
        neighbor_patches = self.neighbor_patch_dict[ID]
        neighbor_mask = self.neighbor_mask_dict[ID]
        positions = torch.LongTensor(loc)
        patch_dim = 3 * self.r * self.r * 4
        label = self.label[ID]
        exps = torch.Tensor(exps)
        
        if patches is None:
            n_patches = len(centers)
            if self.flatten:
                patches = torch.zeros((n_patches, patch_dim))
            else:
                patches = torch.zeros((n_patches, 3, 2*self.r, 2*self.r))
            
            if not self.use_cache:
                for i in range(n_patches):
                    center = centers[i]
                    x, y = center
                    patch = im[(x-self.r):(x+self.r), (y-self.r):(y+self.r), :]
                    if self.flatten:
                        patches[i] = patch.flatten()
                    else:
                        patches[i] = patch.permute(2, 0, 1)
            
            # Normalize patches from 0-255 to 0-1 to prevent gradient explosion
            patches = patches / 255.0
            self.patch_dict[ID] = patches
        if self.evidence_neighbor_grid > 1 and neighbor_patches is None:
            neighbor_patches, neighbor_mask = _build_neighbor_patch_grid(
                im, centers, self.r, self.evidence_neighbor_grid
            )
            self.neighbor_patch_dict[ID] = neighbor_patches
            self.neighbor_mask_dict[ID] = neighbor_mask
        
        data = [patches, positions, exps]
        if self.adj:
            data.append(adj)
        if self.ori:
            data += [torch.Tensor(oris), torch.Tensor(sfs)]
        data.append(torch.Tensor(centers))
        if self.evidence_neighbor_grid > 1:
            data += [neighbor_patches, neighbor_mask]
        data.append(ID)  # Add sample_id for UNI cache lookup
        return data
    
    def __len__(self):
        return len(self.exp_dict)
    
    def get_img(self, name):
        """Load full-resolution H&E image (TIFF)."""
        tif_path = os.path.join(self.dir, name, f"{name}_full_image.tif")
        return Image.open(tif_path)
    
    def get_meta(self, name):
        """Load gene expression and spatial coordinates."""
        # Load expression from h5
        h5_path = os.path.join(self.dir, name, f'{name}_filtered_feature_bc_matrix.h5')
        adata = sc.read_10x_h5(h5_path)
        adata.var_names_make_unique()
        
        # Load positions
        pos_path = os.path.join(self.dir, name, 'tissue_positions_list.txt')
        if os.path.exists(pos_path):
            pos_df = pd.read_csv(pos_path, header=None, 
                                 names=['barcode', 'in_tissue', 'row', 'col', 'pixel_y', 'pixel_x'])
        else:
            # Try csv format
            pos_path = os.path.join(self.dir, name, 'tissue_positions_list.csv')
            pos_df = pd.read_csv(pos_path)
        
        pos_df = pos_df[pos_df['in_tissue'] == 1]
        pos_df.set_index('barcode', inplace=True)
        
        # Load scale factors
        sf_path = os.path.join(self.dir, name, 'scalefactors_json.json')
        with open(sf_path) as f:
            sf = json.load(f)
        scale = sf['tissue_hires_scalef']
        
        # Scale pixel coordinates
        pos_df['pixel_x'] = pos_df['pixel_x'] * scale
        pos_df['pixel_y'] = pos_df['pixel_y'] * scale
        pos_df['x'] = pos_df['row']
        pos_df['y'] = pos_df['col']
        
        # Match barcodes
        common_barcodes = list(set(adata.obs_names) & set(pos_df.index))
        adata = adata[common_barcodes]
        pos_df = pos_df.loc[common_barcodes]
        
        # Create meta dataframe
        meta = pd.DataFrame(adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X,
                           index=adata.obs_names, columns=adata.var_names)
        meta = meta.join(pos_df[['pixel_x', 'pixel_y', 'x', 'y']])
        
        return meta


