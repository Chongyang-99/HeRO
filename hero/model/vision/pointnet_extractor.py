import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import copy

from typing import Optional, Dict, Tuple, Union, List, Type
from termcolor import cprint
import pdb
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os


def create_mlp(
        input_dim: int,
        output_dim: int,
        net_arch: List[int],
        activation_fn: Type[nn.Module] = nn.ReLU,
        squash_output: bool = False,
) -> List[nn.Module]:
    """
    Create a multi layer perceptron (MLP), which is
    a collection of fully-connected layers each followed by an activation function.

    :param input_dim: Dimension of the input vector
    :param output_dim:
    :param net_arch: Architecture of the neural net
        It represents the number of units per layer.
        The length of this list is the number of layers.
    :param activation_fn: The activation function
        to use after each layer.
    :param squash_output: Whether to squash the output using a Tanh
        activation function
    :return:
    """

    if len(net_arch) > 0:
        modules = [nn.Linear(input_dim, net_arch[0]), activation_fn()]
    else:
        modules = []

    for idx in range(len(net_arch) - 1):
        modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1]))
        modules.append(activation_fn())

    if output_dim > 0:
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_layer_dim, output_dim))
    if squash_output:
        modules.append(nn.Tanh())
    return modules

class PointNetFeaturePCDEncoder(nn.Module):
    """Encoder for Feature Pointcloud
    """

    def __init__(self,
                 in_channels: int=3,
                 out_channels: int=1024,
                 use_layernorm: bool=False,
                 final_norm: str='none',
                 use_projection: bool=True,
                 dropout: float=0.2,
                 **kwargs
                 ):
        super().__init__()
        block_channel = [512, 512, 256]
        cprint("[PointNetFeaturePCDEncoder] use_layernorm: {}".format(use_layernorm), 'cyan')
        cprint("[PointNetFeaturePCDEncoder] use_final_norm: {}".format(final_norm), 'cyan')
       
        self.dropout = dropout
        if dropout > 0:
            self.mlp = nn.Sequential(
                nn.Linear(in_channels, block_channel[0]),
                nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(block_channel[0], block_channel[1]),
                nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(block_channel[1], block_channel[2]),
                nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(in_channels, block_channel[0]),
                nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
                nn.ReLU(),
                nn.Linear(block_channel[0], block_channel[1]),
                nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
                nn.ReLU(),
                nn.Linear(block_channel[1], block_channel[2]),
                nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            )
        
        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

        self.use_projection = use_projection
        if not use_projection:
            self.final_projection = nn.Identity()
            cprint("[PointNetFeaturePCDEncoder] not use projection", "yellow")
            
        VIS_WITH_GRAD_CAM = False
        if VIS_WITH_GRAD_CAM:
            self.gradient = None
            self.feature = None
            self.input_pointcloud = None
            self.mlp[0].register_forward_hook(self.save_input)
            self.mlp[6].register_forward_hook(self.save_feature)
            self.mlp[6].register_backward_hook(self.save_gradient)
         
         
    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x
    
    def save_gradient(self, module, grad_input, grad_output):
        """
        for grad-cam
        """
        self.gradient = grad_output[0]

    def save_feature(self, module, input, output):
        """
        for grad-cam
        """
        if isinstance(output, tuple):
            self.feature = output[0].detach()
        else:
            self.feature = output.detach()
    
    def save_input(self, module, input, output):
        """
        for grad-cam
        """
        self.input_pointcloud = input[0].detach()


class PointNetEncoderXYZ(nn.Module):
    """Encoder for Pointcloud
    """

    def __init__(self,
                 in_channels: int=3,
                 out_channels: int=1024,
                 use_layernorm: bool=False,
                 final_norm: str='none',
                 use_projection: bool=True,
                 **kwargs
                 ):
        """_summary_

        Args:
            in_channels (int): feature size of input (3 or 6)
            input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
            feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
            is_seg (bool, optional): for segmentation or classification. Defaults to False.
        """
        super().__init__()
        block_channel = [64, 128, 256]
        cprint("[PointNetEncoderXYZ] use_layernorm: {}".format(use_layernorm), 'cyan')
        cprint("[PointNetEncoderXYZ] use_final_norm: {}".format(final_norm), 'cyan')
        
        assert in_channels == 3, cprint(f"PointNetEncoderXYZ only supports 3 channels, but got {in_channels}", "red")
       
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, block_channel[0]),
            nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[0], block_channel[1]),
            nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[1], block_channel[2]),
            nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
        )
        
        
        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

        self.use_projection = use_projection
        if not use_projection:
            self.final_projection = nn.Identity()
            cprint("[PointNetEncoderXYZ] not use projection", "yellow")
            
        VIS_WITH_GRAD_CAM = False
        if VIS_WITH_GRAD_CAM:
            self.gradient = None
            self.feature = None
            self.input_pointcloud = None
            self.mlp[0].register_forward_hook(self.save_input)
            self.mlp[6].register_forward_hook(self.save_feature)
            self.mlp[6].register_backward_hook(self.save_gradient)
         
         
    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x
    
    def save_gradient(self, module, grad_input, grad_output):
        """
        for grad-cam
        """
        self.gradient = grad_output[0]

    def save_feature(self, module, input, output):
        """
        for grad-cam
        """
        if isinstance(output, tuple):
            self.feature = output[0].detach()
        else:
            self.feature = output.detach()
    
    def save_input(self, module, input, output):
        """
        for grad-cam
        """
        self.input_pointcloud = input[0].detach()


class PointNetEncoderXYZRGB(nn.Module):
    """Encoder for Pointcloud
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int=1024,
                 use_layernorm: bool=False,
                 final_norm: str='none',
                 use_projection: bool=True,
                 **kwargs
                 ):
        """_summary_

        Args:
            in_channels (int): feature size of input (3 or 6)
            input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
            feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
            is_seg (bool, optional): for segmentation or classification. Defaults to False.
        """
        super().__init__()
        block_channel = [64, 128, 256, 512]
        cprint("pointnet use_layernorm: {}".format(use_layernorm), 'cyan')
        cprint("pointnet use_final_norm: {}".format(final_norm), 'cyan')
        
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, block_channel[0]),
            nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[0], block_channel[1]),
            nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[1], block_channel[2]),
            nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[2], block_channel[3]),
        )
        
       
        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")
         
    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x
    
class HeROEncoder(nn.Module):
    def __init__(self, 
                 observation_space: Dict,
                 out_channel=256,
                 state_mlp_size=(64, 64), state_mlp_activation_fn=nn.ReLU,
                 pointcloud_encoder_cfg=None,
                 feature_pointcloud_encoder_cfg=None,
                 use_pc_color=False,
                 feature_dropout=0.02,
                 pointnet_type='pointnet',
                 fusion_type='simple',  # 'simple', 'attention', 或 'timestep'
                 num_heads=4,           # 用于attention fusion
                 num_stages=4,          # 用于timestep fusion
                 num_timesteps=100,    # 总时间步数
                 use_spatial_cond=False,
                 num_spatial_clusters=8,
                 spatial_feature_dim=64,
                 spatial_type='l2',     # 'l2', 'pca' or 'similarity'
                 use_pose_query=False,  # 是否使用6D pose查询spatial features
                 ):
        super().__init__()
        self.state_key = 'agent_pos'
        self.point_cloud_key = 'point_cloud'
        self.feature_point_cloud_key = 'feature_point_cloud'
        self.cleandift_feature_key = 'cleandift_feature'
        self.pose_6d_key = 'pose_6d'
        self.pose_valid_mask_key = 'pose_valid_mask'
        self.n_output_channels = out_channel
        self.fusion_type = fusion_type
        self.num_timesteps = num_timesteps
        self.use_pose_query = use_pose_query
        
        self.point_cloud_shape = observation_space[self.point_cloud_key]
        self.state_shape = observation_space[self.state_key]
        self.feature_point_cloud_shape = observation_space[self.feature_point_cloud_key]
        
        cprint(f"[HeROEncoder] num_timesteps: {num_timesteps}", "cyan")
        
        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type
        if pointnet_type == "pointnet":
            if use_pc_color:
                pointcloud_encoder_cfg.in_channels = 6
                self.extractor = PointNetEncoderXYZRGB(**pointcloud_encoder_cfg) # useless
            else:
                pointcloud_encoder_cfg.in_channels = 3
                self.extractor = PointNetEncoderXYZ(**pointcloud_encoder_cfg)
        else:
            raise NotImplementedError(f"pointnet_type: {pointnet_type}")
        
        self.feature_dropout = nn.Dropout(feature_dropout)

        if fusion_type == 'simple':
            self.dino_weight = nn.Parameter(torch.tensor(0.5))
            self.diff_weight = nn.Parameter(torch.tensor(0.5))
            self.feature_fusion = lambda dino_feat, diff_feat: \
                self.dino_weight * dino_feat + self.diff_weight * diff_feat
            feature_pointcloud_encoder_cfg.in_channels = feature_pointcloud_encoder_cfg.in_channels
            self.feature_extractor = PointNetFeaturePCDEncoder(**feature_pointcloud_encoder_cfg)

            if feature_dropout > 0:
                self.feature_dropout = nn.Dropout(feature_dropout)
        elif fusion_type == 'cat':
            self.feature_fusion = lambda dino_feat, diff_feat: torch.cat([dino_feat, diff_feat], dim=-1)
            feature_pointcloud_encoder_cfg.in_channels = feature_pointcloud_encoder_cfg.in_channels + self.diff_dim
            self.feature_extractor = PointNetFeaturePCDEncoder(**feature_pointcloud_encoder_cfg)

            if feature_dropout > 0:
                self.feature_dropout = nn.Dropout(feature_dropout)
        else:
            NotImplementedError(f"fusion_type: {fusion_type}")

        if len(state_mlp_size) == 0:
            raise RuntimeError(f"State mlp size is empty")
        elif len(state_mlp_size) == 1:
            net_arch = []
        else:
            net_arch = state_mlp_size[:-1]
        
        output_dim = state_mlp_size[-1]

        self.use_spatial_cond = use_spatial_cond
        self.num_spatial_clusters = num_spatial_clusters
        self.spatial_feature_dim = spatial_feature_dim
        self.spatial_type = spatial_type
        
        self.n_output_channels = output_dim + pointcloud_encoder_cfg['out_channels'] + feature_pointcloud_encoder_cfg['out_channels']
        self.state_mlp = nn.Sequential(*create_mlp(self.state_shape[0], output_dim, net_arch, state_mlp_activation_fn))
        
        if self.use_pose_query and self.use_spatial_cond:
            cprint(f"[HeROEncoder] Using 6D pose query with spatial_feature_dim: {spatial_feature_dim}", "cyan")
            self.pose_encoder = nn.Sequential(
                nn.Linear(12, spatial_feature_dim * 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(spatial_feature_dim * 2, spatial_feature_dim),
                nn.LayerNorm(spatial_feature_dim)
            )

            cprint(f"[HeROEncoder] Using spatial conditioning with {num_spatial_clusters} clusters, spatial_type: {spatial_type}", "cyan")
            self.spatial_encoders = nn.ModuleList([
                PointNetFeaturePCDEncoder(
                    in_channels=feature_pointcloud_encoder_cfg.in_channels,  # xyz坐标
                    out_channels=spatial_feature_dim,
                    use_layernorm=False,
                    final_norm='none',
                    use_projection=True,
                    dropout=0.1
                ) for _ in range(num_spatial_clusters)
            ])
            
            self.pose_spatial_attention = nn.MultiheadAttention(
                embed_dim=spatial_feature_dim, 
                num_heads=num_heads,
                batch_first=True
            )
            self.object_embeddings = nn.Embedding(2, spatial_feature_dim)  # 最多2个对象
            self.n_output_channels += spatial_feature_dim  # 2个对象的pose features
        elif self.use_spatial_cond:
            cprint(f"[HeROEncoder] Using spatial conditioning with {num_spatial_clusters} clusters, spatial_type: {spatial_type}", "cyan")
            self.spatial_encoders = nn.ModuleList([
                PointNetFeaturePCDEncoder(
                    in_channels=3,  # xyz坐标
                    out_channels=spatial_feature_dim,
                    use_layernorm=False,
                    final_norm='none',
                    use_projection=True,
                    dropout=0.1
                ) for _ in range(num_spatial_clusters)
            ])
            self.n_output_channels += spatial_feature_dim * num_spatial_clusters
        else:
            raise NotImplementedError(f"use_spatial_cond: {use_spatial_cond}")
        
    def forward(self, observations: Dict, timesteps=None) -> torch.Tensor:
        """
        Args:
            observations: 包含点云和特征的字典
            timesteps: 形状为 (batch_size,) 的时间步张量，值范围在 [0, num_timesteps-1]
        Returns:
            final_feat: 用于global_cond的特征 [B, feat_dim]
            spatial_features: 用于spatial_cond的聚类特征 [B, K, spatial_dim] 或 None
        """
        points = observations[self.point_cloud_key]
        assert len(points.shape) == 3, cprint(f"point cloud shape: {points.shape}, length should be 3", "red")
        
        pn_feat = self.extractor(points)
        feature_points = self.fuse_feature(observations)  # [B, N, feat_dim]
        feature_feat = self.feature_extractor(feature_points)

        state = observations[self.state_key]
        state_feat = self.state_mlp(state)  
        final_feat = torch.cat([pn_feat, state_feat, feature_feat], dim=-1)

        spatial_features, spatial_features_list = self.extract_spatial_features(feature_points, observations)
        final_feat = torch.cat([final_feat, spatial_features], dim=-1)
        
        final_feat = self.feature_dropout(final_feat)
                    
        return final_feat, spatial_features_list

    def fuse_feature(self, observations):
        dino_feat = observations[self.feature_point_cloud_key][..., 3:]
        cleandift_feat = observations[self.cleandift_feature_key]
        if self.fusion_type == 'simple' or self.fusion_type == 'cat':
            fused_feature = self.feature_fusion(dino_feat, cleandift_feat)
        else:
            NotImplementedError(f"fusion_type: {self.fusion_type}")
        xyz = observations[self.feature_point_cloud_key][..., :3]
        fused_feature = torch.cat([xyz, fused_feature], dim=-1)
        return fused_feature

    def extract_spatial_features(self, feature_points, observations):
        B, N, _ = feature_points.shape
        device = feature_points.device
        
        full_points = observations[self.feature_point_cloud_key]  # [B, N, 3+feat_dim]
        full_points_tensor = full_points.to(device)
        K = self.num_spatial_clusters
        
        if self.spatial_type == 'l2':            
            feature_scores = torch.norm(full_points_tensor, dim=-1)  # [B, N]
            _, sorted_indices = torch.sort(feature_scores, dim=1, descending=True)  # [B, N]
        elif self.spatial_type == 'pca':
            sorted_indices = self._extract_spatial_features_pca(full_points_tensor, B, N)
        elif self.spatial_type == 'similarity':
            sorted_indices = self._extract_spatial_features_similarity(full_points_tensor, B, N)
        else:
            raise ValueError(f"Unsupported spatial_type: {self.spatial_type}")
        
        vis_group_points = False
        if vis_group_points:
            self._vis_group_points(full_points_tensor)
        points_per_cluster = N // K
        
        spatial_features_list = []
        
        for k in range(K):
            start_idx = k * points_per_cluster
            end_idx = (k + 1) * points_per_cluster if k < K-1 else N
            
            cluster_indices = sorted_indices[:, start_idx:end_idx]  
            cluster_feature_points = torch.gather(
                feature_points, 1, 
                cluster_indices.unsqueeze(-1).expand(-1, -1, feature_points.size(-1))
            )  # [B, points_per_cluster, feat_dim]
            
            spatial_feat = self.spatial_encoders[k](cluster_feature_points)  # [B, spatial_dim]
            spatial_features_list.append(spatial_feat)
        
        if hasattr(self, 'pose_encoder'):
            pose_6d = observations['pose_6d']  # [B, 2, 12]
            pose_valid_mask = observations['pose_valid_mask']  # [B, 2]
            
            pose_encoded = self.pose_encoder(pose_6d)  # [B, 2, spatial_feature_dim]
            object_ids = torch.arange(2, device=device).unsqueeze(0).expand(B, -1)
            object_embeds = self.object_embeddings(object_ids)
            pose_queries = pose_encoded + object_embeds  # [B, 2, spatial_feature_dim]
            
            group_features_tensor = torch.stack(spatial_features_list, dim=1)  # [B, K, spatial_feature_dim]
            
            attended_feat, _ = self.pose_spatial_attention(
                query=pose_queries,  # [B, 2, spatial_feature_dim]
                key=group_features_tensor,  # [B, K, spatial_feature_dim]  
                value=group_features_tensor
            )  # [B, 2, spatial_feature_dim]
            
            valid_mask = pose_valid_mask.unsqueeze(-1)  # [B, 2, 1]
            attended_feat = attended_feat * valid_mask
            
            # Proper masked mean - only average over valid poses
            valid_count = pose_valid_mask.sum(dim=1, keepdim=True)  # [B, 1]
            valid_count = torch.clamp(valid_count, min=1)  # Avoid division by zero
            pose_query_feature = (attended_feat * valid_mask).sum(dim=1) / valid_count  # [B, spatial_feature_dim]
            
            return pose_query_feature, spatial_features_list
        else:
            return torch.cat(spatial_features_list, dim=-1), spatial_features_list
    
    def _extract_spatial_features_pca(self, full_points_tensor, B, N):
        """
        使用PCA方法对点进行排序分组 (并行化版本)
        Args:
            full_points_tensor: [B, N, 3+feat_dim] 包含xyz坐标和特征的点云
            B: batch size
            N: 点的数量
            
        Returns:
            sorted_indices: [B, N] 排序后的点索引
        """
        if B == 1:
            features_np = full_points_tensor[0].cpu().numpy()
            pca = PCA(n_components=1)
            pca.fit(features_np)
            projected_features = pca.transform(features_np)
            sorted_indices = np.argsort(projected_features[:, 0])
            return torch.from_numpy(sorted_indices).unsqueeze(0).to(full_points_tensor.device)
        
        device = full_points_tensor.device
        features_centered = full_points_tensor - full_points_tensor.mean(dim=1, keepdim=True)
        
        cov_matrices = torch.bmm(features_centered.transpose(1, 2), features_centered) / (N - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrices)
        first_principal_components = eigenvectors[:, :, -1:] 

        projected_features = torch.bmm(features_centered, first_principal_components)
        sorted_indices = torch.argsort(projected_features.squeeze(-1), dim=1)
        
        return sorted_indices

    def _extract_spatial_features_similarity(self, full_points_tensor, B, N):
        """
        Args:
            full_points_tensor: [B, N, 3+feat_dim] 包含xyz坐标和特征的点云
            B: batch size
            N: 点的数量
            
        Returns:
            sorted_indices: [B, N] 
        """
        device = full_points_tensor.device
        all_features = full_points_tensor  # [B, N, 3+feat_dim]
        
        all_features_norm = F.normalize(all_features, p=2, dim=2)  # [B, N, 3+feat_dim]
        cosine_similarity = torch.bmm(all_features_norm, all_features_norm.transpose(1, 2))  # [B, N, N]
        
        cosine_similarity = torch.clamp(cosine_similarity, -1.0 + 1e-7, 1.0 - 1e-7) 
        angles = torch.acos(cosine_similarity)  # [B, N, N] 
        
        angle_similarity = (torch.pi - angles) / torch.pi 
        
        batch_eye = torch.eye(N, device=device).unsqueeze(0).expand(B, -1, -1)  # [B, N, N]
        angle_similarity = angle_similarity * (1 - batch_eye)
        
        sorted_indices = self._angle_based_sorting(all_features_norm, angles, B, N) 
        
        return sorted_indices

    def _angle_based_sorting(self, features_norm, angles, B, N):
        """
        基于特征角度的简单排序方法（批量并行版本）
        
        Args:
            features_norm: [B, N, feat_dim] 归一化的特征向量
            angles: [B, N, N] 点与点之间的角度矩阵
            B: batch size
            N: 点的数量
            
        Returns:
            sorted_indices: [B, N] 排序后的点索引
        """
        device = features_norm.device
        
        mean_directions = features_norm.mean(dim=1)  # [B, feat_dim]
        mean_directions = F.normalize(mean_directions, p=2, dim=1)  # [B, feat_dim]
        
        cosine_with_main = torch.einsum('bni,bi->bn', features_norm, mean_directions)  # [B, N]
        cosine_with_main = torch.clamp(cosine_with_main, -1.0 + 1e-7, 1.0 - 1e-7)
        
        angles_with_main = torch.acos(cosine_with_main)  # [B, N]
        
        angle_scores = torch.pi - angles_with_main  # [B, N] 转换为得分：角度小得分高
        
        sorted_indices = torch.argsort(angle_scores, dim=1, descending=True)  # [B, N]
        
        return sorted_indices

    def _vis_group_points(self, full_points_tensor, save_dir="./vis_clustering"):
        """
        Visualize the results of three different clustering methods
        Args:
            full_points_tensor: [B, N, 3+feat_dim] 点云数据
            save_dir: 保存可视化结果的目录
        """
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        B, N, _ = full_points_tensor.shape
        K = self.num_spatial_clusters
        
        points = full_points_tensor[0].cpu().numpy()  # [N, 3+feat_dim]
        xyz = points[:, :3]  # [N, 3]
        
        clustering_methods = {
            'l2': self._get_l2_indices,
            'pca': self._get_pca_indices, 
            'similarity': self._get_similarity_indices
        }
        
        fig = plt.figure(figsize=(18, 6))
        
        for i, (method_name, method_func) in enumerate(clustering_methods.items()):
            ax = fig.add_subplot(1, 3, i+1, projection='3d')
            
            sorted_indices = method_func(full_points_tensor[0:1], 1, N)[0].cpu().numpy()
            
            points_per_cluster = N // K
            colors = plt.cm.Set3(np.linspace(0, 1, K))  
            
            for k in range(K):
                start_idx = k * points_per_cluster
                end_idx = (k + 1) * points_per_cluster if k < K-1 else N
                
                cluster_indices = sorted_indices[start_idx:end_idx]
                cluster_xyz = xyz[cluster_indices]
                
                ax.scatter(cluster_xyz[:, 0], cluster_xyz[:, 1], cluster_xyz[:, 2], 
                          c=[colors[k]], label=f'Cluster {k+1}', alpha=0.7, s=20)
            
            ax.set_title(f'{method_name.upper()} Clustering', fontsize=14, fontweight='bold')
            ax.set_xlabel('X')
            ax.set_ylabel('Y') 
            ax.set_zlabel('Z')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            ax.view_init(elev=20, azim=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'clustering_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        self._save_individual_clustering(full_points_tensor, save_dir)
        self._save_clustering_stats(full_points_tensor, save_dir)
        
        cprint(f"[HeROEncoder] Clustering visualization saved to {save_dir}", "green")

    def _get_l2_indices(self, full_points_tensor, B, N):
        """Get the sorting index of the L2 method"""
        feature_scores = torch.norm(full_points_tensor, dim=-1)
        _, sorted_indices = torch.sort(feature_scores, dim=1, descending=True)
        return sorted_indices
    
    def _get_pca_indices(self, full_points_tensor, B, N):
        """Get the sorting index of the PCA method"""
        return self._extract_spatial_features_pca(full_points_tensor, B, N)
    
    def _get_similarity_indices(self, full_points_tensor, B, N):
        """获取相似度方法的排序索引"""
        return self._extract_spatial_features_similarity(full_points_tensor, B, N)
        
    def _save_individual_clustering(self, full_points_tensor, save_dir):
        """保存每种聚类方法的单独可视化"""
        B, N, _ = full_points_tensor.shape
        K = self.num_spatial_clusters
        points = full_points_tensor[0].cpu().numpy()
        xyz = points[:, :3]
        
        clustering_methods = {
            'l2': self._get_l2_indices,
            'pca': self._get_pca_indices,
            'similarity': self._get_similarity_indices
        }
        
        for method_name, method_func in clustering_methods.items():
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            sorted_indices = method_func(full_points_tensor[0:1], 1, N)[0].cpu().numpy()
            points_per_cluster = N // K
            colors = plt.cm.tab10(np.linspace(0, 1, K))
            
            for k in range(K):
                start_idx = k * points_per_cluster
                end_idx = (k + 1) * points_per_cluster if k < K-1 else N
                
                cluster_indices = sorted_indices[start_idx:end_idx]
                cluster_xyz = xyz[cluster_indices]
                
                ax.scatter(cluster_xyz[:, 0], cluster_xyz[:, 1], cluster_xyz[:, 2],
                          c=[colors[k]], label=f'Cluster {k+1}', alpha=0.8, s=30)
            
            ax.set_title(f'{method_name.upper()} Clustering Method', fontsize=16, fontweight='bold')
            ax.set_xlabel('X Coordinate', fontsize=12)
            ax.set_ylabel('Y Coordinate', fontsize=12)
            ax.set_zlabel('Z Coordinate', fontsize=12)
            ax.legend()
            ax.view_init(elev=20, azim=45)
            
            plt.savefig(os.path.join(save_dir, f'{method_name}_clustering.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()

    def _save_clustering_stats(self, full_points_tensor, save_dir):
        """Save the clustering statistics"""
        B, N, _ = full_points_tensor.shape
        K = self.num_spatial_clusters
        points = full_points_tensor[0].cpu().numpy()
        xyz = points[:, :3]
        features = points[:, 3:]
        
        stats_file = os.path.join(save_dir, 'clustering_stats.txt')
        
        with open(stats_file, 'w') as f:
            f.write("=== Clustering Statistics ===\n\n")
            f.write(f"Total Points: {N}\n")
            f.write(f"Number of Clusters: {K}\n")
            f.write(f"Points per Cluster: {N // K}\n")
            f.write(f"Feature Dimension: {features.shape[1]}\n\n")
            
            clustering_methods = {
                'L2': self._get_l2_indices,
                'PCA': self._get_pca_indices,
                'Similarity': self._get_similarity_indices
            }
            
            for method_name, method_func in clustering_methods.items():
                f.write(f"=== {method_name} Method ===\n")
                
                sorted_indices = method_func(full_points_tensor[0:1], 1, N)[0].cpu().numpy()
                points_per_cluster = N // K
                
                cluster_stats = []
                for k in range(K):
                    start_idx = k * points_per_cluster
                    end_idx = (k + 1) * points_per_cluster if k < K-1 else N
                    
                    cluster_indices = sorted_indices[start_idx:end_idx]
                    cluster_xyz = xyz[cluster_indices]
                    cluster_features = features[cluster_indices]
                    
                    # 计算聚类内统计信息
                    center = np.mean(cluster_xyz, axis=0)
                    distances_to_center = np.linalg.norm(cluster_xyz - center, axis=1)
                    avg_distance = np.mean(distances_to_center)
                    std_distance = np.std(distances_to_center)
                    
                    # 特征统计
                    feature_mean = np.mean(cluster_features, axis=0)
                    feature_std = np.std(cluster_features, axis=0)
                    
                    cluster_stats.append({
                        'center': center,
                        'avg_distance': avg_distance,
                        'std_distance': std_distance,
                        'feature_mean_norm': np.linalg.norm(feature_mean),
                        'feature_std_mean': np.mean(feature_std),
                        'size': end_idx - start_idx
                    })
                    
                    f.write(f"Cluster {k+1}:\n")
                    f.write(f"  Size: {end_idx - start_idx}\n")
                    f.write(f"  Center: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]\n")
                    f.write(f"  Avg Distance to Center: {avg_distance:.3f}\n")
                    f.write(f"  Std Distance to Center: {std_distance:.3f}\n")
                    f.write(f"  Feature Mean Norm: {np.linalg.norm(feature_mean):.3f}\n")
                    f.write(f"  Feature Std Mean: {np.mean(feature_std):.3f}\n\n")
                
                # 计算聚类间距离
                centers = np.array([stats['center'] for stats in cluster_stats])
                inter_cluster_distances = []
                for i in range(K):
                    for j in range(i+1, K):
                        dist = np.linalg.norm(centers[i] - centers[j])
                        inter_cluster_distances.append(dist)
                
                f.write(f"Inter-cluster Statistics:\n")
                f.write(f"  Average Inter-cluster Distance: {np.mean(inter_cluster_distances):.3f}\n")
                f.write(f"  Min Inter-cluster Distance: {np.min(inter_cluster_distances):.3f}\n")
                f.write(f"  Max Inter-cluster Distance: {np.max(inter_cluster_distances):.3f}\n")
                
                # 计算聚类紧密度 (平均聚类内距离)
                avg_intra_distance = np.mean([stats['avg_distance'] for stats in cluster_stats])
                f.write(f"  Average Intra-cluster Distance: {avg_intra_distance:.3f}\n")
                
                # 计算轮廓系数近似值
                silhouette_approx = np.mean(inter_cluster_distances) / avg_intra_distance if avg_intra_distance > 0 else 0
                f.write(f"  Clustering Quality (approx): {silhouette_approx:.3f}\n\n")
        
        cprint(f"[HeROEncoder] Clustering statistics saved to {stats_file}", "cyan")

    def output_shape(self):
        return self.n_output_channels
