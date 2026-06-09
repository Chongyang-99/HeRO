from typing import Dict
import torch
import numpy as np
import copy
import sys
import os
current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(current_file_path)
sys.path.append(os.path.join(parent_dir, '../../'))
from hero.common.pytorch_util import dict_apply
from hero.common.replay_buffer import ReplayBuffer
from hero.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from hero.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from hero.dataset.base_dataset import BaseDataset
import pdb

class HeRODataset(BaseDataset):
    def __init__(self,
            zarr_path, 
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            task_name=None,
            use_cleandift_key=None,
            ):
        super().__init__()
        self.task_name = task_name
        print('zarr_path: ', zarr_path)
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=['state', 'action', 'point_cloud', 'feature_point_cloud', 'cleandift_feature', 'pose_6d', 'pose_valid_mask']) # 'img'
        
        self.cleandift_keys = ['us1', 'us2', 'us3', 'us4', 'us5', 'us6', 'us7', 'us8', 'us9', 'us10', 'us2_us5_us8']
        assert use_cleandift_key in self.cleandift_keys, f"use_cleandift_key must be in {self.cleandift_keys}"
        
        self.cleandift_components = self.replay_buffer['cleandift_feature'].shape[-1] // len(self.cleandift_keys)
        self.use_cleandift_key = use_cleandift_key
        
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)
        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=horizon,
            pad_before=pad_before, 
            pad_after=pad_after,
            episode_mask=train_mask)
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        
        cleandift_index = self.cleandift_keys.index(self.use_cleandift_key)
        
        data = {
            'action': self.replay_buffer['action'],
            'agent_pos': self.replay_buffer['state'][...,:],
            'point_cloud': self.replay_buffer['point_cloud'],
            'feature_point_cloud': self.replay_buffer['feature_point_cloud'],
            'cleandift_feature': self.replay_buffer['cleandift_feature'][...,self.cleandift_components*cleandift_index:self.cleandift_components*(cleandift_index+1)],
            'pose_6d': self.replay_buffer['pose_6d']
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        agent_pos = sample['state'][:,].astype(np.float32) # (agent_posx2, block_posex3)
        point_cloud = sample['point_cloud'][:,].astype(np.float32) # (T, 1024, 6)
        feature_point_cloud = sample['feature_point_cloud'][:,].astype(np.float32)
        
        cleandift_index = self.cleandift_keys.index(self.use_cleandift_key)
        cleandift_feature = sample['cleandift_feature'][...,self.cleandift_components*cleandift_index:self.cleandift_components*(cleandift_index+1)].astype(np.float32)
        
        # Add 6D pose data
        pose_6d = sample['pose_6d'][:,].astype(np.float32) # T, 2, 12 (2 objects, 12D pose each)
        pose_valid_mask = sample['pose_valid_mask'][:,].astype(np.float32) # T, 2 (validity mask)
        
        data = {
            'obs': {
                'point_cloud': point_cloud, # T, 1024, 6
                'agent_pos': agent_pos, # T, D_pos
                'feature_point_cloud': feature_point_cloud, # T, ..., 3+feature_dim
                'cleandift_feature': cleandift_feature, # T, ..., 5
                'pose_6d': pose_6d, # T, 2, 12
                'pose_valid_mask': pose_valid_mask # T, 2
            },
            'action': sample['action'].astype(np.float32) # T, D_action
        }
        return data
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data
