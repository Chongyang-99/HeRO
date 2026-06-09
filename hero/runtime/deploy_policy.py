# import packages and module here
import sys
import warnings
import os
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

current_file_path = os.path.abspath(__file__)
runtime_directory = os.path.dirname(current_file_path)
repo_root = os.path.abspath(os.path.join(runtime_directory, "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from hero.runtime.hero_paths import add_dependency_paths, asset_path, get_pca_root, get_sam_checkpoint

add_dependency_paths()

import torch
import sapien.core as sapien
import traceback
import numpy as np
import subprocess
import cv2
from envs import *
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from hydra.core.hydra_config import HydraConfig
from hydra import main as hydra_main
import pathlib
from omegaconf import OmegaConf
import yaml
from datetime import datetime
import importlib

from hero.runtime.grounded_sam_utils import patch_groundingdino_loader_from_env
from hero.runtime.cleandift_utils import patch_cleandift_from_env

from hero.hero_policy import *
from dino import DINO
from Detect_and_Seg import GroundedSAM
from hero.runtime.feature_tracking import HeROTracker
from hero.runtime.virtual_space import HeROVirtualSpace
from cleandift import CleanDIFT

from hero.common.pytorch_util import dict_apply

def get_masks_from_prompt(detect_and_seg, color, prompt_info, topk):
    """
    根据 prompt 信息获取 masks - improved from HeRO dataset script
    
    Args:
        detect_and_seg: GroundedSAM 检测器
        color: RGB 图像
        prompt_info: prompt 信息，可以是字符串或数组
        topk: 期望的对象数量
        
    Returns:
        masks: 检测到的 masks，按照 prompt 顺序排列
    """
    if isinstance(prompt_info, str):
        # prompt 是字符串，直接使用 topk 获取 mask
        masks = detect_and_seg.detect_and_seg(color, prompt_info, topk=topk)
        # Sort masks using the sort_masks function from the HeRO script
        from hero.runtime.vision_utils import sort_masks
        masks = sort_masks(masks)
    elif isinstance(prompt_info, list) and len(prompt_info) == topk:
        # prompt 是数组且长度等于 topk，逐个获取 mask，按顺序保持
        all_masks = []
        for single_prompt in prompt_info:
            single_masks = detect_and_seg.detect_and_seg(color, single_prompt, topk=1)
            all_masks.extend(single_masks)
        masks = torch.stack(all_masks) if all_masks else torch.empty(0)
    else:
        raise ValueError(f"Invalid prompt format. Expected string or list of length {topk}, got {type(prompt_info)} with length {len(prompt_info) if isinstance(prompt_info, list) else 'N/A'}")
    
    return masks

def encode_obs(observation, feature_point_cloud=None, cleandift_feature=None, poses=None):  # Post-Process Observation
    obs = dict()
    obs['agent_pos'] = observation['joint_action']['vector']
    obs['point_cloud'] = observation['pointcloud']
    if feature_point_cloud is not None:
        obs['feature_point_cloud'] = feature_point_cloud
    if cleandift_feature is not None:
        obs['cleandift_feature'] = cleandift_feature
    
    # Add pose information if available
    if poses is not None:
        camera = 'head_camera'
        cam2world_matrix = observation['observation'][camera]['cam2world_gl']
        
        # Convert poses to 6D representation (position + rotation matrix)
        # Pad to maximum 2 objects and create valid mask
        poses_6d = []
        valid_mask = []
        
        for i in range(2):  # Always pad to 2 objects
            if i < len(poses):
                # Valid pose exists
                pose = poses[i]
                real_obj_world_matrix = cam2world_matrix @ np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0,0,0,1]]) @ pose
                position = real_obj_world_matrix[:3, 3]  # translation
                rotation_matrix = real_obj_world_matrix[:3, :3]  # rotation matrix
                # Flatten rotation matrix and concatenate with position for 6D representation
                pose_6d = np.concatenate([position, rotation_matrix.flatten()])
                poses_6d.append(pose_6d)
                valid_mask.append(1.0)  # Valid pose
            else:
                # Pad with zeros for missing poses
                poses_6d.append(np.zeros(12))  # 3 position + 9 rotation
                valid_mask.append(0.0)  # Invalid pose
        
        obs['pose_6d'] = np.array(poses_6d, dtype=np.float32)
        obs['pose_valid_mask'] = np.array(valid_mask, dtype=np.float32)
    
    for k, v in obs.items():
        if isinstance(v, np.ndarray) and v.dtype != np.float32:
            obs[k] = v.astype(np.float32)
    
    return obs

def get_model(usr_args):
    config_path = os.path.join(repo_root, "hero", "config")
    config_name = f"{usr_args['config_name']}.yaml"
    task_name = usr_args['task_name']

    with initialize_config_dir(version_base=None, config_dir=config_path):
        cfg = compose(config_name=config_name, overrides=[f"task={task_name}"])

    OmegaConf.set_struct(cfg, False)
    cfg.task_name = usr_args["task_name"]
    cfg.task_config = usr_args["task_config"]
    cfg.ckpt_setting = usr_args.get("ckpt_setting", usr_args["task_config"])
    cfg.seed = usr_args["seed"]
    cfg.expert_data_num = usr_args["expert_data_num"]
    cfg.raw_task_name = usr_args["task_name"]
    cfg.policy.use_pc_color = usr_args['use_rgb']
    cfg.n_components = usr_args.get('n_components', 5)  
    cfg.sample_num = usr_args.get('sample_num', 1024)
    cfg.feature_type = usr_args.get('feature_type', 'HeRO')
    cfg.policy.spatial_type = usr_args.get('spatial_type', 'l2')
    cfg.policy.use_spatial_cond = usr_args.get('use_spatial_cond', False)
    cfg.policy.use_pose_query = usr_args.get('use_pose_query', False)
    cfg.wandb_name = usr_args.get('wandb_name', None)
    cfg.use_cleandift_key = usr_args.get('use_cleandift_key', 'us5')
    cfg.ckpt_path = usr_args.get('ckpt_path', None)
    checkpoint_num = usr_args.get('checkpoint_num', 3000)
    

    hero_model = HeRODeploymentPolicy(cfg, checkpoint_num, eval=True)
    hero_model.cfg = cfg
    
    sam_checkpoint = get_sam_checkpoint()
    patch_groundingdino_loader_from_env()
    patch_cleandift_from_env()
    hero_model.dino = DINO(dino_name="dinov2", model_name='vits14').to('cuda')
    hero_model.detect_and_seg = GroundedSAM(sam_checkpoint=sam_checkpoint)
    hero_model.cleandift = CleanDIFT(model_name='sd21', device='cuda')
    
    return hero_model

def eval(TASK_ENV, model, observation, episode_info):
    import os, cv2
    
    if model.tracker is None:
        # Initialize feature extraction components if not provided
        if model.dino is None:
            model.dino = DINO(dino_name="dinov2", model_name='vits14').to('cuda')
        if model.detect_and_seg is None:
            sam_checkpoint = get_sam_checkpoint()
            patch_groundingdino_loader_from_env()
            model.detect_and_seg = GroundedSAM(sam_checkpoint=sam_checkpoint)
        
        # Initialize tracker on first frame
        camera = 'head_camera'
        color = observation['observation'][camera]['rgb'][..., :3]
        depth = observation['observation'][camera]['depth'][...] / 1000
        camera_intrinsic = observation['observation'][camera]['intrinsic_cv']
        cam2world_matrix = observation['observation'][camera]['cam2world_gl']
        
        # Get task info from environment - improved processing based on HeRO dataset script
        info = episode_info['info']
        track_objects = episode_info.get('track_objects', [])
        
        # Extract objects and IDs from track_objects like in HeRO dataset
        objs = []
        object_id = []
        for obj_key in track_objects:
            obj_path = info.get('{' + obj_key + '}')
            if obj_path and isinstance(obj_path, str) and 'base' in obj_path:
                objs.append(obj_path.split('/')[0])
                object_id.append(obj_path.split('/')[1].replace('base', ''))
        
        # Fallback to original method if track_objects is empty or no valid objects found
        if not objs:
            objs = [_.split('/')[0] for _ in info.values() if 'base' in _]
            object_id = [_.split('/')[1].replace('base', '') for _ in info.values() if 'base' in _]
        
        topk = len(objs)
        
        # Generate text prompt - use from episode info or construct from object names
        text_prompt = info.get('prompt', ' '.join([obj.split('_')[1] if '_' in obj else obj for obj in objs]))
        
        # assert observation['pointcloud'].shape[0] % topk == 0, 'error: sample_num % topk != 0'
        
        # load model
        parent_dir = os.path.dirname(os.path.abspath(__file__))
        glb_files_paths, glb_model_data_paths, obj_files_paths, obj_model_data_paths = [], [], [], []
        for i in range(topk):
            glb_file_path = asset_path('objects', str(objs[i]), 'visual', f'base{str(object_id[i])}.glb')
            glb_model_data_path = asset_path('objects', str(objs[i]), f'model_data{str(object_id[i])}.json')
            obj_file_path = asset_path('objects', str(objs[i]), 'obj', f'textured{str(object_id[i])}.obj')
            obj_model_data_path = asset_path('objects', str(objs[i]), 'obj', f'model_data{str(object_id[i])}.json')
            
            glb_files_paths.append(glb_file_path)
            glb_model_data_paths.append(glb_model_data_path)
            obj_files_paths.append(obj_file_path)
            obj_model_data_paths.append(obj_model_data_path)
        
        # Initialize tracker
        tracker = HeROTracker(
            cam2world_matrix, 
            camera_intrinsic,
            n_components=model.cfg.n_components,
            mesh_file_paths=obj_files_paths,
            model_data_paths=obj_model_data_paths,
            topk=topk,
            detect_and_seg=model.detect_and_seg,
            dino=model.dino,
            cleandift=model.cleandift
        )
        
        ckpt_setting = getattr(model.cfg, 'ckpt_setting', model.cfg.task_config)
        pca_dir = os.path.join(
            get_pca_root(),
            f'{model.cfg.raw_task_name}_{ckpt_setting}_{model.cfg.expert_data_num}_{model.cfg.sample_num}_{model.cfg.n_components}_{model.cfg.feature_type}'
        )

        # Load PCA model for DINOv2 features
        pca_path = os.path.join(pca_dir, f'pca_{model.cfg.n_components}.pkl')
        tracker.load_pca(pca_path)
        
        # Load CleanDIFT PCA models
        cleandift_feature_keys = ['us1', 'us2', 'us3', 'us4', 'us5', 'us6', 'us7', 'us8', 'us9', 'us10', 'us2_us5_us8']
        cleandift_pca_paths = []
        for key in cleandift_feature_keys:
            cleandift_pca_path = os.path.join(pca_dir, f'pca_{model.cfg.n_components}_cleandift_{key}.pkl')
            cleandift_pca_paths.append(cleandift_pca_path)
        tracker.load_cleandift_pcas(cleandift_pca_paths, cleandift_feature_keys)
        
        # Get first frame features
        feature_pcd, cleandift_feature = tracker.get_first_frame(
            observation,
            text_prompt,
            camera=camera,
            save_path=None,
            use_cleandift_key=model.cfg.use_cleandift_key,
            sample_num=model.cfg.sample_num,
            feature_type=model.cfg.feature_type,
            additional_obj_file_info=[glb_files_paths, glb_model_data_paths]
        )
        model.tracker = tracker
        poses = model.tracker.get_pose(color, depth)
    else:
        # Get features for current frame
        camera = 'head_camera'
        color = observation['observation'][camera]['rgb'][..., :3]
        depth = observation['observation'][camera]['depth'][...] / 1000
        pointcloud = observation['pointcloud']
        camera_intrinsic = observation['observation'][camera]['intrinsic_cv']
        cam2world_matrix = observation['observation'][camera]['cam2world_gl']
        poses = model.tracker.get_pose(color, depth)
        feature_pcd, cleandift_feature = model.tracker.get_feature_pcd(poses)

        vis_all_obs = True
        if vis_all_obs:
            if not hasattr(TASK_ENV, 'eval_video_vis_all_obs_ffmpeg') or TASK_ENV.eval_video_vis_all_obs_ffmpeg is None:
                ffmpeg = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "rgb24",
                        "-video_size",
                        f"{color.shape[1]*3}x{color.shape[0]}",
                        "-framerate",
                        "10",
                        "-i",
                        "-",
                        "-pix_fmt",
                        "yuv420p",
                        "-vcodec",
                        "libx264",
                        "-crf",
                        "23",
                        f"{TASK_ENV.eval_video_path}/episode{TASK_ENV.test_num}_all_obs.mp4",
                    ],
                    stdin=subprocess.PIPE,
                )
                TASK_ENV._set_eval_video_vis_all_obs_ffmpeg(ffmpeg)

            img_list = []
            import tempfile
            pose_img = color.copy()
            for i, pose in enumerate(poses):
                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmpfile:
                    tmp_path = tmpfile.name
                model.tracker.pose_trackers[i].vis_result(np.ascontiguousarray(pose_img), depth, pose, tmp_path)
                pose_img = cv2.imread(tmp_path)
                os.remove(tmp_path)
            img_list.append(pose_img)
                
            if feature_pcd is not None and len(feature_pcd) > 0:
                cam2world_gl = cam2world_matrix @ np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
                world2cam = np.linalg.inv(cam2world_gl)
                ones = np.ones((feature_pcd.shape[0], 1), dtype=feature_pcd.dtype)
                feature_pcd_homo = np.concatenate([feature_pcd[:, :3], ones], axis=1)  # (N, 4)
                feature_pcd_cam_homo = (world2cam @ feature_pcd_homo.T).T  # (N, 4)
                feature_pcd_cam = feature_pcd_cam_homo[:, :3]  # (N, 3)
                K = camera_intrinsic
                uv = (K @ feature_pcd_cam.T).T
                uv = uv / (uv[:, 2:3] + 1e-8)
                u = uv[:, 0]
                v = uv[:, 1]
                feature_pcd_pixel = np.stack([u, v], axis=1)  # (N, 2)
                feature_pcd_pixel = np.round(feature_pcd_pixel).astype(int)

                h, w = color.shape[:2]
                img_cv = color.copy()
                for pt in feature_pcd_pixel:
                    u, v = pt
                    if 0 <= v < h and 0 <= u < w:
                        cv2.circle(img_cv, (u, v), radius=1, color=(0, 0, 255), thickness=-1)  # 红色点
                img_list.append(img_cv)

            if pointcloud is not None and pointcloud.shape[0] > 0:
                if pointcloud.shape[1] > 3:
                    pointcloud = pointcloud[:, :3]
                cam2world_gl = cam2world_matrix @ np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
                world2cam = np.linalg.inv(cam2world_gl)
                ones = np.ones((pointcloud.shape[0], 1), dtype=pointcloud.dtype)
                pointcloud_homo = np.concatenate([pointcloud, ones], axis=1)  # (N, 4)
                pointcloud_cam_homo = (world2cam @ pointcloud_homo.T).T  # (N, 4)
                pointcloud_cam = pointcloud_cam_homo[:, :3]  # (N, 3)
                K = camera_intrinsic  # (3, 3)
                if pointcloud_cam.shape[0] > 0:
                    uv = (K @ pointcloud_cam.T).T  # (N, 3)
                    uv = uv / (uv[:, 2:3] + 1e-8)
                    u = uv[:, 0]
                    v = uv[:, 1]
                    pointcloud_pixel = np.stack([u, v], axis=1)
                    pointcloud_pixel = np.round(pointcloud_pixel).astype(int)
                    h, w = color.shape[:2]
                    img_cv = color.copy()
                    in_img_mask = (pointcloud_pixel[:, 0] >= 0) & (pointcloud_pixel[:, 0] < w) & \
                                    (pointcloud_pixel[:, 1] >= 0) & (pointcloud_pixel[:, 1] < h)
                    for pt in pointcloud_pixel[in_img_mask]:
                        u, v = pt
                        if 0 <= v < h and 0 <= u < w:
                            cv2.circle(img_cv, (u, v), radius=1, color=(255, 0, 0), thickness=-1)  # BGR: 蓝色
                    img_list.append(img_cv)

            if len(img_list) > 0:
                min_height = min(img.shape[0] for img in img_list)
                img_list_resized = [img[:min_height, :, :] for img in img_list]
                concat_img = cv2.hconcat(img_list_resized)
                TASK_ENV.eval_video_vis_all_obs_ffmpeg.stdin.write(concat_img.tobytes())

    # Encode observation with feature point cloud and cleandift features
    obs = encode_obs(observation, feature_pcd, cleandift_feature, poses)
    if len(model.env_runner.obs) == 0:
        model.update_obs(obs)
    actions = model.get_action()
    
    for i, action in enumerate(actions):
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        
        #Get new features and update observation
        
        camera = 'head_camera'
        color = observation['observation'][camera]['rgb'][..., :3]
        depth = observation['observation'][camera]['depth'][...] / 1000
        poses = model.tracker.get_pose(color, depth)
        feature_pcd, cleandift_feature = model.tracker.get_feature_pcd(poses)
        obs = encode_obs(observation, feature_pcd, cleandift_feature, poses)
        model.update_obs(obs)

def reset_model(model):
    model.tracker = None
    model.env_runner.reset_obs()
