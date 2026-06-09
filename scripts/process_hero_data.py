import sys
import warnings
import os
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(current_file_path)

repo_root = os.path.abspath(os.path.join(parent_dir, ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from hero.runtime.hero_paths import add_dependency_paths, get_assets_root, get_sam_checkpoint
from hero.runtime.grounded_sam_utils import patch_groundingdino_loader_from_env
from hero.runtime.cleandift_utils import patch_cleandift_from_env

add_dependency_paths()
from hero.runtime.feature_pca import FeaturePCA
from Detect_and_Seg import *
from dino import DINO
from cleandift import CleanDIFT
from hero.runtime.feature_tracking import HeROTracker
from hero.runtime.virtual_space import HeROVirtualSpace
from Detect_and_Seg import GroundedSAM
import numpy as np
from hero.runtime.vision_utils import *
import pdb
import open3d as o3d
import json
import pickle
from PIL import Image
import torch
import argparse
import sapien.core as sapien
import transforms3d as t3d
import zarr
import shutil
import h5py

def get_masks_from_prompt(detect_and_seg, color, prompt_info, topk):
    """
    根据 prompt 信息获取 masks
    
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
        masks = sort_masks(masks)  # 保持原有的排序逻辑
    elif isinstance(prompt_info, list) and len(prompt_info) == topk:
        # prompt 是数组且长度等于 topk，逐个获取 mask，按顺序保持
        all_masks = []
        for single_prompt in prompt_info:
            single_masks = detect_and_seg.detect_and_seg(color, single_prompt, topk=1)
            all_masks.extend(single_masks)
        masks = torch.stack(all_masks)  # 按照 prompt 顺序，不排序
    else:
        raise ValueError(f"Invalid prompt format. Expected string or list of length {topk}, got {type(prompt_info)} with length {len(prompt_info) if isinstance(prompt_info, list) else 'N/A'}")
    
    return masks

def load_hdf5(dataset_path, decode_images=True):
    """
    加载 HDF5 文件为嵌套字典，支持自动解码图片字节流。

    Args:
        dataset_path: HDF5 文件路径
        decode_images: 是否自动解码图像数据

    Returns:
        dict: HDF5 文件内容的嵌套字典
    """
    def decode_numpy_bytes(numpy_bytes, expected_shape=None):
        try:
            if isinstance(numpy_bytes, np.ndarray):
                if len(numpy_bytes.shape) >= 2 and numpy_bytes.dtype != 'uint8':
                    return numpy_bytes
            if isinstance(numpy_bytes, np.ndarray):
                if numpy_bytes.dtype == 'uint8':
                    byte_data = numpy_bytes.tobytes().rstrip(b'\0')
                else:
                    byte_data = numpy_bytes.tobytes()
            elif isinstance(numpy_bytes, bytes):
                byte_data = numpy_bytes.rstrip(b'\0')
            else:
                return numpy_bytes
            if byte_data.startswith(b'\xff\xd8'):
                try:
                    import cv2
                    nparr = np.frombuffer(byte_data, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if img is not None:
                        return img
                except Exception:
                    pass
            try:
                decoded = np.loads(byte_data)
                if isinstance(decoded, np.ndarray):
                    return decoded
            except:
                pass
            try:
                decoded = np.frombuffer(byte_data, dtype=np.uint8)
                if expected_shape and np.prod(expected_shape) == len(decoded):
                    return decoded.reshape(expected_shape)
                for dtype in [np.float32, np.float64]:
                    try:
                        alt_decoded = np.frombuffer(byte_data, dtype=dtype)
                        if expected_shape and np.prod(expected_shape) == len(alt_decoded):
                            return alt_decoded.reshape(expected_shape)
                    except:
                        continue
                return decoded
            except Exception:
                return numpy_bytes
        except Exception:
            return numpy_bytes

    def _decode_dataset(data, name=None, decode_images=True):
        if not decode_images or not isinstance(data, np.ndarray):
            return data
        if not (name and ('rgb' in name.lower() or 'image' in name.lower() or 'cam' in name.lower())):
            return data
        try:
            if data.dtype == 'uint8' and len(data.shape) == 1:
                decoded_data = decode_numpy_bytes(data)
                if decoded_data is not data:
                    return decoded_data
            elif data.dtype.kind == 'S':
                decoded_images = []
                for img_bytes in data:
                    byte_data = img_bytes.tobytes().rstrip(b'\0')
                    decoded_img = decode_numpy_bytes(byte_data)
                    if decoded_img is not None and isinstance(decoded_img, np.ndarray):
                        decoded_images.append(decoded_img)
                    else:
                        decoded_images.append(img_bytes)
                if decoded_images:
                    return np.array(decoded_images)
            elif data.dtype == object:
                decoded_images = []
                for img_bytes in data:
                    if isinstance(img_bytes, (bytes, np.ndarray)):
                        decoded_img = decode_numpy_bytes(img_bytes)
                        if decoded_img is not img_bytes:
                            decoded_images.append(decoded_img)
                        else:
                            decoded_images.append(img_bytes)
                if decoded_images:
                    return np.array(decoded_images)
            elif data.dtype == 'uint8' and len(data.shape) == 2:
                decoded_images = []
                for i in range(data.shape[0]):
                    decoded_img = decode_numpy_bytes(data[i])
                    if decoded_img is not data[i]:
                        decoded_images.append(decoded_img)
                    else:
                        decoded_images.append(data[i])
                if decoded_images:
                    return np.array(decoded_images)
        except Exception:
            pass
        return data

    def _h5py_to_dict(group, decode_images=True):
        result = {}
        for key, item in group.items():
            if isinstance(item, h5py.Dataset):
                data = item[()]
                decoded_data = _decode_dataset(data, key, decode_images)
                result[key] = decoded_data
            elif isinstance(item, h5py.Group):
                result[key] = _h5py_to_dict(item, decode_images)
        return result

    if not os.path.isfile(dataset_path):
        print(f"Dataset does not exist at \n{dataset_path}\n")
        return {}
    with h5py.File(dataset_path, "r") as root:
        return _h5py_to_dict(root, decode_images)

def validate_raw_dataset(raw_data_root, task_name, task_config, episode_num, camera):
    task_dir = os.path.join(raw_data_root, task_name, task_config)
    scene_info_path = os.path.join(task_dir, 'scene_info.json')
    if not os.path.isfile(scene_info_path):
        raise FileNotFoundError(f'scene_info.json not found: {scene_info_path}')

    with open(scene_info_path, 'r', encoding='utf-8') as file:
        scene_info = json.load(file)

    required_camera_keys = ['rgb', 'depth', 'intrinsic_cv', 'cam2world_gl']
    for episode_idx in range(episode_num):
        episode_key = f'episode_{episode_idx}'
        if episode_key not in scene_info:
            raise KeyError(f'{episode_key} missing in {scene_info_path}')

        episode_path = os.path.join(task_dir, 'data', f'episode{episode_idx}.hdf5')
        if not os.path.isfile(episode_path):
            raise FileNotFoundError(f'episode file not found: {episode_path}')

        with h5py.File(episode_path, 'r') as root:
            if 'observation' not in root or camera not in root['observation']:
                raise KeyError(f'{episode_path} missing observation/{camera}')
            camera_group = root['observation'][camera]
            missing_camera_keys = [key for key in required_camera_keys if key not in camera_group]
            if missing_camera_keys:
                raise KeyError(
                    f'{episode_path} missing observation/{camera}/{missing_camera_keys}. '
                    'HeRO requires RoboTwin data collected with data_type.depth: true.'
                )
            if 'pointcloud' not in root:
                raise KeyError(
                    f'{episode_path} missing pointcloud. '
                    'HeRO requires RoboTwin data collected with data_type.pointcloud: true.'
                )
            if 'joint_action' not in root or 'vector' not in root['joint_action']:
                raise KeyError(f'{episode_path} missing joint_action/vector')

    return scene_info

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('task_name', type=str)
    parser.add_argument('task_config', type=str)
    parser.add_argument('episode_number', type=int)
    parser.add_argument('n_components', type=int)
    parser.add_argument('num_points', type=int)
    parser.add_argument('feature_type', type=str)
    parser.add_argument('pca_ed', type=lambda x: x.lower() == 'true', default=False)
    parser.add_argument('vis_data', type=lambda x: x.lower() == 'true', default=False)
    parser.add_argument(
        '--raw_data_root',
        type=str,
        default=os.environ.get('RAW_DATA_ROOT', os.path.join(parent_dir, '../pose_aware_tasks/data')),
        help='Root directory containing RoboTwin raw task data',
    )
    parser.add_argument(
        '--output_root',
        type=str,
        default=os.environ.get('OUTPUT_ROOT', os.path.join(parent_dir, '../data/zarr_data')),
        help='Directory for generated zarr datasets',
    )
    parser.add_argument(
        '--pca_root',
        type=str,
        default=os.environ.get('PCA_ROOT', os.path.join(parent_dir, '../PCA_Model')),
        help='Directory for PCA models',
    )
    parser.add_argument(
        '--sam_checkpoint',
        type=str,
        default=os.environ.get('SAM_CHECKPOINT', get_sam_checkpoint(required=False)),
        help='SAM checkpoint used by GroundedSAM',
    )
    parser.add_argument(
        '--assets_root',
        type=str,
        default=os.environ.get('ASSETS_ROOT', get_assets_root(required=False)),
        help='RoboTwin assets directory containing objects/',
    )

    args = parser.parse_args()    
    episode_num = args.episode_number
    task_name = args.task_name
    task_config = args.task_config
    n_components = args.n_components
    feature_type = args.feature_type
    sample_num = args.num_points
    pca_ed = args.pca_ed
    vis_data = args.vis_data
    if not args.assets_root:
        raise RuntimeError('assets_root is required. Set ROBOTWIN_ROOT or ASSETS_ROOT.')
    if not args.sam_checkpoint:
        raise RuntimeError('sam_checkpoint is required. Set ROBOTWIN_ROOT or SAM_CHECKPOINT.')
    
    camera = 'head_camera'
    device = "cuda"

    scene_info = validate_raw_dataset(args.raw_data_root, task_name, task_config, episode_num, camera)

    scene = HeROVirtualSpace()
    print('render ok !')

    pcd_crop_bbox = [[-0.6, -0.35, 0.7401],[0.6, 0.35, 2]]
    
    PCA_ed = pca_ed
    print(f'PCA_ed: {PCA_ed}')
    PCA_folder = os.path.join(args.pca_root, f'{task_name}_{task_config}_{episode_num}_{sample_num}_{n_components}_{feature_type}')
    os.makedirs(PCA_folder, exist_ok=True)
    
    PCA_model_path_dinov2 = PCA_folder + f'/pca_{n_components}.pkl'
    cleandift_feature_keys = ['us1', 'us2', 'us3', 'us4', 'us5', 'us6', 'us7', 'us8', 'us9', 'us10', 'us2_us5_us8']
    PCA_model_paths_cleandift = [PCA_folder + f'/pca_{n_components}_cleandift_{key}.pkl' for key in cleandift_feature_keys]

    dino = DINO(dino_name="dinov2", model_name='vits14').to(device)
    patch_cleandift_from_env()
    cleandift = CleanDIFT(model_name='sd21', device=device)
    patch_groundingdino_loader_from_env()
    detect_and_seg = GroundedSAM(sam_checkpoint=args.sam_checkpoint)

    # ================ Get PCA MODEL ================
    if not PCA_ed:
        total_dino_feature = None
        total_cleandift_feature = None
        for episode_idx in range(episode_num):
            print(f'processing PCA: {episode_idx+1} / {episode_num}', end='\r')
            episode_path = os.path.join(args.raw_data_root, task_name, task_config, 'data', f'episode{episode_idx}.hdf5')
            
            data = load_hdf5(episode_path)

            # 使用 track_objects 字段获取需要跟踪的对象
            episode_info = scene_info[f'episode_{episode_idx}']['info']
            track_objects = scene_info[f'episode_{episode_idx}'].get('track_objects', [])
            
            # 根据 track_objects 获取对象信息
            objs = []
            object_id = []
            for obj_key in track_objects:
                obj_path = episode_info.get('{' + obj_key + '}')
                if obj_path and isinstance(obj_path, str) and 'base' in obj_path:
                    objs.append(obj_path.split('/')[0])
                    object_id.append(obj_path.split('/')[1].replace('base', ''))
            
            topk = len(objs)
            text_prompt = episode_info.get('prompt', ' '.join([obj.split('_')[1] if '_' in obj else obj for obj in objs]))
            
            # assert sample_num % topk == 0, 'error: sample_num % topk != 0'

            camera_intrinsic, cam2world_matrix = data['observation'][camera]['intrinsic_cv'][0], data['observation'][camera]['cam2world_gl'][0]
            color = data['observation'][camera]['rgb'][..., :3][0].copy()
            depth = data['observation'][camera]['depth'][...][0].copy() / 1000
            masks = get_masks_from_prompt(detect_and_seg, color, text_prompt, topk)

            # save debug image
            # debug_dir = f"debug/{task_name}_{episode_num}_{sample_num}_{n_components}_{feature_type}"
            # os.makedirs(debug_dir, exist_ok=True)
            # for i, (mask_tensor) in enumerate(masks):
            #     mask = np.array(mask_tensor.squeeze(0).cpu()).astype(np.uint8) * 255
            #     mask_rgb = np.stack([mask]*3, axis=-1)
            #     color_mask_cat = np.concatenate([color, mask_rgb], axis=1)
            #     cat_path = os.path.join(debug_dir, f"episode_{episode_idx}_color_mask_{i}.png")
            #     Image.fromarray(color_mask_cat).save(cat_path)

            # load model
            glb_files_paths, glb_model_data_paths, obj_files_paths, obj_model_data_paths = [], [], [], []
            for i in range(topk):
                glb_file_path = os.path.join(args.assets_root, 'objects', str(objs[i]), 'visual', f'base{str(object_id[i])}.glb')
                glb_model_data_path = os.path.join(args.assets_root, 'objects', str(objs[i]), f'model_data{str(object_id[i])}.json')
                obj_file_path = os.path.join(args.assets_root, 'objects', str(objs[i]), 'obj', f'textured{str(object_id[i])}.obj')
                obj_model_data_path = os.path.join(args.assets_root, 'objects', str(objs[i]), 'obj', f'model_data{str(object_id[i])}.json')
                
                glb_files_paths.append(glb_file_path)
                glb_model_data_paths.append(glb_model_data_path)
                obj_files_paths.append(obj_file_path)
                obj_model_data_paths.append(obj_model_data_path)
            
            tracker = HeROTracker(cam2world_matrix, camera_intrinsic, n_components=n_components, mesh_file_paths=obj_files_paths, model_data_paths=obj_model_data_paths, topk=topk, detect_and_seg=detect_and_seg, dino=dino, cleandift=cleandift) 


            for i in range(masks.shape[0]):
                mask = np.array(masks[i][0].cpu())
                
                try:
                    pose = tracker.pose_trackers[i].get_pose_first_frame(color, depth, mask)
                except Exception:
                    print(f'error: {episode_idx}')
                    continue
                
                real_obj_world_matrix = cam2world_matrix @ np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0,0,0,1]]) @ pose
                real_obj_world_pose = sapien.Pose(real_obj_world_matrix[:3,3], t3d.quaternions.mat2quat(real_obj_world_matrix[:3,:3]))

                glb_file_path = glb_files_paths[i]
                glb_model_data_path = glb_model_data_paths[i]
                scene = HeROVirtualSpace()
                scene.load_actor(glb_file_path, glb_model_data_path, real_obj_world_pose)
                scene.load_camera(real_obj_world_pose.p, real_obj_world_pose.q)
                observation = scene.get_obs()

                camera_key_list = list(observation.keys())
                for j in range(len(camera_key_list)):
                    sub_camera = observation[camera_key_list[j]]
                    obj_color, obj_depth, obj_mask = sub_camera['rgb'], sub_camera['depth'] / 1000, sub_camera['mask']
                    bounding_box_mask = get_bounding_box_mask(obj_mask) # hole image level
                    region_color, _, region_mask = extract_bounding_box_region(obj_color, None, bounding_box_mask, obj_mask) 
                    feature_map, feature_line = get_dino_feature(region_color, transform_size=420, model=dino)
                    cleandift_feature, cleandift_feature_line = cleandift.get_feature_multi(region_color, cleandift_feature_keys)
                    if total_cleandift_feature is None:
                        total_cleandift_feature = {k: cleandift_feature_line[k][region_mask.reshape(-1)] for k in cleandift_feature_line.keys()}
                    else:
                        total_cleandift_feature = {k: torch.cat((total_cleandift_feature[k], cleandift_feature_line[k][region_mask.reshape(-1)]), dim=0) for k in cleandift_feature_line.keys()}
                        
                    if total_dino_feature is None:
                        total_dino_feature = feature_line[region_mask.reshape(-1)]
                    else:
                        total_dino_feature = torch.cat((total_dino_feature, feature_line[region_mask.reshape(-1)]), dim=0)
            
            camera_intrinsic, cam2world_matrix = data['observation'][camera]['intrinsic_cv'][0], data['observation'][camera]['cam2world_gl'][0]

        total_pca = FeaturePCA(n_components=n_components)
        total_pca.fit(total_dino_feature.cpu())
        total_pca.save_pca(PCA_model_path_dinov2)
        
        for i in range(len(cleandift_feature_keys)):
            total_pca = FeaturePCA(n_components=n_components)
            total_pca.fit(total_cleandift_feature[cleandift_feature_keys[i]].cpu())
            total_pca.save_pca(PCA_model_paths_cleandift[i])

    # ================ Process Data ================
    zarr_save_dir = os.path.join(
        args.output_root,
        f'{task_name}_{task_config}_{episode_num}_{sample_num}_{n_components}_{feature_type}.zarr',
    )
    
    point_cloud_arrays, episode_ends_arrays, action_arrays, state_arrays, joint_action_arrays = [], [], [], [], []
    feature_point_cloud_arrays = []
    cleandift_feature_arrays = []
    pose_6d_arrays = []
    pose_valid_mask_arrays = []
    
    total_count = 0
    tracker = None
    
    for episode_idx in range(0, episode_num):
        print(f'getting feature: episode {episode_idx + 1} / {episode_num}')
        
        episode_path = os.path.join(args.raw_data_root, task_name, task_config, 'data', f'episode{episode_idx}.hdf5')
        total_data = load_hdf5(episode_path)
        
        num_frames = total_data['observation'][camera]['rgb'].shape[0]
        episode_point_clouds = []
        episode_feature_point_clouds = []
        episode_cleandift_features = []
        episode_states = []
        episode_actions = []
        episode_poses_6d = []
        episode_pose_valid_masks = []
        
        for idx in range(num_frames):
            color = total_data['observation'][camera]['rgb'][..., :3][idx].copy()
            depth = total_data['observation'][camera]['depth'][...][idx].copy() / 1000
            point_cloud = total_data['pointcloud'][...][idx].copy()
            joint_state = total_data['joint_action']['vector'][idx].copy()
            camera_intrinsic, cam2world_matrix = total_data['observation'][camera]['intrinsic_cv'][idx], total_data['observation'][camera]['cam2world_gl'][idx]
            
            frame_data = {}
            frame_data['observation'] = {}
            frame_data['observation'][camera] = {
                'rgb': color,
                'depth': total_data['observation'][camera]['depth'][...][idx].copy(),  
                'intrinsic_cv': camera_intrinsic,
                'cam2world_gl': cam2world_matrix
            }

            if idx == 0:
                episode_info = scene_info[f'episode_{episode_idx}']['info']
                track_objects = scene_info[f'episode_{episode_idx}'].get('track_objects', [])
                
                objs = []
                object_id = []
                for obj_key in track_objects:
                    obj_path = episode_info.get('{' + obj_key + '}')
                    if obj_path and isinstance(obj_path, str) and 'base' in obj_path:
                        objs.append(obj_path.split('/')[0])
                        object_id.append(obj_path.split('/')[1].replace('base', ''))
                
                topk = len(objs)
                text_prompt = episode_info.get('prompt', ' '.join([obj.split('_')[1] if '_' in obj else obj for obj in objs]))
                
                assert sample_num % topk == 0, 'error: sample_num % topk != 0'
                
                # load model
                glb_files_paths, glb_model_data_paths, obj_files_paths, obj_model_data_paths = [], [], [], []
                for i in range(topk):
                    glb_file_path = os.path.join(args.assets_root, 'objects', str(objs[i]), 'visual', f'base{str(object_id[i])}.glb')
                    glb_model_data_path = os.path.join(args.assets_root, 'objects', str(objs[i]), f'model_data{str(object_id[i])}.json')
                    obj_file_path = os.path.join(args.assets_root, 'objects', str(objs[i]), 'obj', f'textured{str(object_id[i])}.obj')
                    obj_model_data_path = os.path.join(args.assets_root, 'objects', str(objs[i]), 'obj', f'model_data{str(object_id[i])}.json')
                    
                    glb_files_paths.append(glb_file_path)
                    glb_model_data_paths.append(glb_model_data_path)
                    obj_files_paths.append(obj_file_path)
                    obj_model_data_paths.append(obj_model_data_path)
                
                tracker = HeROTracker(cam2world_matrix, camera_intrinsic, n_components=n_components, mesh_file_paths=obj_files_paths, model_data_paths=obj_model_data_paths, topk=topk, detect_and_seg=detect_and_seg, dino=dino, cleandift=cleandift) 
                tracker.load_pca(PCA_model_path_dinov2)
                tracker.load_cleandift_pcas(PCA_model_paths_cleandift, cleandift_feature_keys)
  
                feature_pcd, cleandift_feature = tracker.get_first_frame(frame_data, text_prompt, camera=camera, save_path=None, use_cleandift_key=cleandift_feature_keys, sample_num=sample_num, feature_type=feature_type, additional_obj_file_info=[glb_files_paths, glb_model_data_paths])
                poses = tracker.get_pose(color, depth)
                
            else:
                poses = tracker.get_pose(color, depth)
                feature_pcd, cleandift_feature = tracker.get_feature_pcd(poses)
                
                if vis_data:
                    import imageio
                    import os
                    import matplotlib.pyplot as plt

                    vis_dir = f'vis_obs_data/{task_name}_{task_config}_{episode_num}_{sample_num}_{n_components}_{feature_type}/episode_{episode_idx}'
                    if not os.path.exists(vis_dir):
                        os.makedirs(vis_dir)
                    step = idx

                    img_list = []

                    import tempfile
                    for i, pose in enumerate(poses):
                        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmpfile:
                            tmp_path = tmpfile.name
                        tracker.pose_trackers[i].vis_result(np.ascontiguousarray(color.copy()), depth, pose, tmp_path)
                        img = imageio.imread(tmp_path)
                        img_list.append(img)
                        os.remove(tmp_path)

                    img_list.append(color.copy())

                    depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8) * 255
                    depth_img = depth_norm.astype('uint8')
                    depth_img_rgb = np.stack([depth_img]*3, axis=-1)
                    img_list.append(depth_img_rgb)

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

                    if point_cloud is not None and point_cloud.shape[0] > 0:
                        point_cloud_vis = point_cloud[:, :3]
                        cam2world_gl = cam2world_matrix @ np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
                        world2cam = np.linalg.inv(cam2world_gl)
                        ones = np.ones((point_cloud_vis.shape[0], 1), dtype=point_cloud_vis.dtype)
                        point_cloud_homo = np.concatenate([point_cloud_vis, ones], axis=1)  # (N, 4)
                        point_cloud_cam_homo = (world2cam @ point_cloud_homo.T).T  # (N, 4)
                        point_cloud_cam = point_cloud_cam_homo[:, :3]  # (N, 3)
                        K = camera_intrinsic  # (3, 3)
                        if point_cloud_cam.shape[0] > 0:
                            uv = (K @ point_cloud_cam.T).T  # (N, 3)
                            uv = uv / (uv[:, 2:3] + 1e-8)
                            u = uv[:, 0]
                            v = uv[:, 1]
                            point_cloud_pixel = np.stack([u, v], axis=1)
                            point_cloud_pixel = np.round(point_cloud_pixel).astype(int)
                            h, w = color.shape[:2]
                            img_cv = color.copy()
                            in_img_mask = (point_cloud_pixel[:, 0] >= 0) & (point_cloud_pixel[:, 0] < w) & \
                                            (point_cloud_pixel[:, 1] >= 0) & (point_cloud_pixel[:, 1] < h)
                            for pt in point_cloud_pixel[in_img_mask]:
                                u, v = pt
                                if 0 <= v < h and 0 <= u < w:
                                    cv2.circle(img_cv, (u, v), radius=1, color=(255, 0, 0), thickness=-1)  # BGR: 蓝色
                            img_list.append(img_cv)

                        if len(img_list) > 0:
                            min_height = min(img.shape[0] for img in img_list)
                            img_list_resized = [img[:min_height, :, :] for img in img_list]
                            concat_img = np.concatenate(img_list_resized, axis=1)
                            save_path = os.path.join(vis_dir, f'{step:06d}.png')
                            imageio.imwrite(save_path, concat_img)
                            
                        if idx == num_frames - 1 and vis_dir is not None:
                            import subprocess
                            frame_files = [f for f in os.listdir(vis_dir) if f.endswith('.png')]
                            if frame_files:
                                video_path = os.path.join(vis_dir, f"../episode_{episode_idx}.mp4")
                                input_pattern = os.path.join(vis_dir, "%06d.png")
                                cmd = [
                                    "ffmpeg",
                                    "-y",
                                    "-framerate", "30",
                                    "-i", input_pattern,
                                    "-c:v", "libx264",
                                    "-pix_fmt", "yuv420p",
                                    video_path
                                ]
                                try:
                                    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                                    print(f"已保存视频：{video_path}")
                                    import shutil
                                    shutil.rmtree(vis_dir)
                                except subprocess.CalledProcessError as e:
                                    print(f"ffmpeg 生成视频失败：{e.stderr.decode()}")
                
            if idx != num_frames - 1:  # Not the last frame
                episode_point_clouds.append(point_cloud)
                episode_feature_point_clouds.append(feature_pcd)
                episode_cleandift_features.append(np.concatenate([cleandift_feature[k] for k in cleandift_feature.keys()], axis=1))
                episode_states.append(joint_state)
                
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
                        
                episode_poses_6d.append(np.array(poses_6d))
                episode_pose_valid_masks.append(np.array(valid_mask))
                
            # Store actions (from next frame, excluding first frame)
            if idx != 0:  # Not the first frame
                episode_actions.append(joint_state)
        
        # Add episode data to global arrays
        point_cloud_arrays.extend(episode_point_clouds)
        feature_point_cloud_arrays.extend(episode_feature_point_clouds)
        cleandift_feature_arrays.extend(episode_cleandift_features)
        state_arrays.extend(episode_states)
        joint_action_arrays.extend(episode_actions)
        pose_6d_arrays.extend(episode_poses_6d)
        pose_valid_mask_arrays.extend(episode_pose_valid_masks)
        
        total_count += len(episode_states)
        episode_ends_arrays.append(total_count)

    print()
    print('Converting to zarr format...')
    
    # Create zarr_data directory if it doesn't exist
    zarr_data_dir = os.path.dirname(zarr_save_dir)
    os.makedirs(zarr_data_dir, exist_ok=True)
    
    if os.path.exists(zarr_save_dir):
        shutil.rmtree(zarr_save_dir)
    
    zarr_root = zarr.group(zarr_save_dir)
    zarr_data = zarr_root.create_group('data')
    zarr_meta = zarr_root.create_group('meta')
    
    # Convert to numpy arrays
    episode_ends_arrays = np.array(episode_ends_arrays)
    state_arrays = np.array(state_arrays) 
    point_cloud_arrays = np.array(point_cloud_arrays)
    joint_action_arrays = np.array(joint_action_arrays)
    feature_point_cloud_arrays = np.array(feature_point_cloud_arrays)
    cleandift_feature_arrays = np.array(cleandift_feature_arrays)
    pose_6d_arrays = np.array(pose_6d_arrays)
    pose_valid_mask_arrays = np.array(pose_valid_mask_arrays)

    # Create zarr datasets with compression
    compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    state_chunk_size = (episode_num, state_arrays.shape[1])
    joint_chunk_size = (episode_num, joint_action_arrays.shape[1])
    point_cloud_chunk_size = (episode_num, point_cloud_arrays.shape[1], point_cloud_arrays.shape[2])
    feature_point_cloud_chunk_size = (episode_num, feature_point_cloud_arrays.shape[1], feature_point_cloud_arrays.shape[2])
    cleandift_feature_chunk_size = (episode_num, cleandift_feature_arrays.shape[1], cleandift_feature_arrays.shape[2])
    pose_6d_chunk_size = (episode_num, pose_6d_arrays.shape[1], pose_6d_arrays.shape[2])
    pose_valid_mask_chunk_size = (episode_num, pose_valid_mask_arrays.shape[1])

    zarr_data.create_dataset('point_cloud', data=point_cloud_arrays, chunks=point_cloud_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('feature_point_cloud', data=feature_point_cloud_arrays, chunks=feature_point_cloud_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('cleandift_feature', data=cleandift_feature_arrays, chunks=cleandift_feature_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('state', data=state_arrays, chunks=state_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('action', data=joint_action_arrays, chunks=joint_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('pose_6d', data=pose_6d_arrays, chunks=pose_6d_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('pose_valid_mask', data=pose_valid_mask_arrays, chunks=pose_valid_mask_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_meta.create_dataset('episode_ends', data=episode_ends_arrays, dtype='int64', overwrite=True, compressor=compressor)
    
    print(f'Zarr dataset saved to: {zarr_save_dir}')
    print(f'Total episodes: {len(episode_ends_arrays)}')
    print(f'Total frames: {total_count}')
    print(f'Point cloud shape: {point_cloud_arrays.shape}')
    print(f'Feature point cloud shape: {feature_point_cloud_arrays.shape}')
    print(f'Cleandift feature shape: {cleandift_feature_arrays.shape}')
    print(f'State shape: {state_arrays.shape}')
    print(f'Action shape: {joint_action_arrays.shape}')
    print(f'Pose 6D shape: {pose_6d_arrays.shape}')
    print(f'Pose valid mask shape: {pose_valid_mask_arrays.shape}')
