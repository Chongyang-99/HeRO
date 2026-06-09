import os
import pdb
from hero.runtime.hero_paths import add_dependency_paths, get_sam_checkpoint

add_dependency_paths()

from TrackPose import FoundationPoseTracker
from dino import DINO
from cleandift import CleanDIFT
import numpy as np
from hero.runtime.vision_utils import *
from hero.runtime.pointcloud_transform import TransPCD, TransPCD_Cleandift
from hero.runtime.feature_pca import FeaturePCA
import pdb
from Detect_and_Seg import *
from hero.runtime.virtual_space import HeROVirtualSpace
import sapien.core as sapien
import transforms3d as t3d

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

class HeROTracker:
    def __init__(self, cam2world_matrix, intrinsic_cv, n_components, mesh_file_paths, model_data_paths=None, debug=0, device="cuda", topk=1, detect_and_seg=None, dino=None, cleandift=None): # camera para, dim of feature
        self.topk = topk
        self.mesh_file_paths = mesh_file_paths
        self.model_data_paths = model_data_paths
        assert len(mesh_file_paths) == topk, 'number of mesh file error'
        self.cam2world_gl = cam2world_matrix @ np.array(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]))
        
        if detect_and_seg is None:
            sam_checkpoint_path = get_sam_checkpoint()
            self.detect_and_seg = GroundedSAM(sam_checkpoint=sam_checkpoint_path)
        else:
            self.detect_and_seg = detect_and_seg
        if dino is None:
            self.dino = DINO(dino_name="dinov2", model_name='vits14').to(device)
        else:
            self.dino = dino
        if cleandift is None:
            self.cleandift = CleanDIFT(model_name='sd21', device=device)
        else:
            self.cleandift = cleandift
        self.cleandift_feature_keys = ['us1', 'us2', 'us3', 'us4', 'us5', 'us6', 'us7', 'us8', 'us9', 'us10', 'us2_us5_us8']
            
        debug_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), './data/debug_dir')
        self.feature_pca = FeaturePCA(n_components)
        self.cleandift_pcas = {} 
        self.pose_trackers = []
        self.trans_pcds = []
        for i in range(topk):
            self.pose_trackers.append(FoundationPoseTracker(mesh_file_paths[i], K=np.array(intrinsic_cv, dtype=np.float64), debug_dir=debug_dir, debug=0))
            self.trans_pcds.append(TransPCD_Cleandift(self.cam2world_gl))
    
    def reset(self, cam2world_matrix, intrinsic_cv, n_components, mesh_file_paths, debug=0, device="cuda"):
        assert 1 == 2, "reset function is abandoned"
        self.cam2world_gl = cam2world_matrix @ np.array(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]))
        for i in range(self.topk):
            self.trans_pcds[i] = TransPCD_Cleandift(self.cam2world_gl)
            debug_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), './data/debug_dir')
            self.pose_trackers[i] = FoundationPoseTracker(mesh_file_paths[i], K=np.array(intrinsic_cv, dtype=np.float64), debug_dir=debug_dir, debug=0)
    
    def load_pca(self, file_path): # ok
        assert os.path.isfile(file_path), f"PCA model File missing error: {file_path}"
        print('load pca model from: ', file_path)
        self.feature_pca.load_pca(file_path)
    
    def load_cleandift_pcas(self, pca_model_paths, feature_keys):
        """
        pca_model_paths: list of pca model file paths, one for each cleandift feature key
        feature_keys: list of cleandift feature keys, e.g. ['us1', 'us2', ...]
        """
        for path, key in zip(pca_model_paths, feature_keys):
            pca = FeaturePCA(self.feature_pca.n_components)
            pca.load_pca(path)
            self.cleandift_pcas[key] = pca

    def del_detect_and_seg(self): # ok
        import torch
        del self.detect_and_seg
        torch.cuda.empty_cache()
    
    def get_dino_feature(self, image, transform_size=420): # ok
        return get_dino_feature(image, transform_size=transform_size, model=self.dino) # function.py
    
    def get_first_frame_masks(self, observation, text_prompt, camera='head_camera', topk=1):
        def visualize_mask(mask, save_id=0):
            import matplotlib.pyplot as plt
            import numpy as np
            # Visualize the mask
            plt.imshow(mask, cmap='gray')  # Use 'gray' color map to visualize the mask
            plt.colorbar()  # Add a color bar to indicate the values
            plt.savefig(f'./{save_id}.png')

        camera_intrinsic, cam2world_matrix = observation['observation'][camera]['intrinsic_cv'], observation['observation'][camera]['cam2world_gl']
        color = observation['observation'][camera]['rgb'][..., :3]
        depth = observation['observation'][camera]['depth'][...] / 1000 # !
        masks = get_masks_from_prompt(self.detect_and_seg, color, text_prompt, topk)
        return masks
    
    def get_first_frame(self, observation, text_prompt, camera='head_camera', save_path=None, use_cleandift_key='us5', sample_num=None, feature_type=None, additional_obj_file_info=None): # additional_obj_file_info -> list
        assert feature_type is not None, 'feature_type is not defined'
        # assert sample_num % self.topk == 0, 'sample num error'
        print('Current Feature Type: ', feature_type)

        camera_intrinsic, cam2world_matrix = observation['observation'][camera]['intrinsic_cv'], observation['observation'][camera]['cam2world_gl']
        color = observation['observation'][camera]['rgb'][..., :3]
        depth = observation['observation'][camera]['depth'][...] / 1000 # !
        
        feature_line_pcad_masked, pcd, pcd_rgb = None, None, None
        feature_pcd = None
        feature_pcd_list = []
        cleandift_feature_list = []
        
        masks = self.get_first_frame_masks(observation, text_prompt, camera=camera, topk=self.topk) 
        for i in range(self.topk):
            mask = np.array(masks[i][0].cpu())
            pose = self.pose_trackers[i].get_pose_first_frame(color, depth, mask)

            real_obj_world_matrix = cam2world_matrix @ np.array([[1,0,0,0], [0,-1,0,0], [0,0,-1,0], [0,0,0,1]]) @ pose
            real_obj_world_pose = sapien.Pose(real_obj_world_matrix[:3,3], t3d.quaternions.mat2quat(real_obj_world_matrix[:3,:3]))

            if additional_obj_file_info is None:
                obj_file_path = self.mesh_file_paths[i]
                obj_model_data_path = self.model_data_paths[i]
            else:
                obj_file_path = additional_obj_file_info[0][i]
                obj_model_data_path = additional_obj_file_info[1][i]
                
            scene = HeROVirtualSpace()
            scene.load_actor(obj_file_path, obj_model_data_path, real_obj_world_pose)
            scene.load_camera(real_obj_world_pose.p, real_obj_world_pose.q)
            observation = scene.get_obs()
            
            vis = False
            if vis:
                from tools.vis_obs import vis_obs
                save_path = 'vis_obs'
                vis_obs(observation, save_path)

            camera_key_list = list(observation.keys())
            for j in range(len(camera_key_list)):
                sub_camera = observation[camera_key_list[j]]
                obj_color, obj_depth, obj_mask = sub_camera['rgb'], sub_camera['depth'] / 1000, sub_camera['mask']
                bounding_box_mask = get_bounding_box_mask(obj_mask) # hole image level
                region_color, region_depth, region_mask = extract_bounding_box_region(obj_color, obj_depth, bounding_box_mask, obj_mask) 
                feature_map, feature_line = self.get_dino_feature(region_color) # full
                feature_line_masked = feature_line[region_mask.reshape(-1)]
                
                pcd_tmp_sub_camera, pcd_rgb_tmp_sub_camera = tanslation_point_cloud(obj_depth, obj_color, sub_camera['intrinsic_cv'], sub_camera['cam2world_gl'], mask=obj_mask)
                
                if isinstance(use_cleandift_key, list):
                    cleandift_feature, cleandift_feature_line = self.cleandift.get_feature_multi(region_color, self.cleandift_feature_keys)
                    cleandift_feature_line_masked = {k: v[region_mask.reshape(-1)] for k, v in cleandift_feature_line.items()}
                else:
                    cleandift_feature, cleandift_feature_line = self.cleandift.get_feature_multi(region_color, use_cleandift_key)
                    cleandift_feature_line_masked = cleandift_feature_line[region_mask.reshape(-1)]

                if j == 0:
                    feature_line_pcad_masked = self.pca_transform(feature_line_masked)[:] # without xyz
                    cleandift_feature_line_pcad_masked = {k: self.pca_transform_cleandift(v, k)[:] for k, v in cleandift_feature_line_masked.items()} if isinstance(use_cleandift_key, list) else self.pca_transform_cleandift(cleandift_feature_line_masked, use_cleandift_key)[:]
                    pcd_tmp, pcd_rgb_tmp = pcd_tmp_sub_camera[:], pcd_rgb_tmp_sub_camera[:]
                else:
                    res_feature = self.pca_transform(feature_line_masked)[:]
                    feature_line_pcad_masked = np.concatenate((feature_line_pcad_masked, res_feature), axis=0)
                    cleandift_feature_line_pcad_masked = {k: np.concatenate((cleandift_feature_line_pcad_masked[k], self.pca_transform_cleandift(v, k)[:]), axis=0) for k, v in cleandift_feature_line_masked.items()} if isinstance(use_cleandift_key, list) else np.concatenate((cleandift_feature_line_pcad_masked, self.pca_transform_cleandift(cleandift_feature_line_masked, use_cleandift_key)[:]), axis=0)
                    pcd_tmp = np.concatenate((pcd_tmp, pcd_tmp_sub_camera[:]), axis=0)
                    pcd_rgb_tmp = np.concatenate((pcd_rgb_tmp, pcd_rgb_tmp_sub_camera[:]), axis=0)
                
                if save_path is not None:
                    if not os.path.exists(save_path):
                        os.makedirs(save_path)
                    feature_line_pcad = self.pca_transform(feature_line)
                    feature_line_pcad_rgb = feature_to_rgb(feature_line_pcad[:, :3], feature_map.shape[0], feature_map.shape[1])
                    cleandift_feature_line_pcad = {k: feature_to_rgb(self.pca_transform_cleandift(v, k)[:, :3], cleandift_feature[k].shape[0], cleandift_feature[k].shape[1]) for k, v in cleandift_feature_line.items()} if isinstance(use_cleandift_key, list) else feature_to_rgb(self.pca_transform_cleandift(cleandift_feature_line_masked, use_cleandift_key)[:, :3], cleandift_feature[use_cleandift_key].shape[0], cleandift_feature[use_cleandift_key].shape[1])
                    max_val = np.max(region_depth[region_mask])
                    min_val = np.min(region_depth[region_mask])
                    normalized_depth = (region_depth - min_val) / (max_val - min_val) * 255
                    normalized_depth = normalized_depth.astype(np.uint8)
                    # Convert to 3-channel image for save_image function
                    normalized_depth_rgb = np.stack([normalized_depth, normalized_depth, normalized_depth], axis=-1)
                    save_image(normalized_depth_rgb, save_path+f'/_normal_depth_{i}_{j}.png', mask=region_mask, mask_color=255)

                    mask_image = Image.fromarray(region_mask)

                    mask_image.save(save_path+f'/_mask_{i}_{j}.png')

                    save_image(region_color, save_path+f'/_seg_with_mask_{i}_{j}.png', mask=region_mask, mask_color=255)
                    save_image(np.array(feature_line_pcad_rgb*255, dtype=np.uint8), save_path+f'/_pcad_{i}_{j}.png', mask=region_mask, mask_color=255)
                    
                    if isinstance(use_cleandift_key, list):
                        for k, v in cleandift_feature_line_pcad.items():
                            save_image(np.array(v*255, dtype=np.uint8), save_path+f'/_cleandift_pcad_{i}_{j}_{k}.png', mask=region_mask, mask_color=255)
                    else:
                        save_image(np.array(cleandift_feature_line_pcad*255, dtype=np.uint8), save_path+f'/_cleandift_pcad_{i}_{j}.png', mask=region_mask, mask_color=255)
                    
                    # Combined feature visualization (50% cleandift + 50% dinov2)
                    if isinstance(use_cleandift_key, list):
                        # For multiple cleandift features, combine each with dinov2
                        for k, v in cleandift_feature_line_pcad.items():
                            combined_feature = 0.2 * feature_line_pcad_rgb + 0.8 * v
                            save_image(np.array(combined_feature*255, dtype=np.uint8), save_path+f'/_combined_{k}_dino_pcad_{i}_{j}.png', mask=region_mask, mask_color=255)
                    else:
                        # For single cleandift feature, combine with dinov2
                        combined_feature = 0.2 * feature_line_pcad_rgb + 0.8 * cleandift_feature_line_pcad
                        save_image(np.array(combined_feature*255, dtype=np.uint8), save_path+f'/_combined_{use_cleandift_key}_dino_pcad_{i}_{j}.png', mask=region_mask, mask_color=255)
                    
                    save_image(color, save_path+f'/_raw_scene.png')
            
            _, indices = fps(pcd_tmp, num_points=sample_num // self.topk, use_cuda=True)
            indices = indices[0].cpu()
            sub_feature_pcd = np.concatenate((pcd_tmp[indices], feature_line_pcad_masked[indices]), axis=1)
            sub_cleandift_feature_pcd = {k: v[indices] for k, v in cleandift_feature_line_pcad_masked.items()} if isinstance(use_cleandift_key, list) else cleandift_feature_line_pcad_masked[indices]
            feature_pcd_list.append(sub_feature_pcd)
            cleandift_feature_list.append(sub_cleandift_feature_pcd)

            self.trans_pcds[i].set_first_frame(feature_pcd_list[i], sub_cleandift_feature_pcd, pose) # set first frame pose

        for i in range(self.topk):
            if i == 0:
                feature_pcd = feature_pcd_list[i]
                cleandift_feature = cleandift_feature_list[i]
            else:
                feature_pcd = np.concatenate((feature_pcd, feature_pcd_list[i]), axis=0)
                cleandift_feature = {k: np.concatenate((cleandift_feature[k], cleandift_feature_list[i][k]), axis=0) for k in cleandift_feature.keys()} if isinstance(use_cleandift_key, list) else np.concatenate((cleandift_feature, cleandift_feature_list[i]), axis=0)
        
        if feature_pcd.shape[-2] < sample_num:
            repeat_times = sample_num // feature_pcd.shape[-2]
            remain = sample_num % feature_pcd.shape[-2]
            feature_pcd = np.concatenate([np.repeat(feature_pcd, repeat_times, axis=-2), feature_pcd[:remain]], axis=-2)
            cleandift_feature = {k: np.concatenate([np.repeat(cleandift_feature[k], repeat_times, axis=-2), cleandift_feature[k][:remain]], axis=-2) for k in cleandift_feature.keys()} if isinstance(use_cleandift_key, list) else np.concatenate([np.repeat(cleandift_feature, repeat_times, axis=-2), cleandift_feature[:remain]], axis=-2)

        return feature_pcd, cleandift_feature

    def get_pose(self, color, depth):
        poses = []
        for i in range(self.topk):
            poses.append(self.pose_trackers[i].get_pose(color, depth))
        return poses
    
    def get_feature_pcd(self, poses):
        feature_pcd = None
        cleandift_feature = None
        for i in range(self.topk):
            assert self.trans_pcds[i].first_set == True, 'First Frame is not set'
            if i == 0:
                feature_pcd = self.trans_pcds[i].trans_pcd(poses[i])
                cleandift_feature = self.trans_pcds[i].get_cleandift_feature()
            else:
                feature_pcd = np.concatenate((feature_pcd, self.trans_pcds[i].trans_pcd(poses[i])), axis=0)
                cleandift_feature = {k: np.concatenate((cleandift_feature[k], self.trans_pcds[i].get_cleandift_feature()[k]), axis=0) for k in cleandift_feature.keys()} if isinstance(cleandift_feature, dict) else np.concatenate((cleandift_feature, self.trans_pcds[i].get_cleandift_feature()), axis=0)
        return feature_pcd, cleandift_feature

    def track_pose(self):
        pass

    def pca_fit(self, features):
        self.feature_pca.fit(features)

    def pca_transform(self, features):
        return self.feature_pca.transform(features.cpu())
    
    def pca_transform_cleandift(self, features, key):
        return self.cleandift_pcas[key].transform(features.cpu())
