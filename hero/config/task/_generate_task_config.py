import os

content_template = """name: {name}

shape_meta: &shape_meta
  # acceptable types: rgb, low_dim
  obs:
    point_cloud:
      shape: [1024, 3]
      type: point_cloud
    agent_pos:
      shape: [14]
      type: low_dim
    feature_point_cloud:
      shape: [1024, null]
      type: point_cloud
  action:
    shape: [14]

env_runner:
  _target_: hero.env_runner.hero_runner.HeRORunner
  max_steps: 300
  n_obs_steps: ${{n_obs_steps}}
  n_action_steps: ${{n_action_steps}}
  task_name: robot

dataset:
  _target_: hero.dataset.hero_dataset.HeRODataset
  zarr_path: data/zarr_data/{name}_${{task_config}}_${{expert_data_num}}_${{sample_num}}_${{n_components}}_${{feature_type}}.zarr
  horizon: ${{horizon}}
  pad_before: ${{eval:'${{n_obs_steps}}-1'}}
  pad_after: ${{eval:'${{n_action_steps}}-1'}}
  seed: 0
  val_ratio: 0.02
  max_train_episodes: null

"""

names = [
    "place_dual_shoes",
    "place_mouse_pad", 
    "place_fan",
    "rotate_qrcode",
    "scan_object",
    "move_stapler_pad"
    "hanging_mug",
    "place_phone_stand",
    "pick_diverse_bottles",
    "place_bread_basket",
    "place_bread_skillet",
    "place_object_scale",
    "place_dual_shoes_g",
    "scan_object_g",
    "hanging_mug_g",
    "place_phone_stand_g",
    "pick_diverse_bottles_g",
    "place_bread_basket_g",
    "place_bread_skillet_g",
    "place_object_scale_g"
]

output_dir = "./"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for orig_name in names:
      name = orig_name
      content = content_template.format(name=name)
      file_path = os.path.join(output_dir, f"{name}.yaml")
      with open(file_path, 'w') as file:
          file.write(content)
      print(f"文件已生成: {file_path}")

print("所有文件已生成完毕。")