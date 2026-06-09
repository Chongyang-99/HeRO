import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from argparse import ArgumentParser

import yaml


HERO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROBOTWIN_TASK_ROOT = os.environ.get("ROBOTWIN_TASK_ROOT", os.path.join(HERO_ROOT, "pose_aware_tasks"))
ROBOTWIN_ROOT = os.environ.get("ROBOTWIN_ROOT")

def _prepend_paths(paths):
    for path in reversed([item for item in paths if item]):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


_prepend_paths(
    [
        ROBOTWIN_TASK_ROOT,
        ROBOTWIN_ROOT,
        os.path.join(ROBOTWIN_ROOT, "script") if ROBOTWIN_ROOT else None,
        os.path.join(ROBOTWIN_ROOT, "description", "utils") if ROBOTWIN_ROOT else None,
    ]
)

from envs import CONFIGS_PATH  # noqa: E402
from envs.utils.create_actor import UnStableError  # noqa: E402
from test_render import Sapien_TEST  # noqa: E402


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    if not hasattr(envs_module, task_name):
        raise SystemExit("No such task")
    return getattr(envs_module, task_name)()


def get_embodiment_config(robot_file):
    with open(os.path.join(robot_file, "config.yml"), "r", encoding="utf-8") as handle:
        return yaml.load(handle.read(), Loader=yaml.FullLoader)


def load_task_config(task_config):
    config_path = os.path.join(ROBOTWIN_TASK_ROOT, "task_config", f"{task_config}.yml")
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.load(handle.read(), Loader=yaml.FullLoader)


def _as_bool(value):
    return str(value).lower() in {"1", "true", "yes", "y", "on"}


def prepare_args(task_name, task_config):
    args = load_task_config(task_config)
    args["task_name"] = task_name
    args["task_config"] = task_config
    if os.environ.get("EPISODE_NUM"):
        args["episode_num"] = int(os.environ["EPISODE_NUM"])
        args["language_num"] = int(os.environ.get("LANGUAGE_NUM", args["episode_num"]))
    if os.environ.get("USE_SEED"):
        args["use_seed"] = _as_bool(os.environ["USE_SEED"])

    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
    with open(embodiment_config_path, "r", encoding="utf-8") as handle:
        embodiment_types = yaml.load(handle.read(), Loader=yaml.FullLoader)

    embodiment_type = args.get("embodiment")

    def get_embodiment_file(name):
        robot_file = embodiment_types[name]["file_path"]
        if robot_file is None:
            raise RuntimeError(f"Missing embodiment file for {name}")
        return robot_file

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
        embodiment_name = str(embodiment_type[0])
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])
    else:
        raise RuntimeError("embodiment items should be 1 or 3")

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])
    args["embodiment_name"] = embodiment_name
    args["save_path"] = os.path.join(ROBOTWIN_TASK_ROOT, "data", task_name, task_config)
    return args, embodiment_name


def print_config(args, embodiment_name):
    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))
    print(
        "\033[94mHead Camera Config:\033[0m "
        + str(args["camera"]["head_camera_type"])
        + f", {args['camera']['collect_head_camera']}"
    )
    print(
        "\033[94mWrist Camera Config:\033[0m "
        + str(args["camera"]["wrist_camera_type"])
        + f", {args['camera']['collect_wrist_camera']}"
    )
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")


def collect_seeds(task_env, args):
    epid, suc_num, fail_num, seed_list = 0, 0, 0, []
    os.makedirs(args["save_path"], exist_ok=True)
    seed_path = os.path.join(args["save_path"], "seed.txt")

    if not args["use_seed"]:
        print("\033[93m" + "[Start Seed and Pre Motion Data Collection]" + "\033[0m")
        args["need_plan"] = True
        if os.path.exists(seed_path):
            with open(seed_path, "r", encoding="utf-8") as handle:
                seed_list = [int(item) for item in handle.read().split()]
            if seed_list:
                suc_num = len(seed_list)
                epid = max(seed_list) + 1

        while suc_num < args["episode_num"]:
            try:
                task_env.setup_demo(now_ep_num=suc_num, seed=epid, **args)
                task_env.play_once()
                if task_env.plan_success and task_env.check_success():
                    print(f"simulate data episode {suc_num} success! (seed = {epid})")
                    seed_list.append(epid)
                    task_env.save_traj_data(suc_num)
                    suc_num += 1
                else:
                    print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                    fail_num += 1
                task_env.close_env()
                if args["render_freq"]:
                    task_env.viewer.close()
            except (UnStableError, Exception) as exc:
                print(" -------------")
                print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                print("Error: ", exc)
                print(traceback.format_exc())
                print(" -------------")
                fail_num += 1
                task_env.close_env()
                if args["render_freq"]:
                    task_env.viewer.close()
                time.sleep(1)
            epid += 1
            with open(seed_path, "w", encoding="utf-8") as handle:
                for seed in seed_list:
                    handle.write(f"{seed} ")
        print(f"\nComplete simulation, failed \033[91m{fail_num}\033[0m times / {epid} tries \n")
    else:
        print("\033[93m" + "Use Saved Seeds List".center(30, "-") + "\033[0m")
        if not os.path.exists(seed_path):
            print(f"Seed file not found at {seed_path}; generating seeds instead.")
            args["use_seed"] = False
            return collect_seeds(task_env, args)
        with open(seed_path, "r", encoding="utf-8") as handle:
            seed_list = [int(item) for item in handle.read().split()]
    return seed_list


def collect_hdf5(task_env, args, seed_list):
    if not args["collect_data"]:
        return

    print("\033[93m" + "[Start Data Collection]" + "\033[0m")
    args["need_plan"] = False
    args["render_freq"] = 0
    args["save_data"] = True

    def exist_hdf5(idx):
        return os.path.exists(os.path.join(args["save_path"], "data", f"episode{idx}.hdf5"))

    st_idx = 0
    while exist_hdf5(st_idx):
        st_idx += 1

    for episode_idx in range(st_idx, args["episode_num"]):
        print(f"\033[34mTask name: {args['task_name']}\033[0m")
        task_env.setup_demo(now_ep_num=episode_idx, seed=seed_list[episode_idx], **args)
        traj_data = task_env.load_tran_data(episode_idx)
        args["left_joint_path"] = traj_data["left_joint_path"]
        args["right_joint_path"] = traj_data["right_joint_path"]
        task_env.set_path_lst(args)

        info_file_path = os.path.join(args["save_path"], "scene_info.json")
        if not os.path.exists(info_file_path):
            with open(info_file_path, "w", encoding="utf-8") as handle:
                json.dump({}, handle, ensure_ascii=False)
        with open(info_file_path, "r", encoding="utf-8") as handle:
            info_db = json.load(handle)

        info_db[f"episode_{episode_idx}"] = task_env.play_once()
        with open(info_file_path, "w", encoding="utf-8") as handle:
            json.dump(info_db, handle, ensure_ascii=False, indent=4)

        task_env.close_env(clear_cache=((episode_idx + 1) % args["clear_cache_freq"] == 0))
        task_env.merge_pkl_to_hdf5_video()
        task_env.remove_data_cache()
        assert task_env.check_success(), "Collect Error"


def generate_instructions(task_name, task_config, language_num):
    command = [
        os.environ.get("PYTHON_BIN", sys.executable),
        os.path.join(ROBOTWIN_TASK_ROOT, "description", "utils", "generate_episode_instructions.py"),
        task_name,
        task_config,
        str(language_num),
    ]
    subprocess.check_call(command)


def main(task_name, task_config):
    task_env = class_decorator(task_name)
    args, embodiment_name = prepare_args(task_name, task_config)
    print_config(args, embodiment_name)
    print(f"Task Name: \033[34m{task_name}\033[0m")
    seed_list = collect_seeds(task_env, args)
    collect_hdf5(task_env, args, seed_list)
    generate_instructions(task_name, task_config, args["language_num"])


if __name__ == "__main__":
    Sapien_TEST()
    parser = ArgumentParser()
    parser.add_argument("task_name", type=str)
    parser.add_argument("task_config", type=str)
    parsed = parser.parse_args()
    main(parsed.task_name, parsed.task_config)
