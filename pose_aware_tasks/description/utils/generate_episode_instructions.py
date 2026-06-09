import json
import os
import random
import re
import sys


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DESCRIPTION_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
TASK_INSTRUCTION_ROOT = os.path.join(DESCRIPTION_ROOT, "task_instruction")
LOCAL_TASK_ROOT = os.path.abspath(os.path.join(DESCRIPTION_ROOT, ".."))
LOCAL_DATA_ROOT = os.path.join(LOCAL_TASK_ROOT, "data")
ROBOTWIN_ROOT = os.environ.get("ROBOTWIN_ROOT")
ROBOTWIN_DESCRIPTION_ROOT = (
    os.path.join(os.path.abspath(ROBOTWIN_ROOT), "description") if ROBOTWIN_ROOT else None
)


def _object_description_path(value):
    rel = value + ".json"
    candidates = [os.path.join(DESCRIPTION_ROOT, "objects_description", rel)]
    if ROBOTWIN_DESCRIPTION_ROOT:
        candidates.append(os.path.join(ROBOTWIN_DESCRIPTION_ROOT, "objects_description", rel))
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def _load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_placeholders(instruction):
    return re.findall(r"{([^}]+)}", instruction)


def filter_instructions(instructions, episode_params):
    filtered = []
    random.shuffle(instructions)
    stripped = {key.strip("{}"): value for key, value in episode_params.items()}
    arm_params = {key for key in stripped if len(key) == 1 and "a" <= key <= "z"}

    for instruction in instructions:
        placeholders = set(extract_placeholders(instruction))
        keys = set(stripped)
        if placeholders == keys:
            filtered.append(instruction)
        elif arm_params and placeholders.union(arm_params) == keys and not arm_params.intersection(placeholders):
            filtered.append(instruction)
    return filtered


def replace_placeholders(instruction, episode_params, split):
    stripped = {key.strip("{}"): value for key, value in episode_params.items()}
    for key, value in stripped.items():
        placeholder = "{" + key + "}"
        if isinstance(value, str) and ("/" in value or "\\" in value):
            json_path = _object_description_path(value)
            if not os.path.exists(json_path):
                raise FileNotFoundError(f"Object description not found: {json_path}")

        json_path = _object_description_path(value) if isinstance(value, str) else ""
        if json_path and os.path.exists(json_path):
            json_data = _load_json(json_path)
            descriptions = json_data.get(split) or json_data.get("seen") or []
            if descriptions:
                value = "the " + random.choice(descriptions)
        elif len(key) == 1 and "a" <= key <= "z":
            value = f"the {value} arm"
        else:
            value = str(value)
        instruction = instruction.replace(placeholder, value)
    return instruction


def load_task_instructions(task_name):
    return _load_json(os.path.join(TASK_INSTRUCTION_ROOT, f"{task_name}.json"))


def load_scene_info(task_name, setting):
    return _load_json(os.path.join(LOCAL_DATA_ROOT, task_name, setting, "scene_info.json"))


def generate_episode_descriptions(task_name, episodes, max_descriptions):
    task_data = load_task_instructions(task_name)
    all_descriptions = []
    for index, episode in enumerate(episodes):
        entry = {"episode_index": index, "seen": [], "unseen": []}
        for split in ("seen", "unseen"):
            instructions = filter_instructions(task_data.get(split, []), episode)
            for instruction in instructions:
                if len(entry[split]) >= max_descriptions:
                    break
                entry[split].append(replace_placeholders(instruction, episode, split))
        all_descriptions.append(entry)
    return all_descriptions


def save_episode_descriptions(task_name, setting, generated_descriptions):
    output_dir = os.path.join(LOCAL_DATA_ROOT, task_name, setting, "instructions")
    os.makedirs(output_dir, exist_ok=True)
    for episode in generated_descriptions:
        output_file = os.path.join(output_dir, f"episode{episode['episode_index']}.json")
        with open(output_file, "w", encoding="utf-8") as handle:
            json.dump(
                {"seen": episode.get("seen", []), "unseen": episode.get("unseen", [])},
                handle,
                ensure_ascii=False,
                indent=2,
            )


def main():
    if len(sys.argv) != 4:
        raise SystemExit("Usage: generate_episode_instructions.py TASK_NAME SETTING MAX_NUM")
    task_name, setting, max_num = sys.argv[1], sys.argv[2], int(sys.argv[3])
    scene_info = load_scene_info(task_name, setting)
    episodes = [scene_info[key].get("info", {}) for key in sorted(scene_info)]
    descriptions = generate_episode_descriptions(task_name, episodes, max_num)
    save_episode_descriptions(task_name, setting, descriptions)


if __name__ == "__main__":
    main()
