if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)


import os
import hydra
import torch
import dill
from omegaconf import OmegaConf
import pathlib
from hero.train_hero import HeROTrainingWorkspace
import pdb

OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'config'))
)
def main(cfg):
    workspace = HeROTrainingWorkspace(cfg)
    workspace.eval()

class HeRODeploymentPolicy:
    def __init__(self, cfg, checkpoint_num, eval=False) -> None:
        self.policy, self.env_runner = self.get_policy_and_runner(cfg, checkpoint_num, eval)
        self.tracker = None
        self.dino = None
        self.detect_and_seg = None
        self.cleandift = None
        
    def update_obs(self, observation):
        self.env_runner.update_obs(observation)
    
    def get_action(self):
        action = self.env_runner.get_action(self.policy)
        return action    

    def get_policy_and_runner(self, cfg, checkpoint_num, eval=False):
        workspace = HeROTrainingWorkspace(cfg)
        policy, env_runner = workspace.get_policy_and_runner(cfg, checkpoint_num, eval)
        return policy, env_runner

if __name__ == "__main__":
    main()
