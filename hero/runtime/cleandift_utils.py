import os


def _build_sd21_vae(diffusers_module):
    return diffusers_module.AutoencoderKL(
        act_fn="silu",
        block_out_channels=(128, 256, 512, 512),
        down_block_types=(
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
        ),
        up_block_types=(
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
        ),
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        layers_per_block=2,
        norm_num_groups=32,
        sample_size=768,
        scaling_factor=0.18215,
    )


def _finalize_vae(module):
    module.eval()
    if hasattr(module, "compile"):
        module.compile()
    module.requires_grad_(False)


def _patch_autoencoder(ckpt_path, vae_path, sd_repo):
    if not (ckpt_path or vae_path or sd_repo):
        return

    import diffusers
    import src.ae as ae_module

    if getattr(ae_module.AutoencoderKL, "_hero_repo_patch", False):
        return

    original_init = ae_module.AutoencoderKL.__init__

    def patched_init(self, scale=0.18215, shift=0.0, repo="stabilityai/stable-diffusion-2-1"):
        ae_module.nn.Module.__init__(self)
        self.scale = scale
        self.shift = shift

        if vae_path and os.path.isdir(vae_path) and os.path.isfile(os.path.join(vae_path, "config.json")):
            self.ae = diffusers.AutoencoderKL.from_pretrained(vae_path)
        elif ckpt_path:
            self.ae = _build_sd21_vae(diffusers)
        else:
            target_repo = sd_repo or repo
            return original_init(self, scale=scale, shift=shift, repo=target_repo)

        _finalize_vae(self.ae)
        return None

    ae_module.AutoencoderKL.__init__ = patched_init
    ae_module.AutoencoderKL._hero_repo_patch = True


def _patch_cleandift_checkpoint(ckpt_path):
    if not ckpt_path:
        return

    ckpt_path = os.path.abspath(ckpt_path)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"CLEANDIFT_CHECKPOINT not found: {ckpt_path}")

    import cleandift as cleandift_module

    if getattr(cleandift_module, "_hero_ckpt_patch", False):
        return

    original_hf_hub_download = cleandift_module.hf_hub_download

    def patched_hf_hub_download(repo_id, filename, *args, **kwargs):
        if repo_id == "CompVis/cleandift" and filename == os.path.basename(ckpt_path):
            return ckpt_path
        return original_hf_hub_download(repo_id, filename, *args, **kwargs)

    cleandift_module.hf_hub_download = patched_hf_hub_download
    cleandift_module._hero_ckpt_patch = True


def _patch_stable_feature_aligner(ckpt_path, sd_repo):
    if not ckpt_path or sd_repo:
        return

    import torch
    import src.sd_feature_extraction as sfe_module

    if getattr(sfe_module.StableFeatureAligner, "_hero_offline_patch", False):
        return

    def patched_init(
        self,
        ae,
        mapping,
        adapter_layer_class,
        feature_dims,
        feature_extractor_cls,
        sd_version,
        adapter_layer_params={},
        use_text_condition=False,
        t_min=1,
        t_max=999,
        t_max_model=999,
        num_t_stratification_bins=3,
        alignment_loss="cossim",
        train_unet=True,
        train_adapter=True,
        t_init=261,
        learn_timestep=False,
        val_dataset=None,
        val_t=261,
        val_feature_key="us6",
        val_chunk_size=10,
        use_adapters=True,
    ):
        super(sfe_module.StableFeatureAligner, self).__init__()
        self.ae = ae
        self.sd_version = sd_version
        self.val_t = val_t
        self.val_feature_key = val_feature_key
        self.val_dataset = val_dataset
        self.val_chunk_size = val_chunk_size
        self.use_adapters = use_adapters

        if sd_version == "sd15":
            self.repo = "stable-diffusion-v1-5/stable-diffusion-v1-5"
        elif sd_version == "sd21":
            self.repo = "stabilityai/stable-diffusion-2-1"
        else:
            raise ValueError(f"Invalid SD version: {sd_version}")

        self.mapping = None
        if use_adapters:
            self.time_emb = sfe_module.FourierFeatures(1, mapping.width)
            self.time_in_proj = sfe_module.Linear(mapping.width, mapping.width, bias=False)
            self.mapping = sfe_module.MappingNetwork(
                mapping.depth,
                mapping.width,
                mapping.d_ff,
                dropout=mapping.dropout,
            )
            self.mapping.compile()

            self.adapters = sfe_module.nn.ModuleDict()
            for key, dim in feature_dims.items():
                self.adapters[key] = sfe_module.locate(adapter_layer_class)(dim=dim, **adapter_layer_params)
                self.adapters[key].requires_grad_(train_adapter)

        self.unet_feature_extractor_base = sfe_module.locate(feature_extractor_cls)().cuda()
        self.unet_feature_extractor_base.eval()
        self.unet_feature_extractor_base.requires_grad_(False)
        self.unet_feature_extractor_base.compile()

        self.unet_feature_extractor_cleandift = sfe_module.locate(feature_extractor_cls)().cuda()
        if train_unet or learn_timestep:
            self.unet_feature_extractor_cleandift.train()
        else:
            self.unet_feature_extractor_cleandift.eval()
        self.unet_feature_extractor_cleandift.requires_grad_(train_unet)
        self.unet_feature_extractor_cleandift.compile()

        self.use_text_condition = use_text_condition
        self.pipe = _OfflinePromptPipeline()
        if not self.use_text_condition:
            self._empty_prompt_embeds = torch.zeros((1, 77, 1024), dtype=torch.bfloat16)

        self.t_min = t_min
        self.t_max = t_max
        self.t_max_model = t_max_model
        self.num_t_stratification_bins = num_t_stratification_bins
        self.alignment_loss = alignment_loss
        self.timestep = sfe_module.nn.Parameter(
            torch.tensor(float(t_init), requires_grad=learn_timestep),
            requires_grad=learn_timestep,
        )

    sfe_module.StableFeatureAligner.__init__ = patched_init
    sfe_module.StableFeatureAligner._hero_offline_patch = True


class _OfflinePromptPipeline:
    def __init__(self):
        self.empty_prompt_embeds = None
        self.scheduler = _OfflineScheduler()

    def encode_prompt(self, prompt, device, num_images_per_prompt=1, do_classifier_free_guidance=False):
        import torch

        batch_size = len(prompt) * num_images_per_prompt
        prompt_embeds = torch.zeros((batch_size, 77, 1024), device=device, dtype=torch.bfloat16)
        self.empty_prompt_embeds = prompt_embeds
        return prompt_embeds, None


class _OfflineScheduler:
    def add_noise(self, *args, **kwargs):
        raise RuntimeError(
            "Offline CleanDIFT mode only supports HeRO feature extraction. "
            "Set STABLE_DIFFUSION_REPO to a local Stable Diffusion 2.1 repository for base-model features."
        )


def patch_cleandift_from_env():
    vae_path = os.environ.get("STABLE_DIFFUSION_VAE_PATH")
    sd_repo = os.environ.get("STABLE_DIFFUSION_REPO") or os.environ.get("CLEANDIFT_SD_REPO")
    ckpt_path = os.environ.get("CLEANDIFT_CHECKPOINT")

    if vae_path and os.path.exists(vae_path):
        vae_path = os.path.abspath(vae_path)
    if sd_repo and os.path.exists(sd_repo):
        sd_repo = os.path.abspath(sd_repo)
    if ckpt_path:
        ckpt_path = os.path.abspath(ckpt_path)

    _patch_autoencoder(ckpt_path, vae_path, sd_repo)
    _patch_stable_feature_aligner(ckpt_path, sd_repo)
    _patch_cleandift_checkpoint(ckpt_path)
