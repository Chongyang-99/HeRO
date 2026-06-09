import os


def patch_groundingdino_loader_from_env():
    config_path = os.environ.get("GROUNDINGDINO_CONFIG")
    checkpoint_path = os.environ.get("GROUNDINGDINO_CHECKPOINT")
    if not config_path and not checkpoint_path:
        return
    if not config_path or not checkpoint_path:
        raise RuntimeError(
            "Set both GROUNDINGDINO_CONFIG and GROUNDINGDINO_CHECKPOINT, or set neither."
        )
    config_path = os.path.abspath(config_path)
    checkpoint_path = os.path.abspath(checkpoint_path)
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"GROUNDINGDINO_CONFIG not found: {config_path}")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"GROUNDINGDINO_CHECKPOINT not found: {checkpoint_path}")

    import torch
    import Detect_and_Seg as detect_and_seg_module

    bert_path = os.environ.get("BERT_BASE_UNCASED_PATH")
    if bert_path:
        bert_path = os.path.abspath(bert_path)
        if not os.path.isdir(bert_path):
            raise FileNotFoundError(f"BERT_BASE_UNCASED_PATH not found: {bert_path}")

    def load_model_local(_repo_id, _filename, _ckpt_config_filename, device="cpu"):
        args = detect_and_seg_module.SLConfig.fromfile(config_path)
        if bert_path:
            args.bert_base_uncased_path = bert_path
        args.device = device
        model = detect_and_seg_module.build_model(args)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(
            detect_and_seg_module.clean_state_dict(checkpoint["model"]),
            strict=False,
        )
        return model.eval()

    detect_and_seg_module.load_model_hf = load_model_local
