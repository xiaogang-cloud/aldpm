import os

import torch


def load_checkpoint(path, encoder, actor, critic, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    enc_missing, enc_unexpected = encoder.load_state_dict(checkpoint["encoder_state_dict"], strict=False)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    critic.load_state_dict(checkpoint["critic_state_dict"])
    if enc_missing:
        print(f"[checkpoint] encoder 新层随机初始化: {enc_missing}")
    if enc_unexpected:
        print(f"[checkpoint] encoder 旧层已移除: {enc_unexpected}")
    return checkpoint


def save_checkpoint(path, encoder, actor, critic, optimizer, normalizer, args, global_step):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "global_step": global_step,
            "encoder_state_dict": encoder.state_dict(),
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "normalizer": normalizer.state_dict(),
            "args": vars(args),
        },
        path,
    )
