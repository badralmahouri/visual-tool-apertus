"""Cold-start SFT launcher with an image-token embedding-row freeze (Layer 5 "train").

verl's `verl.trainer.sft_trainer` builds the Apertus model, FSDP2-shards it, and trains — with no
way to protect specific embedding rows. This thin wrapper runs the EXACT same training but, right
after the engine builds + shards the model, installs a gradient hook that zeros the gradient on the
image-token embedding rows (ids 131272-262343) every step, so those rows cannot drift.

Why (see docs/coldstart_sft_methodology.md): Apertus has no ViT; images are discrete IBQ tokens whose
ONLY learnable visual representation is these embedding rows. Output-side loss-masking (CoFSFTDataset,
the Stage-7 fix) stops the model being trained to PREDICT image codes; this input-side freeze stops the
rows drifting as inputs to the trained text positions. Together they are the Apertus analog of ReVPT
freezing the ViT. tie_word_embeddings=False, so the LM head stays free to learn tool-call emission.

Launch (drop-in for `-m verl.trainer.sft_trainer`):
    torchrun ... -m data_prep.train_coldstart_sft --config-path=<repo>/configs --config-name=coldstart_sft
"""

import os
import sys

import hydra
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from verl.trainer.sft_trainer import SFTTrainer
from verl.utils.distributed import destroy_global_process_group

# IBQ image-token embedding rows in the Apertus img-SFT vocab (inclusive).
IMAGE_TOKEN_LO, IMAGE_TOKEN_HI = 131272, 262343


class FrozenImageEmbedSFTTrainer(SFTTrainer):
    """SFTTrainer that freezes the image-token embedding rows after the engine is built."""

    def _init_engine(self):
        super()._init_engine()  # builds + FSDP2-shards the model and the optimizer
        self._freeze_image_embedding_rows()

    def _freeze_image_embedding_rows(self):
        module = self.engine.module
        try:
            emb = module.get_input_embeddings().weight
        except Exception:
            emb = module.model.embed_tokens.weight

        vocab = emb.shape[0]
        assert IMAGE_TOKEN_HI < vocab, f"image row {IMAGE_TOKEN_HI} >= vocab {vocab}"

        # Row mask: 0 on image-token rows, 1 elsewhere. Multiply the grad each step -> rows never move.
        mask = torch.ones((vocab, 1), dtype=emb.dtype, device=emb.device)
        mask[IMAGE_TOKEN_LO:IMAGE_TOKEN_HI + 1] = 0
        n_frozen_rows = int((mask == 0).sum().item())
        assert n_frozen_rows == IMAGE_TOKEN_HI - IMAGE_TOKEN_LO + 1

        # Under FSDP2 the param is a DTensor; shard the mask identically so grad.mul_ is shard-local.
        if hasattr(emb, "device_mesh") and hasattr(emb, "placements"):
            from torch.distributed.tensor import distribute_tensor
            mask = distribute_tensor(mask, emb.device_mesh, emb.placements)

        def _zero_image_rows(p):
            if p.grad is not None:
                p.grad.mul_(mask)

        emb.register_post_accumulate_grad_hook(_zero_image_rows)
        self._frozen_embed = emb  # handle for any external verification

        if self.rank == 0:
            print(f"[freeze] image-embed-row grad mask installed on weight {tuple(emb.shape)}; "
                  f"froze {n_frozen_rows} rows [{IMAGE_TOKEN_LO},{IMAGE_TOKEN_HI}] "
                  f"(tie_word_embeddings={self.model_config.hf_config.tie_word_embeddings})", flush=True)


@hydra.main(config_path="../configs", config_name="coldstart_sft", version_base=None)
def main(config):
    from verl.utils.distributed import initialize_global_process_group

    initialize_global_process_group()
    trainer = FrozenImageEmbedSFTTrainer(config=config)
    trainer.fit()
    destroy_global_process_group()


if __name__ == "__main__":
    main()
