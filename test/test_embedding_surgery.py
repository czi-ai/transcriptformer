"""Regression tests for change_embedding_layer special-token synchronization."""

from pathlib import Path

import numpy as np
import pytest
import torch

from transcriptformer.data.dataclasses import BatchData, DataConfig, InferenceConfig, LossConfig, ModelConfig
from transcriptformer.model.embedding_surgery import change_embedding_layer
from transcriptformer.model.model import Transcriptformer
from transcriptformer.tokenizer.vocab import SPECIAL_TOKENS, construct_gene_embeddings
from transcriptformer.utils.utils import save_as_hdf5

CHECKPOINT_SPECIAL_TOKENS = ["unknown", "[PAD]", "[START]", "[END]", "[RD]", "[CELL]", "[MASK]"]


def _build_toy_model(tmp_path: Path):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    gene_names = [f"ENSG{i:011d}" for i in range(16)]
    emb_dim = 32
    gene_emb_dict = {g: rng.standard_normal(emb_dim).astype(np.float32) for g in gene_names}
    h5_path = tmp_path / "species_gene.h5"
    save_as_hdf5(gene_emb_dict, str(h5_path))

    gene_vocab, emb_matrix = construct_gene_embeddings([str(h5_path)], CHECKPOINT_SPECIAL_TOKENS, random_seed=42)
    aux_vocab = {"assay": {"unknown": 0, "10x 3' v3": 1}}

    data_cfg = DataConfig(
        aux_vocab_path="",
        pin_memory=False,
        aux_cols=["assay"],
        gene_col_name="ensembl_id",
        clip_counts=30,
        filter_to_vocabs=True,
        filter_outliers=0.0,
        pad_zeros=True,
        normalize_to_scale=0,
        n_data_workers=0,
        sort_genes=False,
        randomize_genes=False,
        min_expressed_genes=0,
        gene_pad_token="[PAD]",
        aux_pad_token="unknown",
        special_tokens=CHECKPOINT_SPECIAL_TOKENS,
    )
    model_cfg = ModelConfig(
        log_counts_eps=1e-6,
        num_heads=2,
        num_layers=2,
        model_dim=32,
        embed_dim=32,
        dropout=0.0,
        activation="gelu",
        attn_bias=False,
        fw_bias=False,
        mu_link_fn="softmax",
        softcap=10,
        seq_len=15,
        aux_len=1,
        block_len=8,
        gene_head_hidden_dim=16,
        compile_block_mask=False,
    )
    loss_cfg = LossConfig(gene_id_loss_weight=1.0)
    inf_cfg = InferenceConfig(
        output_keys=["embeddings"],
        batch_size=2,
        obs_keys=[],
        data_files=None,
        load_checkpoint=None,
        output_path=None,
        emb_type="cell",
    )

    model = Transcriptformer(
        data_config=data_cfg,
        model_config=model_cfg,
        loss_config=loss_cfg,
        inference_config=inf_cfg,
        gene_vocab_dict=gene_vocab,
        aux_vocab_dict=aux_vocab,
        emb_matrix=torch.tensor(emb_matrix),
    )
    model.eval()
    return model, gene_vocab, gene_names, str(h5_path)


def _make_padded_batch(gene_vocab: dict, gene_names: list[str], seq_len: int = 15) -> BatchData:
    pad_id = gene_vocab["[PAD]"]
    tokens = torch.full((2, seq_len), pad_id, dtype=torch.long)
    counts = torch.zeros((2, seq_len), dtype=torch.float32)
    for row_idx, n_expressed in enumerate([5, 8]):
        for col_idx in range(n_expressed):
            tokens[row_idx, col_idx] = gene_vocab[gene_names[col_idx]]
            counts[row_idx, col_idx] = float(col_idx + 1)
    aux = torch.ones((2, 1), dtype=torch.long)
    return BatchData(gene_counts=counts, gene_token_indices=tokens, aux_token_indices=aux)


@pytest.mark.parametrize("special_tokens_arg", [None, SPECIAL_TOKENS])
def test_change_embedding_layer_syncs_special_tokens_and_preserves_padded_embeddings(
    tmp_path: Path,
    special_tokens_arg: list[str] | None,
):
    model, orig_vocab, gene_names, h5_path = _build_toy_model(tmp_path)

    with torch.no_grad():
        emb_before = model.forward(_make_padded_batch(orig_vocab, gene_names), embed=True)["embeddings"]

    model, new_vocab = change_embedding_layer(model, [h5_path], special_tokens=special_tokens_arg)

    assert model.gene_vocab.vocab_size == len(new_vocab)
    assert model.gene_vocab.pad_idx == new_vocab["[PAD]"]
    assert model.gene_vocab.start_idx == new_vocab["[START]"]
    assert model.gene_vocab.end_idx == new_vocab["[END]"]
    assert model.gene_vocab.cell_idx == new_vocab["[CELL]"]
    assert model.gene_embeddings.embedding.padding_idx == new_vocab["[PAD]"]
    assert model.gene_embeddings.embedding.weight.requires_grad is False

    if special_tokens_arg is None:
        assert [new_vocab[t] for t in CHECKPOINT_SPECIAL_TOKENS] == list(range(len(CHECKPOINT_SPECIAL_TOKENS)))

    with torch.no_grad():
        emb_after = model.forward(_make_padded_batch(new_vocab, gene_names), embed=True)["embeddings"]

    assert torch.allclose(emb_before, emb_after, atol=1e-5)
