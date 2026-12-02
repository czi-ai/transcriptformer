import torch

from transcriptformer.model.model import Transcriptformer
from transcriptformer.tokenizer.vocab import SPECIAL_TOKENS, construct_gene_embeddings


def change_embedding_layer(
    model: Transcriptformer,
    pretrained_embedding_paths: list[str],
    special_tokens: list | None = None,
):
    """
    Change the embedding layer of a model to a new embedding layer.

    Args:
        model (torch.nn.Module): The model to change the embedding layer of.
        pretrained_embedding_paths (list[str]): The paths to the pretrained embedding files.
        special_tokens (Optional[list]): The special tokens to add to the model.


    Returns
    -------
        torch.nn.Module: The model with the new embedding layer.
    """
    if special_tokens is None:
        config_special_tokens = getattr(getattr(model, "data_config", None), "special_tokens", None)
        special_tokens = list(config_special_tokens) if config_special_tokens else SPECIAL_TOKENS

    old_special_tokens = [i for i in special_tokens if i in model.gene_vocab.vocab_dict]

    # Extract the rows of the embedding matrix that correspond to the special tokens
    old_special_token_indices = torch.tensor(
        [model.gene_vocab.vocab_dict[token] for token in old_special_tokens],
        dtype=torch.int64,
    )
    # Move model to the appropriate device - needed if model is not re-loaded from checkpoint
    # Get the device from the model's existing parameters
    device = next(model.parameters()).device
    model = model.to(device)
    old_special_token_embeddings = model.gene_embeddings.embedding(old_special_token_indices.to(device))

    # Read the new embeddings from the files
    gene_vocab, new_embedding_matrix = construct_gene_embeddings(
        pretrained_embedding_paths,
        [token for token in special_tokens if token not in old_special_tokens],
    )

    # Concatenate the old special token embeddings with the new embeddings
    new_embedding_matrix = torch.cat(
        [
            old_special_token_embeddings,
            torch.as_tensor(new_embedding_matrix, dtype=old_special_token_embeddings.dtype, device=device),
        ],
        dim=0,
    )

    # Update the vocab indices of the model
    gene_vocab = {gene: idx + len(old_special_tokens) for gene, idx in gene_vocab.items()}

    # Update the gene_vocab with the special tokens
    gene_vocab.update({token: idx for idx, token in enumerate(old_special_tokens)})

    pad_token = getattr(getattr(model, "data_config", None), "gene_pad_token", "[PAD]")
    new_pad_idx = gene_vocab[pad_token]

    # Create a new embedding layer
    old_weight = model.gene_embeddings.embedding.weight
    new_embedding = torch.nn.Embedding(
        len(gene_vocab),
        new_embedding_matrix.shape[1],
        padding_idx=new_pad_idx,
    )

    # Set device to be the same as the model's embedding layer
    new_embedding = new_embedding.to(device=old_weight.device, dtype=old_weight.dtype)

    # Assign the weights to the new embedding layer, from gene_vocab
    new_embedding.weight.data.copy_(new_embedding_matrix)
    new_embedding.weight.requires_grad = old_weight.requires_grad

    # Replace the old embedding layer with the new one
    model.gene_embeddings.embedding = new_embedding

    # Update the gene_vocab
    model.gene_vocab.vocab_dict = gene_vocab
    model.gene_vocab.vocab_size = len(gene_vocab)
    model.gene_vocab.pad_idx = new_pad_idx
    model.gene_vocab.start_idx = gene_vocab.get("[START]")
    model.gene_vocab.end_idx = gene_vocab.get("[END]")
    model.gene_vocab.cell_idx = gene_vocab.get("[CELL]")
    model.gene_vocab.embedding_matrix = new_embedding_matrix

    return model, gene_vocab
