import torch
import torch.nn as nn

CFG = GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False
}


class MultiHeadAttention(nn.Module):
    """
    Multi head attention module.

    This module receives an input tensor of shape (batch, num_tokens, emb_dim)
    and returns an output tensor of the same shape. The output represents a
    context enriched representation computed by scaled dot product attention
    across multiple heads.

    Parameters:
        - d_in (int): Input embedding dimension.
        - d_out (int): Output embedding dimension for each linear projection layer used to compute query, key and value vectors. Also the input and output dimension of the final output projection layer.
        - context_length (int): Maximum sequence length that the model can attend to. The number of tokens in the input must not exceed this value.
        - dropout (float): Dropout probability applied to attention weights.
        - num_heads (int): Number of parallel attention heads.
        - qkv_bias (bool): If False, the query, key and value projection layers are created without bias terms.

    Input:
        x (torch.Tensor): Tensor of shape (batch, num_tokens, emb_dim).

    Returns:
        torch.Tensor: Tensor of shape (batch, num_tokens, emb_dim) containing
        the attended representation.
    """

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out//num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(
            torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries@keys.transpose(2, 3)

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores/keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights@values).transpose(1, 2)

        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()

        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x-mean)/torch.sqrt(var+self.eps)
        return self.scale*norm_x+self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5*x*(1+torch.tanh(torch.sqrt(torch.tensor(2.0/torch.pi))*(x+0.044715*torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4*cfg["emb_dim"]),
            GELU(),
            nn.Linear(4*cfg["emb_dim"], cfg["emb_dim"])
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    
    """
    The Transformers Block processes a sequece to convert input text into highly enriched context vectors. 
    The flow of data is shown by the diagram below
    =========================================================================
                            INPUT
                              ⇓
                     ==================
                     |  Layer-Norm-1  |
                     ==================
                              ⇓  --------------------------------
                   ========================                     |
                   | Multi-Head-Attention |                     |
                   ========================                     | 
                              ⇓                            (SHORTCUT-1)
                      =================                         |
                      | Dropout Layer |                         |
                      =================                         | 
                              ⇓                                 |
                              +  <-------------------------------
                              ║
                              ⇓ --------------------------------|
                     ==================                         |
                     |  Layer-Norm-2  |                         |
                     ==================                         |
                              ⇓                                 |
                   ========================                     |
                   | Feed-Forward-Network |                 (SHORTCUT-2)
                   ========================                     |
                              ⇓                                 |
                      =================                         |
                      | Dropout Layer |                         |
                      =================                         |
                              ⇓                                 |
                              + <--------------------------------                                
                              ⇓
                            OUTPUT
    =========================================================================                           
    Components:
    1. Layer-Norm-1
    2. Multi-Head-Attention
    3. Dropout Layer
    4. Shortcut Connection (from just before Layer-Norm-1)
    5. Layer-Norm-2
    6. Feed-Forward-Network
    7. Dropout Layer
    8. Shortcut Connection (from just before Layer-Norm-2)
    """
    def __init__(self, cfg, detail=False):
        super().__init__()
        self.attention = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )

        self.ff = FeedForward(cfg=cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

        self.detail = detail

    def forward(self, x):
        shortcut = x
        if self.detail:
            print("NORM1 INPUT Shape:            ", x.shape)
        x = self.norm1(x)
        if self.detail:
            print("NORM1 OUTPUT Shape:           ", x.shape)
        if self.detail:
            print("Attention Layer INPUT Shape:  ", x.shape)
        x = self.attention(x)
        if self.detail:
            print("Attention Layer OUTPUT Shape: ", x.shape)
        if self.detail:
            print("DROPOUT Layer INPUT Shape:    ", x.shape)
        x = self.drop_shortcut(x)
        if self.detail:
            print("DROPOUT Layer OUTPUT Shape:   ", x.shape)

        if self.detail:
            print("SHORTCUT INPUT Shape:         ", x.shape)
        x = x + shortcut
        shortcut = x
        if self.detail:
            print("SHORTCUT OUTPUT Shape:        ", x.shape)

        if self.detail:
            print("NORM INPUT Shape:             ", x.shape)
        x = self.norm2(x)
        if self.detail:
            print("NORM OUTPUT Shape:            ", x.shape)
        if self.detail:
            print("FFN INPUT Shape:              ", x.shape)
        x = self.ff(x)
        if self.detail:
            print("FFN OUTPUT Shape:             ", x.shape)
        if self.detail:
            print("DROPOUT Layer INPUT Shape:    ", x.shape)
        x = self.drop_shortcut(x)
        if self.detail:
            print("DROPOUT Layer OUTPUT Shape:   ", x.shape)

        if self.detail:
            print("SHORTCUT INPUT Shape:         ", x.shape)
        x = x + shortcut
        if self.detail:
            print("SHORTCUT OUTPUT Shape:        ", x.shape)

        return x


torch.manual_seed(123)

x = torch.rand(2, 3, 768)

tblock = TransformerBlock(GPT_CONFIG_124M, detail=input(
    "DETAIL: True/False> ").lower() == "true")

out = tblock(x)

print("Input Shape: ", x.shape)
print("Output Shape: ", out.shape)
