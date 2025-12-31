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
    def __init__(self, cfg):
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

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.attention(x)
        x = self.drop_shortcut(x)

        x = x + shortcut
        shortcut = x

        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)

        x = x + shortcut
        
        return x
    

class GPTModel(nn.Module):
    def __init__(self, CFG):
        super().__init__()
        
        self.tok_emb = nn.Embedding(CFG["vocab_size"], CFG["emb_dim"])
        self.pos_emb = nn.Embedding(CFG["context_length"], CFG["emb_dim"])
        self.drop_emb = nn.Dropout(CFG["drop_rate"])
        
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(CFG) for _ in range(CFG["n_layers"])]
        )
        
        self.final_norm = LayerNorm(CFG["emb_dim"])
        self.out_head = nn.Linear(CFG["emb_dim"], CFG["vocab_size"], bias=False)
        
    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds #FINAL INPUT TO BE PASSED TO THE PROCESSING BLOCK
        
        x = self.drop_emb(x)
        
        x= self.trf_blocks(x) #( LAYER-NORMS, MULTI-HEAD-ATTENTION, DROPOUT, SHORTCUT-CONNECTIONS FEED-FORWARD ) x n_layers
        
        x = self.final_norm(x)
        logits = self.out_head(x) #no_of_toks x vocab_size (Returns next word probability matrix over entire )
        
        return logits        
    

def generate_text_simple(model, idx, max_new_tokens, context_size):
    #idx -> input with shape (batch, n_tokens)
    
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:] #Truncation as per the context size (Taking last n elements where n is the context-size)
        
        with torch.no_grad():
            logits = model(idx_cond) #returns vector of size; (batch) x (num_tokens/context-size) x (vocab_size)
            
        logits = logits[:, -1, :] #extract last row (logit-vector of last token in context)
        #Here the tensor size is (batch) x 1 x (vocab_size)
        
        probs = torch.softmax(logits, dim=-1) #converted logits to probability
        
        idx_next = torch.argmax(probs, dim=-1, keepdim=True) #Extracting token corresponding to maximum probability for each sequence(batch)
        
        idx = torch.cat((idx, idx_next), dim=1)
            
    return idx
        
        
        
if __name__=='__main__':
    
    import tiktoken

    # ============================================================
    #                  INITIAL SETUP & TOKENIZATION
    # ============================================================

    tokenizer = tiktoken.get_encoding("gpt2")

    txt1 = "Every effort moves you"
    txt2 = "Every day holds a"

    print("============================================================")
    print("                    INPUT TEXTS")
    print("============================================================")
    print(f"Text 1: {txt1}")
    print(f"Text 2: {txt2}")
    print("============================================================\n")

    # Encode inputs
    batch = [
        torch.tensor(tokenizer.encode(txt1)),
        torch.tensor(tokenizer.encode(txt2))
    ]
    batch = torch.stack(batch, dim=0)

    print("============================================================")
    print("        ENCODED TEXT USING TIKTOKEN (GPT-2 ENCODER)")
    print("============================================================")
    print(batch)
    print("============================================================\n")

    torch.manual_seed(123)

    # ============================================================
    #                     MODEL FORWARD PASS
    # ============================================================

    print("============================================================")
    print("    LOADING MODEL AND GENERATING OUTPUT TENSOR")
    print("============================================================\n")

    model = GPTModel(GPT_CONFIG_124M)
    out = model(batch)

    print("------------------------------------------------------------")
    print("INPUT BATCH:")
    print(batch)
    print("------------------------------------------------------------")

    print("\nOUTPUT BATCH SHAPE & VALUES:")
    print(f"Shape: {out.shape}")
    print(out)
    print("============================================================\n")

    # ============================================================
    #                  TEXT GENERATION SECTION
    # ============================================================

    print("============================================================")
    print("                TEXT GENERATION SECTION")
    print("============================================================")

    start_context = "Hello, I am"
    print(f"Start Context: {start_context}")

    encoded = tokenizer.encode(start_context)
    print(f"\nEncoded Start Context: {encoded}")

    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    print(f"Encoded Tensor Shape: {encoded_tensor.shape}")

    model.eval()

    out = generate_text_simple(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=6,
        context_size=GPT_CONFIG_124M["context_length"]
    )

    print("\n------------------------------------------------------------")
    print("Generated Output Tensor:")
    print(out)
    print(f"Output Length: {len(out[0])}")
    print("------------------------------------------------------------")

    decoded_text = tokenizer.decode(out.squeeze(0).tolist())

    print("\n=====================  DECODED TEXT  =======================")
    print(decoded_text)
    print("============================================================")


