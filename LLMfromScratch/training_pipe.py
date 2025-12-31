import torch
import torch.nn as nn
import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")
from gptModel import GPTModel, generate_text_simple, GPT_CONFIG_124M

GPT_CONFIG_124M["context_length"] =  256 #Reducing context length

with open("the-verdict.txt", 'r', encoding="utf-8") as file:
    text_data = file.read()
total_characters = len(text_data)
total_tokens = len(tokenizer.encode(text_data))

# print(f"Characters: {total_characters}\nTokens: {total_tokens}")
from torch.utils.data import Dataset, DataLoader

class GPTdatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids =[]
        self.target_ids = []
        
        token_ids = tokenizer.encode(txt)
        # token_ids = tokenizer.encode(txt, allowed_special={'<|endoftext|>'})
        
        for i in range(0, len(token_ids)-max_length, stride):
            input_chunk = token_ids[i:i+max_length]
            target_chunk = token_ids[i+1: i+max_length+1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
            
    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, index):
        return self.input_ids[index], self.target_ids[index]
    
    
def create_dataloader_v1(txt, batch_size, max_length, stride, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    
    dataset = GPTdatasetV1(txt, tokenizer, max_length, stride)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    
    return dataloader


train_ratio = 0.9

split_idx = int(train_ratio*len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]

torch.manual_seed(123)

train_loader = create_dataloader_v1(
    txt=train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

val_loader = create_dataloader_v1(
    txt=val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

# CHECK IF TOTAL TOKENS IS NOT LESS THAN CONTEXT SIZE

if total_tokens*train_ratio < GPT_CONFIG_124M["context_length"]:
    print("NOT ENOUGH TOKENS FOR THE TRAINING LOADER")
    
if total_tokens*(1-train_ratio) < GPT_CONFIG_124M["context_length"]:
    print("NOT ENOUGH TOKENS FOR THE VALIDATION LOADER")
    
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), target_batch.flatten())
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
        
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i<num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss+=loss.item()
            
        else:
            break
    
    return total_loss/num_batches
    
    
def text_to_tokenids(text, tokenizer):
    encoded = tokenizer.encode(text)
    # encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) #Add batch dimension
    return encoded_tensor

def tokenids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) #remove batch dimension
    return tokenizer.decode(flat.tolist())

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
        
    model.train()
    return train_loss, val_loss


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    #idx -> input with shape (batch, n_tokens)
    
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:] #Truncation as per the context size (Taking last n elements where n is the context-size)
        
        with torch.no_grad():
            logits = model(idx_cond) #returns vector of size; (batch) x (num_tokens/context-size) x (vocab_size)
        logits = logits[:, -1, :] #extract last row (logit-vector of last token in context)
        #Here the tensor size is (batch) x 1 x (vocab_size)
        
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:,-1]
            logits = torch.where(logits<min_val, torch.tensor(float("-inf")).to(logits.device), logits)        
        
        if temperature > 0.0:
            logits = logits/temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            
        else:
            probs = torch.softmax(logits, dim=-1) #converted logits to probability
            
            idx_next = torch.argmax(probs, dim=-1, keepdim=True) #Extracting token corresponding to maximum probability for each sequence(batch)
        
        if idx_next==eos_id: #eos->end of sequence
            break
        idx = torch.cat((idx, idx_next), dim=1)
            
    return idx


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_tokenids(start_context, tokenizer).to(device)
    
    with torch.no_grad():
        token_ids = generate(
            model=model, idx=encoded, max_new_tokens=50, context_size=context_size
        )
        
    decoded_text = tokenids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", ""))
    model.train()
    

def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter, start_context, tokenizer, verbose=True):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    
    for epoch in range(num_epochs):
        model.train() #Setting model in training mode
        
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad() #RESET LOSS GRADS FROM PREV ITERATION
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward() #CALCULATE LOSS GRADS
            optimizer.step() #UPDATE WEIGHTS
            tokens_seen += input_batch.numel()
            global_step+=1
            

            if global_step%eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                if verbose: print(f"Epoch: {epoch+1} (Step: {global_step:06d}): TRAIN-LOSS={train_loss:.3f}, VAL-LOSS:{val_loss:.3f}")
                
        if verbose: print("\n#####################################\n")
        if verbose: print(f"EPOCH {epoch+1} SAMPLE OUTPUT")        
        if verbose: generate_and_print_sample(
            model, tokenizer, device, start_context
        )
        if verbose: print("\n#####################################\n")
        
    return train_losses, val_losses, track_tokens_seen
    
    
if __name__=='__main__':
    import time
    start_time = time.time()

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.1)

    epochs = 10

    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device, 
        num_epochs=epochs, eval_freq=5, eval_iter=5, 
        start_context="Every effort moves you", tokenizer=tokenizer
    )

    end_time = time.time()

    print("Execution time: ", (end_time-start_time)/60, "minutes")
    
    ################################################################
    print("LOSS-PLOT")
    
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    def plotlosses(epochs_seen, tokens_seen, train_losses, val_losses):
        fig, ax1 = plt.subplots(figsize=(5, 3))
        
        ax1.plot(epochs_seen, train_losses, label="Training Loss")
        ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation Loss")
        ax1.set_xlabel("Epochs")
        ax1.set_ylabel("Loss")
        ax1.legend(loc="upper right")
        ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
        
        ax2 = ax1.twiny()
        ax2.plot(tokens_seen, train_losses, alpha=0)
        ax2.set_xlabel("Tokens seen")
        
        fig.tight_layout()
        plt.savefig("loss-plot.pdf")
        plt.show()

        
    epochs_tensor = torch.linspace(0, epochs, len(train_losses))
    plotlosses(epochs_tensor, tokens_seen, train_losses, val_losses)