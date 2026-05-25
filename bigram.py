#will give comprehensive input as i write this code

import torch
import torch.nn as nn
from torch.nn import functional as f
import matplotlib.pyplot as plt

#predefining all parameters
batch_size=32
block_size=8
max_iters=5000
eval_interval=300
learning_rate=1e-3
device='cuda' if torch.cuda.is_available() else 'cpu' #very important to add here since torch is mainly supported with gpu but the device i have here is going
eval_iters=200
n_embd=32

with open('input.txt','r',encoding='utf-8') as file:
    text=file.read()
    
chars=sorted(list(set(text)))  #this is the step where it is goinng store only the non duplicate chars in the input dataset
vocab_size=len(chars) #this is going to be the total length of the sorted dataset

#mapping integer to string
stoi={ch:i for i,ch in enumerate(chars)}    #string to integer converting into ascii
itos={i:ch for i,ch in enumerate(chars)}   #back to integrer from string 
encode= lambda s:[stoi[c] for c in s] #encoding every letter to get a position in an array of int
#decode= lambda l:[itos[c] for c in l] #this returns the output as a list where every letter will have its own positon
decode=lambda l: ''.join([itos[i] for i in l]) #better for our project,returns eerything as a string

data=torch.tensor(encode(text),dtype=torch.long)
n=int(0.9*len(data))
train_data=data[:n]
val_data=data[n:] #spliting dataset as 90% train and 10 test

def get_batch(split):
    data= train_data if split=='train' else val_data
    ix=torch.randint(len(data)-block_size,(batch_size,))#defining the index position of our bigram model
    x=torch.stack([data[i:i+block_size] for i in ix]) #defining the iterator term in the bigram model
    y=torch.stack([data[i+1:i+block_size+1] for i in ix]) #defining the next term post iterator
    x,y=x.to(device), y.to(device)
    return x,y

@torch.no_grad()
def estimate_loss():    #defining loss function for the model
    out={}   
    model.eval() #initializing function to analyse the loss of the model
    for split in ['train','val']:  
        losses=torch.zeros(eval_iters) #iterate through the output from above function
        for k in range(eval_iters): #iterate through the entire output
            X,Y=get_batch(split) #sample batch from x and y
            logits,loss=model(X,Y) #pass the values into the evaluator
            losses[k]=loss.item() #commpute losses for the entire eval data
        out[split]=losses.mean() #find average of the eval data
    model.train() 
    return out

class Head(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        self.key=nn.Linear(n_embd,head_size,bias=False)  #reprsents waht each key has
        self.query=nn.Linear(n_embd,head_size,bias=False) #reperesents what each key is asking for 
        self.value=nn.Linear(n_embd,head_size,bias=False) #holds the actual info that needs to be passed
        self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))
        
    def forward(self,x):
        B,T,C=x.shape
        k=self.key(x) #of the form B,T,C
        q=self.query(x) #of the form #B,T,C
        #finding their attention scores
        wei=q@k.transpose(-2,-1)*C**-0.5 #this is the multiplcation that we need ot perform to find the weights this is a matrix multiplcation of a 4*8 with 8*4
        #here we multiply with the square root of c as stated in the research paper used ot scatter the values of softmax evenly
        #softmax converges towards the highest value in datasets with high parity which can be removed to give a more uniform output when computed
        #HOW DID THEY THINK OF IT!!
        wei=wei.masked_fill(self.tril[:T,:T]==0, float('-inf'))#changes matrix into a lower triangular matri x with 0 values being filled with -inf
        wei=f.softmax(wei,dim=-1)#callign softmax for normalizing values
        v=self.value(x) #storing value in v
        out=wei@v #multiplying weight with v to compute final result of best fit for next char
        return out #shooting it out of the function
        
class MultiHeadAttention(nn.Module):
    """multiple attention heads in parallel syncing to th esimple same one"""
    
    def __init__(self, num_heads,head_size):
        super().__init__()
        self.heads=nn.ModuleList([Head(head_size) for _ in range (num_heads)]) #traversing through a loop of multiple singular attention heads
        self.proj=nn.Linear(n_embd,n_embd)
    def forward(self,x):
        out=torch.cat([h(x) for h in self.heads], dim=-1)
        out=self.proj(out)
        return out    #concatenating all outputs of the multi headed formula we have
    

class FeedForward(nn.Module):
    #feed forward module as per the paper
    
    def __init__(self, n_embd):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(n_embd,4*n_embd),
            nn.ReLU,
            nn.Linear(4*n_embd,n_embd),
        )
    def forward(self,x):
        return self.net(x)
    
class Block(nn.Module):
    def __init__(self, n_embd,n_head):
        super().__init__()
        head_size=n_embd//n_head
        self.sa=MultiHeadAttention(n_head,head_size)
        self.ffwd=FeedForward(n_embd)
        
        #building residual connecttions
    def forward(self,x):
        x=x+self.sa(x) #compute and fork off
        x=x+self.ffwd(x) #compute and fork off the values
        return x
        

class BigramLanguageModel(nn.Module):
    
    def __init__(self, vocab_size):
        super().__init__()
        #token reads the next token from the lookup table
        self.token_embedding_table=nn.Embedding(vocab_size,n_embd)#initialize a 65*65 matrix as per the dataset
        self.position_embedding_table= nn.Embedding(block_size,n_embd)#embedding table with a matrix size of 8*32
        self.sa_heads= MultiHeadAttention(4,n_embd//4)#4 heads of 8 dimensional self attention models
        self.ffwd=FeedForward(n_embd)
        self.lm_head=nn.Linear(n_embd,vocab_size)
        
    def forward(self,idx,targets=None):
        B,T=idx.shape
        #this code under this block will aloow us to give weight to both token and position for more accurate predicitions of the llm 
        #initialize the tensor of B*T where b is batch size and t is the block size
        tok_emb=self.token_embedding_table(idx) #the matrice is of the size b,t,c
        pos_emb= self.position_embedding_table(torch.arange(T,device=device)) 
        #T,C but since the matrices we arent adding are not the same size the position embedding matrix will gain an extra variable B with which it will get filled to match the token embedding
        x=tok_emb+pos_emb #assigning the variable x with the value of position and token embedding
        x=self.sa_heads(x)
        logits=self.lm_head(x) #the matrice is now of the size b,t,vocab_size
        
        if targets is None:
            loss=None
        else:
            B,T,C=logits.shape #defining the matrix witht he matrix shape of batch,traversal section and count
            logits=logits.view(B*T,C)#here we convert the matri from a b*t*c matrice to a b*t matrix because the lossfunction that wea re using which is crossnetropy here equres a single sheet matrix to find the errors
            targets=targets.view(B*T)
            loss=f.cross_entropy(logits,targets)
        return logits,loss
    
    def generate(self,idx,max_new_tokens):
        #idx is a B8T array of indices since initialised earlier
        
        for _ in range(max_new_tokens):
            #cropping the indeex as per the current context
            idx_cond=idx[:,-block_size:]
            #this is the prediction algorithm
            logits,loss=self(idx_cond)
            #only taking hte last entry in the dataset since that is the prediction we want
            logits=logits[:,-1,:] #converting matrix back to B*T*C
            #now the bigggest problem with crossentropy is that logits hare in weights which can weigh from -ve to highly +ve values but for finding the most probably letter after prediciton we need too apply softwmax to convert it inot probabilitis
            probs=f.softmax(logits,dim=-1)
            #taking samples from the sample
            idx_next=torch.multinomial(probs,num_samples=1) #the matrix is now (B,1)
            #append sample into the running sequence
            idx= torch.cat((idx,idx_next),dim=1) #matrix is now (B,T+1)
        return idx
    
#calling the model
model = BigramLanguageModel(vocab_size).to(device)
m=model.to(device)

#using the model optimizer which in this case is going to be adamw, we can also use methods like sgd or bgd

optimizer= torch.optim.AdamW(model.parameters(),lr=learning_rate)

train_losses = []
val_losses = []
iters = []

for iter in range(max_iters):
    losses = estimate_loss()
    train_loss = losses['train'].item()
    val_loss = losses['val'].item()

    iters.append(iter)
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"iter {iter}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

plt.plot(iters, train_losses, label='train loss')
plt.plot(iters, val_losses, label='val loss')
plt.xlabel('iteration')
plt.ylabel('loss')
plt.legend()
plt.tight_layout()
plt.show()



            
            
    