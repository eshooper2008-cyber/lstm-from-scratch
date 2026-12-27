import torch

memory = 512
batch = 200

text = open('data.txt','r').read()
dif_chars = sorted(set(text))

data = torch.tensor([dif_chars.index(c)for c in text]).cuda()


lstm = torch.nn.LSTM(len(dif_chars),memory,batch_first= True,num_layers = 2).cuda()
output_layer = torch.nn.Linear(memory,len(dif_chars)).cuda()

layers = torch.nn.ModuleList([lstm,output_layer])

def make_batch():
    starts = torch.randint(0,len(data)-101,(batch,))
    x = torch.stack([data[s:s+100] for s in starts])
    x = torch.nn.functional.one_hot(x,len(dif_chars)).float()
    y = torch.stack([data[s+1:s+101] for s in starts])
    return x,y


optimizer = torch.optim.Adam(layers.parameters(), lr = 0.001)
loss_fn = torch.nn.CrossEntropyLoss()


def run(x,y):
    h,(show_mem,mem) = lstm(x)

    loss = loss_fn(output_layer(h).flatten(0,1),y.flatten())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

for epoch in range(2000):
    x,y = make_batch()
    loss = run(x,y)


    if epoch % 50 == 49:
        print (loss,epoch)

while(1):
    ins = (input('enter\t'))
    x = torch.tensor([dif_chars.index(i)for i in ins]).cuda()
    print(ins,end = '')
    mem = None
    for i in range(200):
        x = torch.nn.functional.one_hot(x,len(dif_chars)).float()
        h,mem = lstm(x,mem)
        out = output_layer(h[-1])
        out_letter = dif_chars[out.argmax().item()]
        print(out_letter,end = '')
        x = torch.tensor([dif_chars.index(out_letter)]).cuda()
    print()
