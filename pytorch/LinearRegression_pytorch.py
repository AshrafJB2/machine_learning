import torch
from torch import nn

X = torch.tensor([1,2,3,4,5], dtype=torch.float32)
y = torch.tensor([4,6,8,10,12], dtype=torch.float32)

epochs = 5000

class LinearRegression(nn.Module):
    def __init__(self):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))
        self.bias = nn.Parameter(torch.randn(1, requires_grad=True,dtype=torch.float))

    def forward(self, x):
        return self.weight*x + self.bias

my_model = LinearRegression()

loss_fn = nn.MSELoss()

optimizer = torch.optim.SGD(params=my_model.parameters(), lr=0.001)

for epoch in range(epochs):

    my_model.train()

    optimizer.zero_grad()

    y_preds = my_model(X)
    loss = loss_fn(y_preds, y)

    loss.backward()

    optimizer.step()

print(my_model.state_dict())