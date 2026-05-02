import torch
import torch.optim as optim
import time
from dataset import EmnistDataset
from resnet import build_model
from torch.utils.data import DataLoader
from flwr.common import FitRes, Status
from util import get_parameters, set_parameters
from flwr.common import ndarrays_to_parameters
from flwr.common import Code
from proto_operators import agg_func
from hyper_params import DEVICE, LAMBDA
Batch = 16

def local_train(cid, params, server_round, client_count, E=5, learning_rate=1e-4, Btc=Batch, proto_Z=None) -> FitRes:
    epoch = E
    print(f"Server round {server_round+1}, training on the {client_count}-th client, id = {cid}")
    dataset = EmnistDataset("clientdata/femnist_client_"+ str(cid) + "_ALPHA_1.0.csv")
    trainloader = DataLoader(dataset, Btc, shuffle=True)
    #localmodel = build_model(cid, DEVICE)
    localmodel = build_model(cid, device=DEVICE)
    if params == None:
        pass
    else:
        set_parameters(localmodel, params)

    optimizer = optim.SGD(localmodel.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()
    time1 = time.time()
    localmodel.train()
    prototypes = {}
    feature_space = {}
    count_byclass = {}
    criterion2 = torch.nn.MSELoss()

    for e in range(epoch):
        for samples, labels in trainloader:
            samples, labels = samples.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs, protos = localmodel(samples)
            if e >= epoch - 1:
                for p, l in zip(protos, labels):
                    label_idx = l.item()
                    if label_idx in prototypes.keys():
                        prototypes[label_idx].append(p)
                        feature_space[label_idx].append(p.flatten())
                        count_byclass[label_idx] += 1
                    else:
                        prototypes[label_idx] = [p]
                        feature_space[label_idx] = [p.flatten()]
                        count_byclass[label_idx] = 1

            if proto_Z == None:
                loss = criterion(outputs, labels)
            else:
                loss1 = criterion(outputs, labels)
                loss2 = 0.0
                for p, l in zip(protos, labels):
                    c = proto_Z[l.item()]
                    loss2 += criterion2(p.float(), c.float())
                loss = loss1 + (loss2 / Btc) * LAMBDA
            loss.backward()
            optimizer.step()           
    time2 = time.time()
    print(f"Training done, time cost = {time2-time1} seconds\n")

    proto_average_byclass = agg_func(prototypes)

    #parameters_updated = get_parameters(localmodel)
    parameters_updated = get_parameters(localmodel)
    del localmodel

    status = Status(code=Code.OK, message="Success")
    return FitRes(status=status, parameters=ndarrays_to_parameters(parameters_updated), num_examples=len(dataset), 
                  metrics={"proto":proto_average_byclass, "count":count_byclass})

