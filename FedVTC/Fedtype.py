from resnet import build_model, ResNet18
import random
import time
from flwr.common import parameters_to_ndarrays
from flwr.server.strategy.aggregate import aggregate
from util import get_parameters, set_parameters
from datetime import datetime
from Fedtype_local import local_train
from FedVTC import get_local_test_acc
from hyper_params import DEVICE


Batch = 16
Num_clients, Num_participants = 100, 10
ROUNDS = 100

def run_Fedtype(M=Num_clients, P=Num_participants, R=ROUNDS, Device=DEVICE, seed=2024, lr=1e-4, local_epoch=5, Batch=16):

    time0 = time.time()
    random.seed(seed)
    test_accuracies = []
    local_params = {}
    for cid in range(M):
        localmodel = build_model(cid, device=Device)
        local_params[cid] = get_parameters(localmodel)
        del localmodel
    global_model = ResNet18().to(Device)
    
    for i in range(R):

        # Fit:
        print(f"Starting FL Round {i+1}......\n")
        fit_results = []
        clients = random.sample(list(range(M)),k=P)
        client_count = 0

        for c in clients:

            local_param = local_params[c]

            cid = str(c)
            if i > 0:
                global_parameters = get_parameters(global_model)
            else:
                global_parameters = None
            training_result = local_train(cid, local_param, global_parameters, i, client_count+1, E=local_epoch, learning_rate=lr, Btc=Batch)

            new_local_param = parameters_to_ndarrays(training_result.parameters)
            local_params[c] = new_local_param
            client_count += 1
            fit_results.append((parameters_to_ndarrays(training_result.parameters), training_result.num_examples))

        # Aggregate:
        print(f"Aggregating and updating global model.....\n")
        new_model_dict = aggregate(fit_results)
        set_parameters(global_model, new_model_dict)
    
    # Evaluate mean accuracy of local models on local datasets:
        print(f"Round {i+1}, evaluating......")
        time1 = time.time()
        if (i+1) % 15 == 0:
            total_acc = 0.0
            for cid in range(M):
                local_param = local_params[cid]
                _, acc = get_local_test_acc(cid, local_param, local_device=Device)
                total_acc += acc
            test_accuracies.append(total_acc / M)
            print(f"FedType: Round {i+1} completed, test accuracy = {total_acc / M}, time consumed = {time1-time0}")
        else:
            print("Skipping evaluation to save time...")
            print(f"FedType: Round {i+1} completed, time consumed = {time1-time0}")
        time0 = time1
    
    now = datetime.now()
    with open('results/FedType_accuracies_alpha0.1_' + now.strftime("%Y%m%d%H%M") + '.txt', 'w') as fp:
        for item in test_accuracies:
            # write each item on a new line
            fp.write("%f\n" % item)