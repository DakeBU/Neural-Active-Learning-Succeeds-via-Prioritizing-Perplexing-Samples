##########################################################################################
# Machine Environment Config
USE_CUDA = True
CUDA_DEVICE_NUM = 0
##########################################################################################
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import random
from torch import nn
import torch.nn.functional  as F
import pickle
import random
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import MultipleLocator
from math import ceil
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 16

class CNN(nn.Module):
    def __init__(self, m=20, d=2000, q=3,linear=False):
        super(CNN, self).__init__()

        self.q = q
        self.linear = linear
        self.Wp = torch.nn.Parameter(torch.randn(d, m))
        self.Wp.requires_grad = True
        self.Wn = torch.nn.Parameter(torch.randn(d, m))
        self.Wn.requires_grad = True

        nn.init.normal_(self.Wp, std=0.001)
        nn.init.normal_(self.Wn, std=0.001)

    def act(self,input):
        if self.linear:
            return input

        return torch.pow(F.relu(input),self.q)

    def forward(self, x1, x2, verbose=False):
        Fp = torch.mean(self.act(torch.mm(x1, self.Wp)), 1) \
            + torch.mean(self.act(torch.mm(x2, self.Wp)), 1)
        Fn = torch.mean(self.act(torch.mm(x1, self.Wn)), 1) \
            + torch.mean(self.act(torch.mm(x2, self.Wn)), 1)
        out = Fp - Fn
        if verbose:
            with torch.no_grad():
                xinv = x1.clone()
                xspu = x1.clone()
                xspu[:,0] = 0
                Finv = torch.mean(self.act(torch.mm(xinv,self.Wp)),1)-torch.mean(self.act(torch.mm(xinv,self.Wn)),1)
                Fspu = torch.mean(self.act(torch.mm(xspu,self.Wp)),1)-torch.mean(self.act(torch.mm(xspu,self.Wn)),1)
                # print(xinv[:,0].sum(),xspu.sum())
            return out, Finv.abs().sum().item(), Fspu.abs().sum().item()
        return out

if __name__ == "__main__":
    seed = 3407
    n_train = 200
    n_test = 2000
    d = 2000
    q=3
    n_converge_epoch = 200
    u_1_strength = 9
    u_2_strength = 2
    random_threshold = 0.8
    num_samples_to_select = 190
    num_to_add_each_time = 30
    initial_sample_size = 10
    AL_percentage = 0.4
    num_converge = (AL_percentage*100 - initial_sample_size) / num_to_add_each_time
    num_converge = int(num_converge)
    n_epoch = n_converge_epoch * (num_converge + 1)


    # train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip = prepare_data()
    with open('shared_data_9u1_2u2_0.8fixed_n=200_noise0.9.pkl', 'rb') as file:
        loaded_data = pickle.load(file)
    (train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip) = loaded_data

    train_loss_values = []
    test_loss_values = []
    train_acc_values = []

    train_acc_flip_values = []
    train_acc_unflip_values = []

    test_acc_values = []
    test_acc_values_u1 = []
    test_acc_values_u2 = []

    feature_learning = []
    noise_memorization_p = np.zeros(( 20, n_train, n_epoch))
    feature_learning_p_u1 = np.zeros(( 20, n_epoch))
    feature_learning_p_u2 = np.zeros(( 20, n_epoch))

    noise_memorization_n = np.zeros(( 20,  n_train, n_epoch))
    feature_learning_n_u1 = np.zeros(( 20, n_epoch))
    feature_learning_n_u2 = np.zeros(( 20, n_epoch))

    train_pu1_idx = (train_x1[:, 0] == u_1_strength)
    train_nu1_idx = (train_x1[:, 0] == -u_1_strength)
    train_pu2_idx = (train_x1[:, 1] == u_2_strength)
    train_nu2_idx = (train_x1[:, 1] == -u_2_strength)


    n_01 = int(initial_sample_size*random_threshold)
    n_02 = int(initial_sample_size - n_01)

    train_pu1 = train_x1[train_pu1_idx]
    train_nu1 = train_x1[train_nu1_idx]
    train_pu2 = train_x1[train_pu2_idx]
    train_nu2 = train_x1[train_nu2_idx]
    current_train_x1 = torch.cat((train_pu1[:ceil(n_01/2)], train_nu1[:ceil(n_01/2)], train_pu2[:ceil(n_02/2)], train_nu2[:ceil(n_02/2)]))
    train_x1_pool = torch.cat((train_pu1[ceil(n_01/2):], train_nu1[ceil(n_01/2):], train_pu2[ceil(n_02/2):], train_nu2[ceil(n_02/2):]))

    train_pu1_x2 = train_x2[train_pu1_idx]
    train_nu1_x2 = train_x2[train_nu1_idx]
    train_pu2_x2 = train_x2[train_pu2_idx]
    train_nu2_x2 = train_x2[train_nu2_idx]
    current_train_x2 = torch.cat((train_pu1_x2[:ceil(n_01/2)], train_nu1_x2[:ceil(n_01/2)], train_pu2_x2[:ceil(n_02/2)], train_nu2_x2[:ceil(n_02/2)]))
    train_x2_pool = torch.cat((train_pu1_x2[ceil(n_01/2):], train_nu1_x2[ceil(n_01/2):], train_pu2_x2[ceil(n_02/2):], train_nu2_x2[ceil(n_02/2):]))

    train_pu1_y = train_y[train_pu1_idx]
    train_nu1_y = train_y[train_nu1_idx]
    train_pu2_y = train_y[train_pu2_idx]
    train_nu2_y = train_y[train_nu2_idx]
    current_train_labels = torch.cat((train_pu1_y[:ceil(n_01/2)], train_nu1_y[:ceil(n_01/2)], train_pu2_y[:ceil(n_02/2)], train_nu2_y[:ceil(n_02/2)]))
    train_y_pool = torch.cat((train_pu1_y[ceil(n_01/2):], train_nu1_y[ceil(n_01/2):], train_pu2_y[ceil(n_02/2):], train_nu2_y[ceil(n_02/2):]))

    current_train = torch.randperm(len(current_train_x1))
    current_train_x1 = current_train_x1[current_train]
    current_train_x2 = current_train_x2[current_train]
    current_train_labels = current_train_labels[current_train]
    
    model = CNN(m=20, d=d)
    full_array = np.arange(n_train)
    optimizer = torch.optim.SGD(model.parameters(), lr = 1e-1)

    sample_size = current_train_x1.size()[0]
    current_epoch_each_converge = 0
    min_confidence_each_epoch = []
    num_of_u1_train_set_per_n = []
    num_of_u2_train_set_per_n = []
    for ep in range(n_epoch):
        num_to_add = num_to_add_each_time
        train_loss = 0
        count_for_no_AL = 0 
        test_indices = torch.randperm(len(test_x1))
        test_x1 = test_x1[test_indices]
        test_x2 = test_x2[test_indices]
        test_y = test_y[test_indices]

        train_unlabel_indices = torch.randperm(len(train_x1_pool))
        train_x1_pool = train_x1_pool[train_unlabel_indices]
        train_x2_pool = train_x2_pool[train_unlabel_indices]
        train_y_pool = train_y_pool[train_unlabel_indices]
        current_epoch_each_converge += 1

        data_loader = DataLoader(TensorDataset(
            current_train_x1,
            current_train_x2,
            current_train_labels
        ), batch_size=int(1000), shuffle=True)

        for sample_x1, sample_x2, sample_y in data_loader:

            model.train()
            optimizer.zero_grad()
            f_pred = model.forward(sample_x1, sample_x2)
            loss = torch.log(torch.add(torch.exp(-f_pred * sample_y), 1)).mean()

            loss.backward()
            optimizer.step()
            model.eval()
            train_loss += sample_size * loss.item()
        train_loss /= sample_size

        unflip = list(set(np.arange(sample_size)))
        print(f'Sample Size: {sample_size}/{n_train}')
        
        condition_u1 = (torch.abs(current_train_x1[:, 0]) == u_1_strength)
        current_train_x1_u1 = current_train_x1[condition_u1]
        if current_train_x1_u1.size()[0] > 0:
            feature_learning_p_u1[:, ep] = (torch.matmul(model.Wp.T, current_train_x1_u1[0])).detach().numpy()
            feature_learning_n_u1[:, ep] =  (torch.matmul(model.Wn.T, current_train_x1_u1[0])).detach().numpy()

        condition_u2 = (torch.abs(current_train_x1[:, 1]) == u_2_strength)
        current_train_x1_u2 = current_train_x1[condition_u2] #[0]
        if current_train_x1_u2.size()[0] > 0:
            feature_learning_n_u2[:, ep] = (torch.matmul(model.Wp.T, current_train_x1_u2[0])).detach().numpy()
            feature_learning_n_u2[:, ep] =  (torch.matmul(model.Wn.T, current_train_x1_u2[0])).detach().numpy()

        noise_memorization_p[:,:, ep] =  (torch.matmul(model.Wp.T, train_x2.T)).detach().numpy()
        noise_memorization_n[:,:, ep] =  (torch.matmul(model.Wn.T, train_x2.T)).detach().numpy()

        
        train_loss_values.append(train_loss)
        
        f_pred_train = model.forward(current_train_x1, current_train_x2)
        pred_binary_train = (f_pred_train > 0).float() * 2 - 1
        correct_preds_train = (pred_binary_train == current_train_labels).float().mean()
        correct_preds_unflip_train = (pred_binary_train == current_train_labels).float()[unflip].mean()
        train_acc_values.append(correct_preds_train.item())
        # train_acc_flip_values.append(correct_preds_flip_train.item())
        train_acc_unflip_values.append(correct_preds_unflip_train.item())

        test_indices = torch.randperm(len(test_x1))
        test_x1 = test_x1[test_indices]
        test_x2 = test_x2[test_indices]
        test_y = test_y[test_indices]
        test_u1_indx = (torch.abs(test_x1[:, 0])==u_1_strength)
        f_pred_test = model.forward(test_x1, test_x2)
        pred_binary_test = (f_pred_test > 0).float() * 2 - 1
        correct_preds_test = (pred_binary_test == test_y).float().mean()
        test_acc_values.append(correct_preds_test.item())
        pred_binary_test_u1 = (f_pred_test[test_u1_indx] > 0).float() * 2 - 1
        correct_preds_test_u1 = (pred_binary_test_u1 == test_y[test_u1_indx]).float().mean()
        pred_binary_test_u2 = (f_pred_test[~test_u1_indx] > 0).float() * 2 - 1
        correct_preds_test_u2 = (pred_binary_test_u2 == test_y[~test_u1_indx]).float().mean()
        test_acc_values_u1.append(correct_preds_test_u1.item())
        test_acc_values_u2.append(correct_preds_test_u2.item())

        test_loss = torch.log(torch.add(torch.exp(-f_pred_test * test_y), 1)).mean()
        test_loss_values.append(test_loss.item())
        
        print(f'[{ep+1}|{n_epoch}] train_loss={train_loss:0.5e}, test_loss={test_loss:0.5e}') 

        # Try new unlabelled data in train set to see if the new data worth labelling and training based on uncertainty
        if current_epoch_each_converge == n_converge_epoch and sample_size < int(AL_percentage * n_train):
            unlabelled_train_x1 = train_x1_pool[:num_samples_to_select]
            unlabelled_train_x2 = train_x2_pool[:num_samples_to_select]
            unlabelled_labels = train_y_pool[:num_samples_to_select]
            f_pred_unlablelled_train = model.forward(unlabelled_train_x1, unlabelled_train_x2)
            abs_current = torch.abs(f_pred_unlablelled_train)
            num_to_add = min(num_to_add, unlabelled_labels.size()[0])
            abs_current_min, selected_indices = torch.topk(abs_current, num_to_add, largest=False)
            if num_to_add == 1:
                min_confidence_each_epoch.append(abs_current_min.detach().numpy())
            else:
                min_confidence_each_epoch.append(abs_current_min.mean().detach().numpy())
            if sample_size < int(AL_percentage * 100):
                random_indices = torch.randperm(num_samples_to_select)
                idx = torch.zeros(num_samples_to_select, dtype=torch.bool)
                idx[random_indices[:num_to_add]] = True
                current_train_x1 = torch.cat((current_train_x1, unlabelled_train_x1[idx]))
                current_train_x2 = torch.cat((current_train_x2, unlabelled_train_x2[idx]))
                current_train_labels = torch.cat((current_train_labels, unlabelled_labels[idx]))
                extended_idx = torch.zeros(train_x1_pool.size()[0], dtype=torch.bool)
                extended_idx[:len(idx)] = idx
                train_x1_pool = train_x1_pool[~extended_idx]
                train_x2_pool = train_x2_pool[~extended_idx]
                train_y_pool = train_y_pool[~extended_idx]
        else:
            num_to_add=0
        sample_size += num_to_add
        sample_size = min(AL_percentage * n_train, sample_size)
                 
        if current_epoch_each_converge == n_converge_epoch:
            model = CNN(m=20, d=d)
            optimizer = torch.optim.SGD(model.parameters(), lr = 1e-1)
            current_epoch_each_converge = 0
            num_of_u1_train_set_per_n.append(current_train_x1_u1.size()[0])
            num_of_u2_train_set_per_n.append(current_train_x1_u2.size()[0])

    # print(num_of_u1_train_set_per_n, num_of_u2_train_set_per_n, min_confidence_each_epoch)

    # Create a 1x2 grid of subplots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(26, 8))

    # Plot the matrix_norm_numpy values in the first subplot

    feature_learning_tensor = torch.tensor(feature_learning)
    feature_learning_numpy_array = feature_learning_tensor.detach().numpy()

    # Convert arrays to sets
    set1 = set(full_array)
    set2 = set(flip.detach().numpy())

    # Subtract set2 from set1
    result_set = set1 - set2

    # Convert back to array
    unflip = list(result_set)

    # Plot the loss_values in the first subplot

    noise_pseris = np.max(np.abs(noise_memorization_p), axis=0)
    noise_nseris = np.max(np.abs(noise_memorization_n), axis=0)
    noise_mseris = np.maximum(noise_pseris, noise_nseris)

    feature_pseris_u1 = np.max(np.abs(feature_learning_p_u1), axis=0)
    feature_nseris_u1 = np.max(np.abs(feature_learning_n_u1), axis=0)
    feature_mseris_u1 = np.maximum(feature_pseris_u1, feature_nseris_u1)

    feature_pseris_u2 = np.max(np.abs(feature_learning_p_u2), axis=0)
    feature_nseris_u2 = np.max(np.abs(feature_learning_n_u2), axis=0)
    feature_mseris_u2 = np.maximum(feature_pseris_u2, feature_nseris_u2)

    # feature_pseris_u1_2 = np.max(np.abs(feature_learning_p_u1_2), axis=0)
    # feature_nseris_u1_2 = np.max(np.abs(feature_learning_n_u1_2), axis=0)
    # feature_mseris_u1_2 = np.maximum(feature_pseris_u1_2, feature_nseris_u1_2)
    # feature_pseris_u2_2 = np.max(np.abs(feature_learning_p_u2_2), axis=0)
    # feature_nseris_u2_2 = np.max(np.abs(feature_learning_n_u2_2), axis=0)
    # feature_mseris_u2_2 = np.maximum(feature_pseris_u2_2, feature_nseris_u2_2)

    # ax1.plot((noise_mseris[unflip].T), color = 'green', linewidth=0.1)
    max_indices = [np.argmax(noise_mseris[unflip[j]].T) for j in range(len(unflip))]
    max_index = np.argmax([noise_mseris[unflip[j]][max_indices[j]] for j in range(len(unflip))])
    ax1.plot(noise_mseris[unflip[max_index]].T, color='green', label=r'$\max_{j,r} \rho_{j,r,i}$')
    # ax1.plot((noise_mseris[unflip[0]].T), color = 'green', label = r'$\max_{j,r} \rho_{j,r,i}$' )  # ,y_0 = \tilde{y}_0
    ax1.plot((feature_mseris_u1), color = 'blue', label = r'$\max_{j,r} \gamma_{j,r} ,u_1$' )
    ax1.plot((feature_mseris_u2), color = 'red', label = r'$\max_{j,r} \gamma_{j,r} ,u_2$' )

    # ax1.plot((feature_mseris_u1_2), color = 'blue', label = r'$\max_{j,r} \gamma_{j,r} ,u_1-2$' )
    # ax1.plot((feature_mseris_u2_2), color = 'red', label = r'$\max_{j,r} \gamma_{j,r} ,u_2-2$' )

    final_y_value = feature_mseris_u2[-1]
    ax1.text(len(feature_mseris_u2) - 1, final_y_value, f'{final_y_value:.2f}', ha='left', va='bottom', color='red')
    ax1.set_title('q=3_FL of Random Sampling')
    ax1.set_xlabel('t')
    ax1.legend()
    ax2.plot(train_loss_values, label='train')
    ax2.plot(test_loss_values, label='test')
    ax2.set_title('q=3_Loss')
    ax2.set_xlabel('t')
    ax2.legend()

    # ax3.plot(train_acc_flip_values, label='train_flip',color = 'red')
    ax3.plot(train_acc_unflip_values, label='train_unflip',color = 'brown')
    ax3.plot(test_acc_values, label='test',color = 'black')
    ax3.plot(test_acc_values_u1, label='test u1',color = 'blue')
    ax3.plot(test_acc_values_u2, label='test u2',color = 'red')
    test_acc_values_u1_u2 = list(map(lambda x, y: random_threshold*x+(1-random_threshold)*y, test_acc_values_u1, test_acc_values_u2))
    ax3.plot(test_acc_values_u1_u2,color = 'green')
    final_acc_value = test_acc_values[-1]
    ax3.text(len(test_acc_values) - 1, final_acc_value, f'{final_acc_value:.2f}', ha='left', va='bottom', color='black')
    final_acc_value_u1 = test_acc_values_u1[-1]
    ax3.text(len(test_acc_values_u1) - 1, final_acc_value_u1, f'{final_acc_value_u1:.2f}', ha='left', va='bottom', color='blue')
    final_acc_value_u2 = test_acc_values_u2[-1]
    ax3.text(len(test_acc_values_u2) - 1, final_acc_value_u2, f'{final_acc_value_u2:.2f}', ha='left', va='bottom', color='red')

    ax3.set_title('Accuracy')
    ax3.set_xlabel('t')
    ax3.set_ylabel('Accuracy')
    ax3.legend()
    y_major_locator = MultipleLocator(0.01)  # 设置y轴刻度的间隔为0.1
    ax3.yaxis.set_major_locator(y_major_locator)
    plt.tight_layout()
    fig.savefig('q=3_fl_random-pick_9u1_2u2_0.8fixed_n=200_noise0.9_inisample10_190pool_each_30from-pool_0.4of100_once_lr=1e-1.jpg')
    plt.show()

    fig1, (ax4, ax5) = plt.subplots(1, 2, figsize=(26, 8))

    ax4.plot(num_of_u1_train_set_per_n, label='num of u1 sampled')
    ax4.plot(num_of_u2_train_set_per_n, label='num of u2 sampled')
    ax4.set_xlabel("Sample Step")
    ax4.set_ylabel("Sample Number")
    ax4.set_title("q=3_Random Sampling:Number of signal picked")
    ax4.legend()

    ax5.plot(min_confidence_each_epoch, label='lowest confidence')
    ax5.set_xlabel("Sample Step")
    ax5.set_ylabel("Lowest confidence")
    ax5.set_title("q=3_Random Sampling:Lowest confidence")
    ax5.legend()
    plt.tight_layout()
    fig1.savefig('q=3_signal and confidence fl_random-pick_9u1_2u2_0.8fixed_n=200_noise0.9_inisample10_190pool_each_30from-pool_0.4of100_once_lr=1e-1.jpg')
    plt.show()
