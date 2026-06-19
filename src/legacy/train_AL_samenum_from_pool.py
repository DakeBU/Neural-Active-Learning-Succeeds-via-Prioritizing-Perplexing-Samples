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

class CNN(nn.Module):
    def __init__(self, m=50, d=1000, q=1,linear=False):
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


def prepare_data():

    train_y = torch.cat((torch.ones(int(n_train/2)), -torch.ones(int(n_train/2))))

    feature_x = torch.zeros(d, 1)
    feature_x[0] = 1

    train_x1 = torch.matmul(train_y.unsqueeze(0).T, feature_x.T)
    r_x = torch.rand(n_train) < random_threshold   
    train_x1[r_x, 0] = torch.rand(r_x.sum().item()) * (max_value_a - min_value_a) + min_value_a
    train_x1[~r_x, 1] = torch.rand((~r_x).sum().item()) * (max_value_b - min_value_b) + min_value_b
    train_x1[~r_x, 0] = 0
    train_x1[int(n_train/2):] *= -1
    train_x2 = torch.randn(n_train, d)

    test_y = torch.cat((torch.ones(int(n_test/2)), -torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_y.T)
    r_y = torch.rand(n_test) < random_threshold   
    test_x1[r_y, 0] = torch.rand(r_y.sum().item()) * (max_value_a - min_value_a) + min_value_a
    test_x1[~r_y, 1] = torch.rand((~r_y).sum().item()) * (max_value_b - min_value_b) + min_value_b
    test_x1[~r_y, 0] = 0
    test_x1[int(n_test/2):] *= -1
    test_x2 = torch.randn(n_test, d)

    # Determine the number of labels to flip
    n_flip = int(n_train * 0.00)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

if __name__ == "__main__":
    seed = 3407
    n_train = 250
    n_test = 2000
    d = 2000
    n_epoch = 200

    min_value_a = 9
    max_value_a = 9
    min_value_b = 1
    max_value_b = 1
    random_threshold = 0.8

    AL_confidence = 0.8
    AL_percentage = 0.3

    # train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip = prepare_data()
    with open('shared_data_9u1_1u2_0.8_n=250.pkl', 'rb') as file:
        loaded_data = pickle.load(file)
    (train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip) = loaded_data

    train_loss_values = []
    test_loss_values = []
    train_acc_values = []

    train_acc_flip_values = []
    train_acc_unflip_values = []

    test_acc_values = []
    feature_learning = []
    noise_memorization_p = np.zeros(( 20, n_train, n_epoch))
    feature_learning_p_u1 = np.zeros(( 20, n_epoch))
    feature_learning_p_u2 = np.zeros(( 20, n_epoch))

    noise_memorization_n = np.zeros(( 20,  n_train, n_epoch))
    feature_learning_n_u1 = np.zeros(( 20, n_epoch))
    feature_learning_n_u2 = np.zeros(( 20, n_epoch))

    # feature_learning_p_u1_2 = np.zeros(( 20,  n_epoch))
    # feature_learning_p_u2_2 = np.zeros(( 20,  n_epoch))
    # feature_learning_n_u1_2 = np.zeros(( 20,  n_epoch))
    # feature_learning_n_u2_2 = np.zeros(( 20,  n_epoch))

    train_indices = torch.randperm(len(train_x1))
    train_x1 = train_x1[train_indices]
    train_x2 = train_x2[train_indices]
    train_y = train_y[train_indices]

    # # Convert arrays to sets
    # set1 = set(full_array)
    # set2 = set(flip.detach().numpy())

    # # Subtract set2 from set1
    # result_set = set1 - set2

    model = CNN(m=20, d=d)
    full_array = np.arange(n_train)
    # Adam: train_loss=3.95866e-02, test_loss=6.10694e-01
    #optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)
    # GD+M: train_loss=7.24582e-04, test_loss=7.21824e-04
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)
    # AL
    ################################################################################################################################################################
    num_samples_to_select = 30
    num_to_add = 2
    for ep in range(n_epoch):
        train_loss = 0
        count_for_no_AL = 0
        sample_size = 10 
        test_indices = torch.randperm(len(test_x1))
        test_x1 = test_x1[test_indices]
        test_x2 = test_x2[test_indices]
        test_y = test_y[test_indices]

        current_train_x1 = train_x1[:sample_size]
        current_train_x2 = train_x2[:sample_size]
        current_train_labels = train_y[:sample_size]

        train_x1_pool = train_x1[sample_size:, :]
        train_x2_pool = train_x2[sample_size:, :]
        train_y_pool = train_y[sample_size:]

        while sample_size <= int(AL_percentage * n_train):
            train_unlabel_indices = torch.randperm(len(train_x1_pool))
            train_x1_pool = train_x1_pool[train_unlabel_indices]
            train_x2_pool = train_x2_pool[train_unlabel_indices]
            train_y_pool = train_y_pool[train_unlabel_indices]

            model.train()
            optimizer.zero_grad()
            f_pred = model.forward(current_train_x1, current_train_x2)
            loss = torch.log(torch.add(torch.exp(-f_pred * current_train_labels), 1)).mean()
            loss.backward()
            optimizer.step()
            train_loss += sample_size * loss.item()
            train_loss /= sample_size
            # Try new unlabelled data in train set to see if the new data worth labelling and training based on uncertainty
            unlabelled_train_x1 = train_x1_pool[:num_samples_to_select]
            unlabelled_train_x2 = train_x2_pool[:num_samples_to_select]
            unlabelled_labels = train_y_pool[:num_samples_to_select]
            f_pred_unlablelled_train = model.forward(unlabelled_train_x1, unlabelled_train_x2)
            abs_current = torch.abs(f_pred_unlablelled_train)
            _, selected_indices = torch.topk(abs_current, num_to_add, largest=False)
            idx = torch.zeros(num_samples_to_select, dtype=torch.bool)
            idx[selected_indices] = True
            current_train_x1 = torch.cat((current_train_x1, unlabelled_train_x1[idx]))
            current_train_x2 = torch.cat((current_train_x2, unlabelled_train_x2[idx]))
            current_train_labels = torch.cat((current_train_labels, unlabelled_labels[idx]))
            extended_idx = torch.zeros(train_x1_pool.size()[0], dtype=torch.bool)
            extended_idx[:len(idx)] = idx
            train_x1_pool = train_x1_pool[~extended_idx]
            train_x2_pool = train_x2_pool[~extended_idx]
            train_y_pool = train_y_pool[~extended_idx]

            unflip = list(set(np.arange(sample_size)))
            print(f'Sample Size: {sample_size}/{n_train}')
            sample_size += num_to_add
            count_for_no_AL = count_for_no_AL + 1 if num_to_add == 0 else 0
            
        condition_u1 = (current_train_x1[:, 0] == 9)
        current_train_x1_u1 = current_train_x1[condition_u1][0]
        condition_u2 = (current_train_x1[:, 1] == 1)
        current_train_x1_u2 = current_train_x1[condition_u2][0]
        feature_learning_p_u1[:, ep] = (torch.matmul(model.Wp.T, current_train_x1_u1) / 9).detach().numpy()
        feature_learning_n_u2[:, ep] = (torch.matmul(model.Wp.T, current_train_x1_u2) / 1).detach().numpy()
        feature_learning_n_u1[:, ep] =  (torch.matmul(model.Wn.T, current_train_x1_u1) / 9).detach().numpy()
        feature_learning_n_u2[:, ep] =  (torch.matmul(model.Wn.T, current_train_x1_u2) / 1).detach().numpy()

        # current_train_x1_u1_2 = current_train_x1[condition_u1][1]
        # current_train_x1_u2_2 = current_train_x1[condition_u2][1]
        # feature_learning_p_u1_2[:, ep] = (torch.matmul(model.Wp.T, current_train_x1_u1_2) / 9).detach().numpy()
        # feature_learning_n_u2_2[:, ep] = (torch.matmul(model.Wp.T, current_train_x1_u2_2) / 2).detach().numpy()
        # feature_learning_n_u1_2[:, ep] =  (torch.matmul(model.Wn.T, current_train_x1_u1_2) / 9).detach().numpy()
        # feature_learning_n_u2_2[:, ep] =  (torch.matmul(model.Wn.T, current_train_x1_u2_2) / 2).detach().numpy()

        norms = torch.norm(train_x2, p=2, dim=1, keepdim=True)
        normalized_train_x2 = train_x2 / norms

        noise_memorization_p[:,:, ep] =  (torch.matmul(model.Wp.T, normalized_train_x2.T)).detach().numpy()
        noise_memorization_n[:,:, ep] =  (torch.matmul(model.Wn.T, normalized_train_x2.T)).detach().numpy()

        
        train_loss_values.append(train_loss)
        f_pred_test = model.forward(test_x1, test_x2)
        f_pred_train = model.forward(current_train_x1, current_train_x2)

        pred_binary_train = (f_pred_train > 0).float() * 2 - 1
        pred_binary_test = (f_pred_test > 0).float() * 2 - 1


        correct_preds_train = (pred_binary_train == current_train_labels).float().mean()
        # Convert back to array
        
        correct_preds_unflip_train = (pred_binary_train == current_train_labels).float()[unflip].mean()

        correct_preds_test = (pred_binary_test == test_y).float().mean()

        train_acc_values.append(correct_preds_train.item())
        # train_acc_flip_values.append(correct_preds_flip_train.item())
        train_acc_unflip_values.append(correct_preds_unflip_train.item())
        test_acc_values.append(correct_preds_test.item())

        test_loss = torch.log(torch.add(torch.exp(-f_pred_test * test_y), 1)).mean()
        test_loss_values.append(test_loss.item())

        print(f'[{ep+1}|{n_epoch}] train_loss={train_loss:0.5e}, test_loss={test_loss:0.5e}')
                


import random
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import MultipleLocator

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 16

# Create a 1x2 grid of subplots
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4))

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
ax1.plot((noise_mseris[unflip[0]].T), color = 'green', label = r'$\max_{j,r} \rho_{j,r,i}$' )  # ,y_0 = \tilde{y}_0
ax1.plot((noise_mseris[unflip[1]].T), color = 'green' )
ax1.plot((noise_mseris[unflip[2]].T), color = 'green' )
ax1.plot((noise_mseris[unflip[3]].T), color = 'green' )
ax1.plot((feature_mseris_u1), color = 'blue', label = r'$\max_{j,r} \gamma_{j,r} ,u_1$' )
ax1.plot((feature_mseris_u2), color = 'red', label = r'$\max_{j,r} \gamma_{j,r} ,u_2$' )

# ax1.plot((feature_mseris_u1_2), color = 'blue', label = r'$\max_{j,r} \gamma_{j,r} ,u_1-2$' )
# ax1.plot((feature_mseris_u2_2), color = 'red', label = r'$\max_{j,r} \gamma_{j,r} ,u_2-2$' )

final_y_value = feature_mseris_u2[-1]
ax1.text(len(feature_mseris_u2) - 1, final_y_value, f'{final_y_value:.2f}', ha='left', va='bottom', color='red')
ax1.set_title('FL of Confidence Sampling')
ax1.set_xlabel('t')
ax1.legend()
ax2.plot(train_loss_values, label='train')
ax2.plot(test_loss_values, label='test')
ax2.set_title('Loss')
ax2.set_xlabel('t')
ax2.legend()

# ax3.plot(train_acc_flip_values, label='train_flip',color = 'red')
ax3.plot(train_acc_unflip_values, label='train_unflip',color = 'green')
ax3.plot(test_acc_values, label='test',color = 'black')
final_acc_value = test_acc_values[-1]
ax3.text(len(test_acc_values) - 1, final_acc_value, f'{final_acc_value:.2f}', ha='left', va='bottom', color='black')
ax3.set_title('Accuracy')
ax3.set_xlabel('t')
ax3.set_ylabel('Accuracy')
ax3.legend()
y_major_locator = MultipleLocator(0.01)  # 设置y轴刻度的间隔为0.1
ax3.yaxis.set_major_locator(y_major_locator)
plt.tight_layout()
fig.savefig('fl_AL_9u1_1u2_0.8_n250_inisample10_30pool_each_2from-pool_0.3of250.jpg')
plt.show()