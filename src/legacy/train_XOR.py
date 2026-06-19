##########################################################################################
# Machine Environment Config
USE_CUDA = True
CUDA_DEVICE_NUM = 0
from math import ceil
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
import math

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
    n_train = 200
    n_test = 2000
    d = 2000
    n_converge_epoch = 200

    noise_scale = 1.0
    u_1_strength = 20
    u_2_strength = 6
    random_threshold = 0.8

    num_samples_to_select = 190
    num_to_add_each_time = 30
    initial_sample_size = 10
    AL_percentage = 0.4
    num_converge = (AL_percentage*100 - initial_sample_size) / num_to_add_each_time
    num_converge = int(num_converge)
    n_epoch = n_converge_epoch * (num_converge + 1)

    theta = 0.4

    # train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip = prepare_data()
    with open(f'shared_XORdata_theta0.4_{u_1_strength}u1_{u_2_strength}u2_0.8fixed_n=200_noise{noise_scale}.pkl', 'rb') as file:
        loaded_data = pickle.load(file)
    (train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip) = loaded_data

    idx_pu1 = torch.where((torch.sign(train_x1[:, 0]) == torch.sign(train_x1[:, 1])) & (torch.abs(train_x1[:, 0]) == u_1_strength * math.sqrt((1 + theta) / 2)))[0]
    idx_nu1 = torch.where((torch.sign(train_x1[:, 0]) != torch.sign(train_x1[:, 1])) & (torch.abs(train_x1[:, 0]) == u_1_strength * math.sqrt((1 + theta) / 2)))[0]
    idx_pu2 = torch.where((torch.sign(train_x1[:, 2]) == torch.sign(train_x1[:, 3])) & (torch.abs(train_x1[:, 2]) == u_2_strength * math.sqrt((1 + theta) / 2)))[0]
    idx_nu2 = torch.where((torch.sign(train_x1[:, 2]) != torch.sign(train_x1[:, 3])) & (torch.abs(train_x1[:, 2]) == u_2_strength * math.sqrt((1 + theta) / 2)))[0]

    train_pu1 = train_x1[idx_pu1]
    train_nu1 = train_x1[idx_nu1]
    train_pu2 = train_x1[idx_pu2]
    train_nu2 = train_x1[idx_nu2]
    train_x2_pu1 = train_x2[idx_pu1]
    train_x2_nu1 = train_x2[idx_nu1]
    train_x2_pu2 = train_x2[idx_pu2]
    train_x2_nu2 = train_x2[idx_nu2]
    train_y_pu1 = train_y[idx_pu1]
    train_y_nu1 = train_y[idx_nu1]
    train_y_pu2 = train_y[idx_pu2]
    train_y_nu2 = train_y[idx_nu2]
    print(train_pu1.size())
    print(train_nu1.size())
    print(train_pu2.size())
    print(train_nu2.size())

    train_u1 = torch.cat((train_pu1[:ceil(random_threshold*n_train/2)], train_nu1[-ceil(random_threshold*n_train/2):]))
    train_u2 = torch.cat((train_pu2[:ceil((1-random_threshold)*n_train/2)], train_nu2[-ceil((1-random_threshold)*n_train/2):]))
    train_x1 = torch.cat((train_u1, train_u2))
    train_x2_u1 = torch.cat((train_x2_pu1[:ceil(random_threshold*n_train/2)], train_x2_nu1[-ceil(random_threshold*n_train/2):]))
    train_x2_u2 = torch.cat((train_x2_pu2[:ceil((1-random_threshold)*n_train/2)], train_x2_nu2[-ceil((1-random_threshold)*n_train/2):]))
    train_x2 = torch.cat((train_x2_u1, train_x2_u2))
    train_y_u1 = torch.cat((train_y_pu1[:ceil(random_threshold*n_train/2)], train_y_nu1[-ceil(random_threshold*n_train/2):]))
    train_y_u2 = torch.cat((train_y_pu2[:ceil((1-random_threshold)*n_train/2)], train_y_nu2[-ceil((1-random_threshold)*n_train/2):]))
    train_y = torch.cat((train_y_u1, train_y_u2))
    train_pu1 = train_x1[(torch.where((torch.sign(train_x1[:, 0]) == torch.sign(train_x1[:, 1])) & (torch.abs(train_x1[:, 0]) == u_1_strength * math.sqrt((1 + theta) / 2)))[0])]
    train_nu1 = train_x1[(torch.where((torch.sign(train_x1[:, 0]) != torch.sign(train_x1[:, 1])) & (torch.abs(train_x1[:, 0]) == u_1_strength * math.sqrt((1 + theta) / 2)))[0])]
    train_pu2 = train_x1[(torch.where((torch.sign(train_x1[:, 2]) == torch.sign(train_x1[:, 3])) & (torch.abs(train_x1[:, 2]) == u_2_strength * math.sqrt((1 + theta) / 2)))[0])]
    train_nu2 = train_x1[(torch.where((torch.sign(train_x1[:, 2]) != torch.sign(train_x1[:, 3])) & (torch.abs(train_x1[:, 2]) == u_2_strength * math.sqrt((1 + theta) / 2)))[0])]
    print(train_pu1.size())
    print(train_nu1.size())
    print(train_pu2.size())
    print(train_nu2.size())

    full_array = np.arange(n_train)
    # Convert arrays to sets
    set1 = set(full_array)
    set2 = set(flip.detach().numpy())

    # Subtract set2 from set1
    result_set = set1 - set2

    # Convert back to array
    unflip = list(result_set)

    model = CNN(m=20, d=d)
    sample_size = n_train


    # Adam: train_loss=3.95866e-02, test_loss=6.10694e-01
    #optimizer = torch.optim.Adam(model.parameters(), lr = 1e-3)
    # GD+M: train_loss=7.24582e-04, test_loss=7.21824e-04
    # optimizer = torch.optim.SGD(model.parameters(), lr = 0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr = 1e-1)
    train_loss_values = []
    test_loss_values = []
    train_acc_values = []

    train_acc_flip_values = []
    train_acc_unflip_values = []
    train_acc_unflip_values_u1 = []
    train_acc_unflip_values_u2 = []

    test_acc_values = []
    test_acc_values_u1 = []
    test_acc_values_u2 = []

    feature_learning = []
    noise_memorization_p = np.zeros(( 20, n_train, n_epoch))
    noise_memorization_n = np.zeros(( 20,  n_train, n_epoch))

    feature_learning_p_mu1_pu = np.zeros(( 20, n_epoch))
    feature_learning_p_mu1_nu = np.zeros(( 20, n_epoch))
    feature_learning_n_mu1_pv = np.zeros(( 20, n_epoch))
    feature_learning_n_mu1_nv = np.zeros(( 20, n_epoch))

    feature_learning_p_mu2_pu = np.zeros(( 20, n_epoch))
    feature_learning_p_mu2_nu = np.zeros(( 20, n_epoch))
    feature_learning_n_mu2_pv = np.zeros(( 20, n_epoch))
    feature_learning_n_mu2_nv = np.zeros(( 20, n_epoch))

    train_indices = torch.randperm(len(train_x1))
    train_x1 = train_x1[train_indices]
    train_x2 = train_x2[train_indices]
    train_y = train_y[train_indices]
    data_loader = DataLoader(TensorDataset(
        train_x1,
        train_x2,
        train_y
    ), batch_size=int(1000), shuffle=True)
    
    for ep in range(n_epoch):
        train_loss = 0

        for sample_x1, sample_x2, sample_y in data_loader:

            model.train()
            optimizer.zero_grad()
            f_pred = model.forward(sample_x1, sample_x2)
            loss = torch.log(torch.add(torch.exp(-f_pred * sample_y), 1)).mean()

            loss.backward()
            optimizer.step()
            model.eval()
            train_loss += sample_size * loss.item()

        condition_mu1_u_p = torch.where((torch.sign(train_x1[:, 0]) == torch.sign(train_x1[:, 1])) & (train_x1[:, 0] == u_1_strength * math.sqrt((1 + theta) / 2)))[0]
        condition_mu1_u_n = torch.where((torch.sign(train_x1[:, 0]) == torch.sign(train_x1[:, 1])) & (train_x1[:, 0] == -u_1_strength * math.sqrt((1 + theta) / 2)))[0]
        condition_mu1_v_p = torch.where((torch.sign(train_x1[:, 0]) != torch.sign(train_x1[:, 1])) & (train_x1[:, 0] == u_1_strength * math.sqrt((1 + theta) / 2)))[0]
        condition_mu1_v_n = torch.where((torch.sign(train_x1[:, 0]) != torch.sign(train_x1[:, 1])) & (train_x1[:, 0] == -u_1_strength * math.sqrt((1 + theta) / 2)))[0]

        condition_mu2_u_p = torch.where((torch.sign(train_x1[:, 2]) == torch.sign(train_x1[:, 3])) & (train_x1[:, 2] == u_2_strength * math.sqrt((1 + theta) / 2)))[0]
        condition_mu2_u_n = torch.where((torch.sign(train_x1[:, 2]) == torch.sign(train_x1[:, 3])) & (train_x1[:, 2] == -u_2_strength * math.sqrt((1 + theta) / 2)))[0]
        condition_mu2_v_p = torch.where((torch.sign(train_x1[:, 2]) != torch.sign(train_x1[:, 3])) & (train_x1[:, 2] == u_2_strength * math.sqrt((1 + theta) / 2)))[0]
        condition_mu2_v_n = torch.where((torch.sign(train_x1[:, 2]) != torch.sign(train_x1[:, 3])) & (train_x1[:, 2] == -u_2_strength * math.sqrt((1 + theta) / 2)))[0]

        train_x1_mu1_pu_p = train_x1[condition_mu1_u_p]
        if train_x1_mu1_pu_p.size()[0] > 0:
            feature_learning_p_mu1_pu[:, ep] = (torch.matmul(model.Wp.T, train_x1_mu1_pu_p[0])).detach().numpy()

        train_x1_mu1_nu_p = train_x1[condition_mu1_u_n]
        if train_x1_mu1_nu_p.size()[0] > 0:
            feature_learning_p_mu1_nu[:, ep] = (torch.matmul(model.Wp.T, train_x1_mu1_nu_p[0])).detach().numpy()

        train_x1_mu1_pv_n = train_x1[condition_mu1_v_p]
        if train_x1_mu1_pv_n.size()[0] > 0:
            feature_learning_n_mu1_pv[:, ep] = (torch.matmul(model.Wn.T, train_x1_mu1_pv_n[0])).detach().numpy()

        train_x1_mu1_nv_n = train_x1[condition_mu1_v_n]
        if train_x1_mu1_nv_n.size()[0] > 0:
            feature_learning_n_mu1_nv[:, ep] = (torch.matmul(model.Wn.T, train_x1_mu1_nv_n[0])).detach().numpy()

        train_x1_mu1_total_num = train_x1_mu1_pu_p.size()[0] + train_x1_mu1_nu_p.size()[0] + train_x1_mu1_pv_n.size()[0] + train_x1_mu1_nv_n.size()[0]
        #####################################################################

        train_x1_mu2_pu_p = train_x1[condition_mu2_u_p]
        if train_x1_mu2_pu_p.size()[0] > 0:
            feature_learning_p_mu2_pu[:, ep] = (torch.matmul(model.Wp.T, train_x1_mu2_pu_p[0])).detach().numpy()

        train_x1_mu2_nu_p = train_x1[condition_mu2_u_n]
        if train_x1_mu2_nu_p.size()[0] > 0:
            feature_learning_p_mu2_nu[:, ep] = (torch.matmul(model.Wp.T, train_x1_mu2_nu_p[0])).detach().numpy()

        train_x1_mu2_pv_n = train_x1[condition_mu2_v_p]
        if train_x1_mu2_pv_n.size()[0] > 0:
            feature_learning_n_mu2_pv[:, ep] = (torch.matmul(model.Wn.T, train_x1_mu2_pv_n[0])).detach().numpy()

        train_x1_mu2_nv_n = train_x1[condition_mu2_v_n]
        if train_x1_mu2_nv_n.size()[0] > 0:
            feature_learning_n_mu2_nv[:, ep] = (torch.matmul(model.Wn.T, train_x1_mu2_nv_n[0])).detach().numpy()

        train_x1_mu2_total_num = train_x1_mu2_pu_p.size()[0] + train_x1_mu2_nu_p.size()[0] + train_x1_mu2_pv_n.size()[0] + train_x1_mu2_nv_n.size()[0]


        # norms = torch.norm(train_x2, p=2, dim=1, keepdim=True)
        # normalized_train_x2 = train_x2 / norms

        noise_memorization_p[:,:, ep] =  (torch.matmul(model.Wp.T, train_x2.T)).detach().numpy()
        noise_memorization_n[:,:, ep] =  (torch.matmul(model.Wn.T, train_x2.T)).detach().numpy()

        train_loss /= n_train
        train_loss_values.append(train_loss)
        
        f_pred_train = model.forward(train_x1, train_x2)
        pred_binary_train = (f_pred_train > 0).float() * 2 - 1
        correct_preds_train = (pred_binary_train == train_y).float().mean()
        correct_preds_flip_train = (pred_binary_train == train_y).float()[flip].mean()
        correct_preds_unflip_train = (pred_binary_train == train_y).float()[unflip].mean()
        train_acc_values.append(correct_preds_train.item())
        train_acc_flip_values.append(correct_preds_flip_train.item())
        train_acc_unflip_values.append(correct_preds_unflip_train.item())

        test_indices = torch.randperm(len(test_x1))
        test_x1 = test_x1[test_indices]
        test_x2 = test_x2[test_indices]
        test_y = test_y[test_indices]
        test_u1_indx = (torch.abs(test_x1[:, 0])==u_1_strength * math.sqrt((1 + theta) / 2))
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


import random
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import MultipleLocator
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 16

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

feature_mseris_p_mu1_pu = np.max(np.abs(feature_learning_p_mu1_pu), axis=0)
feature_mseris_p_mu1_nu = np.max(np.abs(feature_learning_p_mu1_nu), axis=0)

feature_mseris_n_mu1_pv = np.max(np.abs(feature_learning_n_mu1_pv), axis=0)
feature_mseris_n_mu1_nv = np.max(np.abs(feature_learning_n_mu1_nv), axis=0) 

feature_mseris_mu1 = np.maximum(np.maximum(feature_mseris_p_mu1_pu, feature_mseris_p_mu1_nu), np.maximum(feature_mseris_n_mu1_pv, feature_mseris_n_mu1_nv))

feature_mseris_p_mu2_pu = np.max(np.abs(feature_learning_p_mu2_pu), axis=0)
feature_mseris_p_mu2_nu = np.max(np.abs(feature_learning_p_mu2_nu), axis=0) 
feature_mseris_n_mu2_pv = np.max(np.abs(feature_learning_n_mu2_pv), axis=0)
feature_mseris_n_mu2_nv = np.max(np.abs(feature_learning_n_mu2_nv), axis=0) 

feature_mseris_mu2 = np.maximum(np.maximum(feature_mseris_p_mu2_pu, feature_mseris_p_mu2_nu), np.maximum(feature_mseris_n_mu2_pv, feature_mseris_n_mu2_nv))

max_indices = [np.argmax(noise_mseris[unflip[j]].T) for j in range(len(unflip))]
max_index = np.argmax([noise_mseris[unflip[j]][max_indices[j]] for j in range(len(unflip))])
ax1.plot(noise_mseris[unflip[max_index]].T, color='green', linewidth=4, label=r'$\rho$')

ax1.plot((feature_mseris_mu1), color = 'blue', linewidth=4, label = r'$\gamma_1$' )

ax1.plot((feature_mseris_mu2), color = 'red', linewidth=4, label = r'$\gamma_2$' )

final_y_value_mu1 = feature_mseris_mu1[-1]

final_y_value_mu2 = feature_mseris_mu2[-1]

ax1.text(len(feature_mseris_mu1) - 1, final_y_value_mu1, f'{final_y_value_mu1:.2f}', ha='left', va='bottom', color='blue')

ax1.text(len(feature_mseris_mu2) - 1, final_y_value_mu2, f'{final_y_value_mu2:.2f}', ha='left', va='bottom', color='red')

mid_point_x = int((len(feature_mseris_mu1) - 1) / 2)  # x坐标轴中点位置

mid_value_m_u1 = np.interp(mid_point_x, range(len(feature_mseris_mu1)), feature_mseris_mu1)
mid_value_m_u2 = np.interp(mid_point_x, range(len(feature_mseris_mu2)), feature_mseris_mu2)
ax1.text(mid_point_x, mid_value_m_u1, f'{mid_value_m_u1:.2f}', ha='center', va='bottom', color='blue', fontsize=35)
ax1.text(mid_point_x, mid_value_m_u2, f'{mid_value_m_u2:.2f}', ha='center', va='bottom', color='red', fontsize=35)

ax1.set_title('Full-trained relu CNN', fontsize=35)

ax1.set_xlabel('t', fontsize=25)
ax1.legend(fontsize=35)

ax2.plot(train_loss_values, linewidth=4,label='train')
ax2.plot(test_loss_values, linewidth=4,label='test')
ax2.set_title('XOR Loss', fontsize=35)
ax2.set_xlabel('t', fontsize=25)
ax2.legend(fontsize=35)



# ax3.plot(train_acc_flip_values, label='train_flip',color = 'red')
ax3.plot(train_acc_unflip_values, linewidth=4,label='train',color = 'brown')
ax3.plot(test_acc_values, linewidth=4,label='test',color = 'black')
ax3.plot(test_acc_values_u1, linewidth=4,label='test u1',color = 'blue')
ax3.plot(test_acc_values_u2, linewidth=4,label='test u2',color = 'red')
test_acc_values_u1_u2 = list(map(lambda x, y: random_threshold*x+(1-random_threshold)*y, test_acc_values_u1, test_acc_values_u2))
ax3.plot(test_acc_values_u1_u2,linewidth=4,color = 'green')
final_acc_value = test_acc_values[-1]
ax3.text(len(test_acc_values) - 1, final_acc_value, f'{final_acc_value:.2f}', ha='left', va='bottom', color='black')
final_acc_value_u1 = test_acc_values_u1[-1]
ax3.text(len(test_acc_values_u1) - 1, final_acc_value_u1, f'{final_acc_value_u1:.2f}', ha='left', va='bottom', color='blue')
final_acc_value_u2 = test_acc_values_u2[-1]
ax3.text(len(test_acc_values_u2) - 1, final_acc_value_u2, f'{final_acc_value_u2:.2f}', ha='left', va='bottom', color='red')

ax3.set_title('XOR Accuracy', fontsize=35)
ax3.set_xlabel('t', fontsize=25)
# ax3.set_ylabel('Accuracy', fontsize=35)
ax3.legend(fontsize=35)
# y_major_locator = MultipleLocator(0.01)  # 设置y轴刻度的间隔为0.1
# ax3.yaxis.set_major_locator(y_major_locator)
ax1.tick_params(axis='both', which='major', labelsize=25)
ax2.tick_params(axis='both', which='major', labelsize=25)
ax3.tick_params(axis='both', which='major', labelsize=25)
plt.tight_layout()
fig.savefig(f'fl_noAL_100used_XORdata_theta0.4_{u_1_strength}u1_{u_2_strength}u2_{random_threshold}fixed_n=200_noise0.9_sample_lr=1e-1.jpg')
plt.show()

# fig1, (ax4, ax5) = plt.subplots(1, 2, figsize=(26, 8))

# ax4.plot(num_of_u1_train_set_per_n, label='num of u1 sampled')
# ax4.plot(num_of_u2_train_set_per_n, label='num of u2 sampled')
# ax4.set_xlabel("Sample Step")
# ax4.set_ylabel("Sample Number")
# ax4.set_title("Random Sampling:Number of signal picked")
# ax4.legend()

# ax5.plot(min_confidence_each_epoch, label='lowest confidence')
# ax5.set_xlabel("Sample Step")
# ax5.set_ylabel("Lowest confidence")
# ax5.set_title("Random Sampling:Lowest confidence")
# ax5.legend()
# plt.tight_layout()
# fig1.savefig('signal and confidence fl_noAL_9u1_2u2_0.8_100_sample_lr=1e-1.jpg')
# plt.show()