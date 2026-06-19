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
from torch.distributions import MultivariateNormal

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
    train_x2 = torch.randn(n_train, d) * 0.9

    test_y = torch.cat((torch.ones(int(n_test/2)), -torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_y.T)
    r_y = torch.rand(n_test) < random_threshold   
    test_x1[r_y, 0] = torch.rand(r_y.sum().item()) * (max_value_a - min_value_a) + min_value_a
    test_x1[~r_y, 1] = torch.rand((~r_y).sum().item()) * (max_value_b - min_value_b) + min_value_b
    test_x1[~r_y, 0] = 0
    test_x1[int(n_test/2):] *= -1
    test_x2 = torch.randn(n_test, d)* 0.9

    # Determine the number of labels to flip
    n_flip = int(n_train * 0.00)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

def prepare_data_sameview():

    train_y = torch.cat((torch.ones(int(n_train/2)), -torch.ones(int(n_train/2))))

    feature_x = torch.zeros(d, 1)
    feature_x[0] = 1

    train_x1 = torch.matmul(train_y.unsqueeze(0).T, feature_x.T)
    r_x = torch.rand(n_train) < random_threshold   
    train_x1[r_x, 0] = torch.rand(r_x.sum().item()) * (max_value_a - min_value_a) + min_value_a
    train_x1[~r_x, 0] = 0
    train_x1[~r_x, 0] = torch.rand((~r_x).sum().item()) * (max_value_b - min_value_b) + min_value_b
    
    train_x1[int(n_train/2):] *= -1
    train_x2 = torch.randn(n_train, d) * 0.9

    test_y = torch.cat((torch.ones(int(n_test/2)), -torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_y.T)
    r_y = torch.rand(n_test) < random_threshold   
    test_x1[r_y, 0] = torch.rand(r_y.sum().item()) * (max_value_a - min_value_a) + min_value_a
    test_x1[~r_y, 0] = 0
    test_x1[~r_y, 0] = torch.rand((~r_y).sum().item()) * (max_value_b - min_value_b) + min_value_b
    
    test_x1[int(n_test/2):] *= -1
    test_x2 = torch.randn(n_test, d)* 0.9

    # Determine the number of labels to flip
    n_flip = int(n_train * 0.00)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

def prepare_XORdata_fixed():

    a_norm_1 = u_1_strength * (math.sqrt((1 + theta)/2))
    b_norm_1 = u_1_strength * (math.sqrt((1 - theta)/2))

    a_norm_2 = u_2_strength * (math.sqrt((1 + theta)/2))
    b_norm_2 = u_2_strength * (math.sqrt((1 - theta)/2))

    train_y = torch.cat((torch.ones(int(n_train/2)), torch.ones(int(n_train/2))))

    feature_x = torch.zeros(d, 1)
    feature_x[0] = 1

    train_x1 = torch.matmul(train_y.unsqueeze(0).T, feature_x.T)
    r_x = n_train * random_threshold 
    r_x_2 = n_train - r_x
    train_x1[:int(r_x), 0] = a_norm_1
    train_x1[:int(r_x), 1] = b_norm_1
    train_x1[:int(r_x), 2] = 0
    train_x1[:int(r_x), 3] = 0
    train_x1[int(r_x/2):int(r_x), 1] *= -1

    train_x1[int(r_x):, 2] = a_norm_2
    train_x1[int(r_x):, 3] = b_norm_2
    train_x1[int(r_x):, 0] = 0
    train_x1[int(r_x):, 1] = 0
    train_x1[int(r_x + r_x_2/2):, 3] *= -1

    train_x1[int(r_x/4):int(r_x/2)] *= -1
    train_x1[int(3*r_x/4):int(r_x)] *= -1
    train_x1[int(r_x+(r_x_2/4)):int(r_x+(r_x_2/2))] *= -1
    train_x1[int(n_train-(r_x_2/4)):] *= -1

    train_y[int(r_x/2):int(r_x)] *= -1

    train_y[int(r_x + r_x_2/2):] *= -1

    train_x2 = torch.randn(n_train, d) * 0.9
    train_x2[:, :2] = 0

    test_y = torch.cat((torch.ones(int(n_test/2)), torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_x.T)
    r_y = n_test * random_threshold  
    r_y_2 = n_test - r_y
    test_x1[:int(r_y), 0] = a_norm_1
    test_x1[:int(r_y), 1] = b_norm_1
    test_x1[:int(r_y), 2] = 0
    test_x1[:int(r_y), 3] = 0
    test_x1[int(r_y/2):int(r_y), 1] *= -1

    test_x1[int(r_y):, 2] = a_norm_2
    test_x1[int(r_y):, 3] = b_norm_2
    test_x1[int(r_y):, 0] = 0
    test_x1[int(r_y):, 1] = 0
    test_x1[int(r_y + (n_test - r_y)/2):, 3] *= -1

    test_x1[int(r_y/4):int(r_y/2)] *= -1
    test_x1[int(3*r_y/4):int(r_y)] *= -1
    test_x1[int(r_y+(r_y_2/4)):int(r_y+(r_y_2/2))] *= -1
    test_x1[int(n_train-(r_y_2/4)):] *= -1

    test_y[int(r_y/2):int(r_y)] *= -1

    test_y[int(r_y + (n_test - r_y)/2):] *= -1

    # test_x2 = gaussian_dist.sample((n_test,))
    test_x2 = torch.randn(n_test, d) * 0.9
    test_x2[:, :2] = 0
    # Determine the number of labels to flip
    n_flip = int(n_train * 0.00)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

def prepare_XORdata_fluctuated():

    a_norm_1_max = max_value_u1 * (math.sqrt((1 + theta)/2))
    a_norm_1_min = max_value_u1 * (math.sqrt((1 + theta)/2))
    b_norm_1_max = max_value_u1 * (math.sqrt((1 - theta)/2))
    b_norm_1_min = max_value_u1 * (math.sqrt((1 - theta)/2))

    a_norm_2_max = max_value_u2 * (math.sqrt((1 + theta)/2))
    a_norm_2_min = max_value_u2 * (math.sqrt((1 + theta)/2))
    b_norm_2_max = max_value_u2 * (math.sqrt((1 - theta)/2))
    b_norm_2_min = max_value_u2 * (math.sqrt((1 - theta)/2))

    mean = 0  
    

    train_y = torch.cat((torch.ones(int(n_train/2)), torch.ones(int(n_train/2))))

    feature_x = torch.zeros(d, 1)
    feature_x[0] = 1

    train_x1 = torch.matmul(train_y.unsqueeze(0).T, feature_x.T)
    r_x = n_train * random_threshold 
    r_x_2 = n_train - r_x

    gaussian_noise_r_x = torch.normal(mean, std, size=(int(d),)).unsqueeze(0).expand(int(r_x), -1)
    # gaussian_noise_r_x = torch.clamp(gaussian_noise_r_x, b_norm_1_min, a_norm_1_max)
    gaussian_noise_r_x_2 = torch.normal(mean, std, size=(int(d),)).unsqueeze(0).expand(int(r_x_2), -1)
    # gaussian_noise_r_x_2 = torch.clamp(gaussian_noise_r_x_2, b_norm_2_min, a_norm_2_max)

    train_x1[:int(r_x), 0] = (a_norm_1_min + a_norm_1_max) / 2
    train_x1[:int(r_x), 1] = (b_norm_1_min + b_norm_1_max) / 2 
    train_x1[:int(r_x), 2] = 0
    train_x1[:int(r_x), 3] = 0
    train_x1[int(r_x/2):int(r_x), 1] *= -1
    train_x1[:int(r_x)] += gaussian_noise_r_x

    train_x1[int(r_x):, 2] = (a_norm_2_min + a_norm_2_max) / 2
    train_x1[int(r_x):, 3] = (b_norm_2_min + b_norm_2_max) / 2
    train_x1[int(r_x):, 0] = 0
    train_x1[int(r_x):, 1] = 0
    train_x1[int(r_x + r_x_2/2):, 3] *= -1
    train_x1[int(r_x):] += gaussian_noise_r_x_2

    train_x1[int(r_x/4):int(r_x/2)] *= -1
    train_x1[int(3*r_x/4):int(r_x)] *= -1
    train_x1[int(r_x+(r_x_2/4)):int(r_x+(r_x_2/2))] *= -1
    train_x1[int(n_train-(r_x_2/4)):] *= -1

    train_y[int(r_x/2):int(r_x)] *= -1

    train_y[int(r_x + r_x_2/2):] *= -1

    train_x2 = torch.randn(n_train, d) * noise_scale
    # train_x2[:, :2] = 0

    test_y = torch.cat((torch.ones(int(n_test/2)), torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_x.T)
    r_y = n_test * random_threshold  
    r_y_2 = n_test - r_y

    gaussian_noise_r_y = torch.normal(mean, std, size=(int(d),)).unsqueeze(0).expand(int(r_y), -1)
    # gaussian_noise_r_y = torch.clamp(gaussian_noise_r_y, b_norm_1_min, a_norm_1_max)
    gaussian_noise_r_y_2 = torch.normal(mean, std, size=(int(d),)).unsqueeze(0).expand(int(r_y_2), -1)
    # gaussian_noise_r_y_2 = torch.clamp(gaussian_noise_r_y_2, b_norm_2_min, a_norm_2_max)

    test_x1[:int(r_y), 0] = (a_norm_1_min + a_norm_1_max) / 2
    test_x1[:int(r_y), 1] = (b_norm_1_min + b_norm_1_max) / 2 
    test_x1[:int(r_y), 2] = 0
    test_x1[:int(r_y), 3] = 0
    test_x1[int(r_y/2):int(r_y), 1] *= -1
    test_x1[:int(r_y)] += gaussian_noise_r_y

    test_x1[int(r_y):, 2] = (a_norm_2_min + a_norm_2_max) / 2
    test_x1[int(r_y):, 3] = (b_norm_2_min + b_norm_2_max) / 2
    test_x1[int(r_y):, 0] = 0
    test_x1[int(r_y):, 1] = 0
    test_x1[int(r_y + (n_test - r_y)/2):, 3] *= -1
    test_x1[int(r_y):] += gaussian_noise_r_y_2

    test_x1[int(r_y/4):int(r_y/2)] *= -1
    test_x1[int(3*r_y/4):int(r_y)] *= -1
    test_x1[int(r_y+(r_y_2/4)):int(r_y+(r_y_2/2))] *= -1
    test_x1[int(n_train-(r_y_2/4)):] *= -1

    test_y[int(r_y/2):int(r_y)] *= -1

    test_y[int(r_y + (n_test - r_y)/2):] *= -1

    # test_x2 = gaussian_dist.sample((n_test,))
    test_x2 = torch.randn(n_test, d) * noise_scale
    # test_x2[:, :2] = 0
    # Determine the number of labels to flip
    n_flip = int(n_train * flip_proportion)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    # Flip the labels at the chosen indices
    train_y[flip_indices_train] = -train_y[flip_indices_train]

    # Determine the number of labels to flip
    # n_flip = int(n_test * 0.10)

    # Randomly choose indices of labels to flip
    # flip_indices = torch.randperm(n_test)[:n_flip]

    # Flip the labels at the chosen indices
    # test_y[flip_indices] = -test_y[flip_indices]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

def prepare_XORdata_CL():

    a_norm_1 = max_value_u1 * (math.sqrt((1 + theta)/2))
    b_norm_1 = max_value_u1 * (math.sqrt((1 - theta)/2))

    a_norm_2 = max_value_u2 * (math.sqrt((1 + theta)/2))
    b_norm_2 = max_value_u2 * (math.sqrt((1 - theta)/2))

    train_y = torch.cat((torch.ones(int(n_train/2)), torch.ones(int(n_train/2))))

    feature_x = torch.zeros(d, 1)
    feature_x[0] = 1

    train_x1 = torch.matmul(train_y.unsqueeze(0).T, feature_x.T)
    r_x = n_train * random_threshold 
    r_x_2 = n_train - r_x
    train_x1[:int(r_x), 0] = a_norm_1
    train_x1[:int(r_x), 1] = b_norm_1
    train_x1[:int(r_x), 2] = 0
    train_x1[:int(r_x), 3] = 0
    train_x1[int(r_x/2):int(r_x), 1] *= -1

    train_x1[int(r_x):, 2] = a_norm_2
    train_x1[int(r_x):, 3] = b_norm_2
    train_x1[int(r_x):, 0] = 0
    train_x1[int(r_x):, 1] = 0
    train_x1[int(r_x + r_x_2/2):, 3] *= -1

    train_x1[int(r_x/4):int(r_x/2)] *= -1
    train_x1[int(3*r_x/4):int(r_x)] *= -1
    train_x1[int(r_x+(r_x_2/4)):int(r_x+(r_x_2/2))] *= -1
    train_x1[int(n_train-(r_x_2/4)):] *= -1

    train_y[int(r_x/2):int(r_x)] *= -1

    train_y[int(r_x + r_x_2/2):] *= -1

    train_noise = torch.rand(n_noise_train, d) * noise_scale

    # indices_train = torch.randint(0, n_noise_train, (n_train,))
    # train_x2 = torch.index_select(train_noise, 0, indices_train)
    train_x2 = torch.rand(n_train, d) * noise_scale
    train_x2[:, :2] = 0

    test_y = torch.cat((torch.ones(int(n_test/2)), torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_x.T)
    r_y = n_test * random_threshold  
    r_y_2 = n_test - r_y
    test_x1[:int(r_y), 0] = a_norm_1
    test_x1[:int(r_y), 1] = b_norm_1
    test_x1[:int(r_y), 2] = 0
    test_x1[:int(r_y), 3] = 0
    test_x1[int(r_y/2):int(r_y), 1] *= -1

    test_x1[int(r_y):, 2] = a_norm_2
    test_x1[int(r_y):, 3] = b_norm_2
    test_x1[int(r_y):, 0] = 0
    test_x1[int(r_y):, 1] = 0
    test_x1[int(r_y + (n_test - r_y)/2):, 3] *= -1

    test_x1[int(r_y/4):int(r_y/2)] *= -1
    test_x1[int(3*r_y/4):int(r_y)] *= -1
    test_x1[int(r_y+(r_y_2/4)):int(r_y+(r_y_2/2))] *= -1
    test_x1[int(n_train-(r_y_2/4)):] *= -1

    test_y[int(r_y/2):int(r_y)] *= -1

    test_y[int(r_y + (n_test - r_y)/2):] *= -1

    # test_x2 = gaussian_dist.sample((n_test,))
    # indices_test = torch.randint(0, n_noise_train, (n_test,))
    # test_x2 = torch.index_select(train_noise, 0, indices_test)
    test_x2 = torch.randn(n_test, d) * noise_scale
    test_x2[:, :2] = 0
    # Determine the number of labels to flip
    n_flip = int(n_train * 0.00)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

def prepare_data_CL_obtuse_angle():

    a_norm_1 = max_value_u1 * (math.sqrt((1 + theta)/2))
    b_norm_1 = max_value_u1 * (math.sqrt((1 - theta)/2))

    train_y = torch.cat((torch.ones(int(n_train/2)), torch.ones(int(n_train/2))))

    feature_x = torch.zeros(d, 1)
    feature_x[0] = 1

    train_x1 = torch.matmul(train_y.unsqueeze(0).T, feature_x.T)
    r_x = n_train * random_threshold 
    r_x_2 = n_train - r_x
    train_x1[:, 0] = a_norm_1
    train_x1[:, 1] = b_norm_1
    train_x1[int(r_x):, 1] *= -1

    train_x1[int(r_x/2):int(r_x)] *= -1
    train_x1[int(r_x): (int(r_x)+int(r_x_2/2))] *= -1

    train_y[int(r_x/2):int(r_x)] *= -1
    train_y[int(r_x + r_x_2/2):] *= -1

    # train_noise = torch.rand(n_noise_train, d) * noise_scale

    # indices_train = torch.randint(0, n_noise_train, (n_train,))
    # train_x2 = torch.index_select(train_noise, 0, indices_train)
    train_x2 = torch.rand(n_train, d) * noise_scale
    train_x2[:, :2] = 0

    test_y = torch.cat((torch.ones(int(n_test/2)), torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_x.T)
    r_y = n_test * random_threshold  
    r_y_2 = n_test - r_y
    test_x1[:, 0] = a_norm_1
    test_x1[:, 1] = b_norm_1
    test_x1[int(r_y):, 1] *= -1

    test_x1[int(r_y/2):int(r_y)] *= -1
    test_x1[int(r_y): (int(r_y)+int(r_y_2/2))] *= -1

    test_y[int(r_y/2):int(r_y)] *= -1
    test_y[int(r_y + (r_y_2)/2):] *= -1

    # test_x2 = gaussian_dist.sample((n_test,))
    # indices_test = torch.randint(0, n_noise_train, (n_test,))
    # test_x2 = torch.index_select(train_noise, 0, indices_test)
    test_x2 = torch.randn(n_test, d) * noise_scale
    test_x2[:, :2] = 0
    # Determine the number of labels to flip
    n_flip = int(n_train * 0.00)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

def prepare_data_CL():
    a_norm_1 = u_1_strength
    b_norm_1 = u_2_strength

    train_y = torch.cat((torch.ones(int(n_train/2)), torch.ones(int(n_train/2))))

    feature_x = torch.zeros(d, 1)
    feature_x[0] = 1

    train_x1 = torch.matmul(train_y.unsqueeze(0).T, feature_x.T)
    r_x = n_train * random_threshold 
    r_x_2 = n_train - r_x
    train_x1[:int(r_x), 0] = a_norm_1
    train_x1[:int(r_x), 1] = 0
    train_x1[int(r_x):, 1] = b_norm_1
    train_x1[int(r_x):, 0] = 0

    train_x1[int(r_x/2):int(r_x)] *= -1
    train_x1[int(r_x + r_x_2/2):] *= -1

    train_y[int(r_x/2):int(r_x)] *= -1
    train_y[int(r_x + r_x_2/2):] *= -1

    # train_noise = torch.rand(n_noise_train, d) * noise_scale

    # indices_train = torch.randint(0, n_noise_train, (n_train,))
    # train_x2 = torch.index_select(train_noise, 0, indices_train)
    train_x2 = torch.rand(n_train, d) * noise_scale
    train_x2[:, :2] = 0

    test_y = torch.cat((torch.ones(int(n_test/2)), torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_x.T)
    r_x = n_test * random_threshold 
    r_x_2 = n_train - r_x
    test_x1[:int(r_x), 0] = a_norm_1
    test_x1[:int(r_x), 1] = 0
    test_x1[int(r_x):, 1] = b_norm_1
    test_x1[int(r_x):, 0] = 0

    test_x1[int(r_x/2):int(r_x)] *= -1
    test_x1[int(r_x + r_x_2/2):] *= -1

    test_y[int(r_x/2):int(r_x)] *= -1
    test_y[int(r_x + r_x_2/2):] *= -1

    # test_x2 = gaussian_dist.sample((n_test,))
    # indices_test = torch.randint(0, n_noise_train, (n_test,))
    # test_x2 = torch.index_select(train_noise, 0, indices_test)
    test_x2 = torch.randn(n_test, d) * noise_scale
    test_x2[:, :2] = 0
    # Determine the number of labels to flip
    n_flip = int(n_train * 0.00)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

def prepare_data_fixed():

    train_y = torch.cat((torch.ones(int(n_train/2)), torch.ones(int(n_train/2))))

    feature_x = torch.zeros(d, 1)
    feature_x[0] = 1

    train_x1 = torch.matmul(train_y.unsqueeze(0).T, feature_x.T)
    r_x = n_train * random_threshold 
    train_x1[:int(r_x), 0] = u_1_strength
    train_x1[:int(r_x), 1] = 0
    train_x1[int(r_x):, 1] = u_2_strength
    train_x1[int(r_x):, 0] = 0
    train_y[int(r_x/2):int(r_x)] *= -1
    train_x1[int(r_x/2):int(r_x)] *= -1
    train_y[int(r_x + (n_train - r_x)/2):] *= -1
    train_x1[int(r_x + (n_train - r_x)/2):] *= -1
    train_x2 = torch.randn(n_train, d)* noise_scale

    test_y = torch.cat((torch.ones(int(n_test/2)), torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_x.T)
    r_y = n_test * random_threshold  
    test_x1[:int(r_y), 0] = u_1_strength
    test_x1[:int(r_y), 1] = 0
    test_x1[int(r_y):, 1] = u_2_strength
    test_x1[int(r_y):, 0] = 0
    test_y[int(r_y / 2):int(r_y)] *= -1
    test_x1[int(r_y / 2):int(r_y)] *= -1
    test_y[int(r_y + (n_test - r_y)/2):] *= -1
    test_x1[int(r_y + (n_test - r_y)/2):] *= -1
    test_x2 = torch.randn(n_test, d)* noise_scale

    # Determine the number of labels to flip
    n_flip = int(n_train * 0.00)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

def prepare_data_MTL_obtuse_angle():

    a_norm_1 = max_value_u1 * (math.sqrt((1 + theta)/2))
    b_norm_1 = max_value_u1 * (math.sqrt((1 - theta)/2))

    train_y = torch.cat((torch.ones(int(n_train/2)), torch.ones(int(n_train/2))))

    feature_x = torch.zeros(d, 1)
    feature_x[0] = 1

    train_x1 = torch.matmul(train_y.unsqueeze(0).T, feature_x.T)
    r_x = n_train * random_threshold 
    r_x_2 = n_train - r_x
    train_x1[:, 0] = a_norm_1
    train_x1[:, 1] = b_norm_1
    train_x1[int(r_x):, 1] *= -1

    train_x1[int(r_x/2):int(r_x)] *= -1
    train_x1[int(r_x): (int(r_x)+int(r_x_2/2))] *= -1

    train_y[int(r_x/2):int(r_x)] *= -1
    train_y[int(r_x + r_x_2/2):] *= -1

    train_x2 = torch.rand(n_train, d) * noise_scale
    train_x2[:, :2] = 0

    test_y = torch.cat((torch.ones(int(n_test/2)), torch.ones(int(n_test/2))))

    feature_y = torch.zeros(d, 1)
    feature_y[0] = 1

    test_x1 = torch.matmul(test_y.unsqueeze(0).T, feature_x.T)
    r_y = n_test * random_threshold  
    r_y_2 = n_test - r_y
    test_x1[:, 0] = a_norm_1
    test_x1[:, 1] = b_norm_1
    test_x1[int(r_y):, 1] *= -1

    test_x1[int(r_y/2):int(r_y)] *= -1
    test_x1[int(r_y): (int(r_y)+int(r_y_2/2))] *= -1

    test_y[int(r_y/2):int(r_y)] *= -1
    test_y[int(r_y + (r_y_2)/2):] *= -1

    test_x2 = torch.randn(n_test, d) * noise_scale
    test_x2[:, :2] = 0
    # Determine the number of labels to flip
    n_flip = int(n_train * 0.00)

    # Randomly choose indices of labels to flip
    flip_indices_train = torch.randperm(n_train)[:n_flip]

    return train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip_indices_train

def concept_specific_prompt(M, Q, K1, K2, d, L, noise_sigma, n):
    """
    Generate n prompts from the mixed model, with exactly n // K1 prompts per topic, and equal number of 1's in z[:, :, 2*k] and z[:, :, 2*k+1].
    
    Args:
        M (torch.Tensor): The dictionary matrix M, shape (d, 2*K1).
        Q (torch.Tensor): The dictionary matrix Q, shape (d, 2*K1).
        K1 (int): number of topics.
        K2 (int): number of topic-irrelevant vectors.
        d (int): dimension of the column vectors.
        L (int): Length of the (x, y) sequence is L+1. The sequence is L+1 length, the (x_{L+1}, y_{L+1}) is the query.
        noise_sigma (float): Gaussian noise of x and y.
        n (int): Number of prompts to generate.
        
    Returns:
        x (torch.Tensor): The x sequences of the prompts, shape (n, L+1, d).
        y (torch.Tensor): The y sequences of the prompts, shape (n, L+1, d).
        z (torch.Tensor): The sparse latent variables z, shape (n, L+1, 2*K1 + K2).
    """
    
    # Determine the number of prompts per topic
    n_per_topic = n // K1
    
    # Generate the z tensor
    z = torch.zeros(n, L+1, 2*K1 + K2)
    labels = torch.zeros(n)
    n_k_half = n_per_topic // 2
    for k in range(K1):
        for n_k in range(k*n_per_topic, k*n_per_topic+n_k_half): # 手动保证同concept一半是正样本一半是负样本
            z[n_k, L, :] = 0
            z[n_k, L, 2*k] = 1
            z[n_k, L, 2*k+1] = 0
            labels[n_k] = 1
            for k_prime in range(K1): # 除了k-th concept之外的sparse variable按照 1/((2*K1 + K2))概率选取，每个concept的向量只出现其一
                if k_prime != k:
                    if torch.rand(1) < 2/((2*K1 + K2)):
                        if torch.rand(1) < 1 / 2:
                            z[n_k, L, 2*k_prime] = 1
                            z[n_k, L, 2*k_prime+1] = 0
                        else:
                            z[n_k, L, 2*k_prime] = 0
                            z[n_k, L, 2*k_prime+1] = 1
        for n_k in range(k*n_per_topic+n_k_half, (k+1)*n_per_topic):
            z[n_k, L, :] = 0
            z[n_k, L, 2*k] = 0
            z[n_k, L, 2*k+1] = 1
            labels[n_k] = -1
            for k_prime in range(K1):
                if k_prime != k:
                    if torch.rand(1) < 2/((2*K1 + K2)):
                        if torch.rand(1) < 1 / 2:
                            z[n_k, L, 2*k_prime] = 1
                            z[n_k, L, 2*k_prime+1] = 0
                        else:
                            z[n_k, L, 2*k_prime] = 0
                            z[n_k, L, 2*k_prime+1] = 1
        for n_k in range(k*n_per_topic, (k+1)*n_per_topic):
            for l_n_k in range(L//2): # 手动保证同concept在demonstration一半出现和query一样的
                z[n_k, l_n_k, :] = 0
                z[n_k, l_n_k, 2*k] = 1
                z[n_k, l_n_k, 2*k+1] = 0
                for k_prime in range(K1):
                    if k_prime != k:
                        if torch.rand(1) < 2/((2*K1 + K2)):
                            if torch.rand(1) < 1 / 2:
                                z[n_k, l_n_k, 2*k_prime] = 1
                                z[n_k, l_n_k, 2*k_prime+1] = 0
                            else:
                                z[n_k, l_n_k, 2*k_prime] = 0
                                z[n_k, l_n_k, 2*k_prime+1] = 1
            for l_n_k in range(L//2, L):
                z[n_k, l_n_k, :] = 0
                z[n_k, l_n_k, 2*k + 1] = 1
                z[n_k, l_n_k, 2*k] = 0
                for k_prime in range(K1):
                    if k_prime != k:
                        if torch.rand(1) < 2/((2*K1 + K2)):
                            if torch.rand(1) < 1 / 2:
                                z[n_k, l_n_k, 2*k_prime] = 1
                                z[n_k, l_n_k, 2*k_prime+1] = 0
                            else:
                                z[n_k, l_n_k, 2*k_prime] = 0
                                z[n_k, l_n_k, 2*k_prime+1] = 1
    
    # Set the remaining z elements randomly
    z[:, :, 2*K1:] = (torch.rand(n, L+1, K2) < 1/((2*K1 + K2))).float()
    
    # Generate the x and y sequences
    x_noise = torch.randn(n, L+1, d) * noise_sigma
    x = torch.einsum('kd,nlk->nld', M, z) + x_noise
    y_noise = torch.randn(n, L+1, d) * noise_sigma
    y = torch.einsum('kd,nlk->nld', Q, z) + y_noise
    
    return x, y, z, labels, x_noise, y_noise

def dictionary_M(u, d, K1, K2, theta):
    """
    Construct the dictionary matrix M.
    
    Args:
        u (float): Magnitude of the column vectors in M.
        d (int): dimension of the column vectors.
        K1 (int): number of topics.
        K2 (int): number of topic-irrelevant vectors.
        theta (float): Cosine similarity between vectors of the same topic.
        
    Returns:
        M (torch.Tensor): The dictionary matrix M of shape (2*K1 + K2, d).
    """
    
    M = torch.zeros(2*K1 + K2, d)
    
    # Generate the first 2*K1 column vectors
    for k in range(K1):
        # Semantic vectors for the same topic
        a_norm = u * (math.sqrt((1 + theta)/2))
        b_norm = u * (math.sqrt((1 - theta)/2))
        M[2*k, :] = 0
        M[2*k+1,:] = 0
        M[2*k, 2*k] = a_norm
        M[2*k+1, 2*k] = a_norm
        M[2*k, 2*k+1] = b_norm
        M[2*k+1, 2*k+1] = -b_norm
    
    # Generate the topic-irrelevant K_2 vectors
    for k in range(K2):
        M[2*K1 + k, 2*K1 + k] = u
        
        # Ensure orthogonality with the topic-relevant vectors
        M[2*K1 + k, :2*K1] = 0
    
    return M

def dictionary_Q(q, d, K1, K2, theta):
    """
    Construct the dictionary matrix Q.
    
    Args:
        q (float): Magnitude of the column vectors in Q.
        d (int): dimension of the column vectors.
        K1 (int): number of topics.
        K2 (int): number of topic-irrelevant vectors.
        theta (float): Cosine similarity between vectors of the same topic.
        
    Returns:
        Q (torch.Tensor): The dictionary matrix Q of shape (2*K1 + K2, d).
    """
    
    Q = torch.zeros(2*K1 + K2, d)
    
    # Generate the first 2*K1 column vectors
    for k in range(K1):
        # Semantic vectors for the same topic
        a_norm = q * (math.sqrt((1 + theta)/2))
        b_norm = q * (math.sqrt((1 - theta)/2))
        Q[2*k, :] = 0
        Q[2*k+1,:] = 0
        Q[2*k, 2*k] = a_norm
        Q[2*k+1, 2*k] = a_norm
        Q[2*k, 2*k+1] = b_norm
        Q[2*k+1, 2*k+1] = -b_norm
    
    Q[2*K1+1:, :] = 0
    
    return Q

def prepare_data_ICL():
    # Construct the dictionary matrices
    M = dictionary_M(u, d, K1, K2, theta)
    Q = dictionary_Q(q, d, K1, K2, theta)

    # Generate training and test data
    x_train, y_train, z_train, labels_train, x_train_noise, y_train_noise = concept_specific_prompt(M, Q, K1, K2, d, L, noise_sigma, n_train)
    x_test, y_test, z_test, labels_test, x_test_noise, y_test_noise = concept_specific_prompt(M, Q, K1, K2, d, L, noise_sigma, n_test)

if __name__ == "__main__":

    # seed = 3407
    # n_train = 200
    # n_test = 2000
    # d = 2000

    # # min_value_u1 = 4.5
    # # min_value_u2 = 5

    # # noise_scale = 3
    # # flip_proportion = 0.0
    # # std = 0.5

    # n_noise_train = 100

    # noise_scale = 1.0
    # random_threshold = 0.9
    # u_1_strength = 8
    # u_2_strength = 8

    # theta = 0.4

    # train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip = prepare_data_fixed()
    
    # with open(f'shared_data_{u_1_strength}u1_{u_2_strength}u2_{random_threshold}fixed_n={n_train}_noise{noise_scale}.pkl', 'wb') as file:
    #     pickle.dump((train_x1, train_x2, train_y, test_x1, test_x2, test_y, flip), file)

    # Parameters of instance
    n_train = 200
    n_test = 5000
    d = 1000
    m = 50
    theta = 0.5
    K1 = 2
    K2 = 100
    u = 10
    q = 10
    sigma_0 = 0.1
    sigma_1 = 0.01
    noise_sigma = 0.5
    L = 4  # Length of the (x, y) sequence

    # # Construct the dictionary matrices
    M = dictionary_M(u, d, K1, K2, theta)
    Q = dictionary_Q(q, d, K1, K2, theta)
    x_train, y_train, z_train, labels_train, x_train_noise, y_train_noise = concept_specific_prompt(M, Q, K1, K2, d, L, noise_sigma, n_train)
    x_test, y_test, z_test, labels_test, x_test_noise, y_test_noise = concept_specific_prompt(M, Q, K1, K2, d, L, noise_sigma, n_test)

    with open(f'shared_prompts_u_{u}_q_{q}_K1_{K1}_K2_{K2}_sigma0_{sigma_0}_sigma1_{sigma_1}_noisesigma_{noise_sigma}_L_{L}_d_{d}_m_{m}_theta_{theta}_ntrain_{n_train}_ntest_{n_test}.pkl', 'wb') as file:
        pickle.dump((M, Q, x_train, y_train, z_train, labels_train, x_test, y_test, z_test, labels_test, x_train_noise, y_train_noise, x_test_noise, y_test_noise), file)

