# -*- coding: utf-8 -*-

from __future__ import print_function, division

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
from torchvision import datasets, transforms
import torch.backends.cudnn as cudnn
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
#from PIL import Image
import time
import os
import collections
from tqdm import tqdm
import model as model_repo

from random_erasing import RandomErasing
from dgfolder import DGFolder
import yaml
from shutil import copyfile
from circle_loss import CircleLoss, convert_label_to_similarity
from instance_loss import InstanceLoss
from ODFA import ODFA
from utils import save_network
version =  torch.__version__
#fp16
try:
    from apex.fp16_utils import *
    from apex import amp
    from apex.optimizers import FusedSGD
except ImportError: # will be 3.x series
    print('This is not an error. If you want to use low precision, i.e., fp16, please install the apex with cuda support (https://github.com/NVIDIA/apex) and update pytorch to 1.0')

from pytorch_metric_learning import losses, miners #pip install pytorch-metric-learning
import copy

######################################################################
# Options
# --------
parser = argparse.ArgumentParser(description='Training')
parser.add_argument('--gpu_ids',default='0', type=str,help='gpu_ids: e.g. 0  0,1,2  0,2')
parser.add_argument('--name', required=True, type=str, help='output model name') # default='ft_ResNet50'
# data
parser.add_argument('--data_dir',default='../Market/pytorch',type=str, help='training dir path')
parser.add_argument('--train_all', action='store_true', help='use all training data' )
parser.add_argument('--batchsize', default=256, type=int, help='batchsize')
parser.add_argument('--color_jitter', action='store_true', help='use color jitter in training' )
parser.add_argument('--erasing_p', default=0, type=float, help='Random Erasing probability, in [0,1]')
parser.add_argument('--DG', action='store_true', help='use extra DG-Market Dataset for training. Please download it from https://github.com/NVlabs/DG-Net#dg-market.' )
# optimizer
parser.add_argument('--lr', default=1e-2, type=float, help='learning rate')
parser.add_argument('--weight_decay', default=0.3, type=float, help='Weight decay. More Regularization Smaller Weight.')
parser.add_argument('--total_epoch', default=60, type=int, help='total training epoch')
parser.add_argument('--fp16', action='store_true', help='use float16 instead of float32, which will save about 50%% memory' )
parser.add_argument('--cosine', action='store_true', help='use cosine lrRate' )
parser.add_argument('--FSGD', action='store_true', help='use fused sgd, which will speed up trainig slightly. apex is needed.' )
# backbone
parser.add_argument('--linear_num', default=256, type=int, help='feature dimension: 512 or default or 0 (linear=False)')
parser.add_argument('--stride', default=2, type=int, help='stride')
parser.add_argument('--droprate', default=0.1, type=float, help='drop rate')
parser.add_argument('--use_dense', action='store_true', help='use densenet121' )
parser.add_argument('--use_swin', action='store_true', help='use swin transformer 224x224' )
parser.add_argument('--use_swinv2', action='store_true', help='use swin transformerv2' )
parser.add_argument('--use_efficient', action='store_true', help='use efficientnet-b4' )
parser.add_argument('--use_NAS', action='store_true', help='use NAS' )
parser.add_argument('--use_hr', action='store_true', help='use hrNet' )
parser.add_argument('--use_convnext', action='store_true', help='use ConvNext' )
parser.add_argument('--use_vit', action='store_true', help='use Vit' )
parser.add_argument('--ibn', action='store_true', help='use resnet+ibn' )
parser.add_argument('--PCB', action='store_true', help='use PCB+ResNet50' )
parser.add_argument('--use_hma', action='store_true', help='use dai model' )
parser.add_argument('--use_pretrain', action='store_true', help='use pretrain model' )
# loss
parser.add_argument('--warm_epoch', default=0, type=int, help='the first K epoch that needs warm up')
parser.add_argument('--arcface', action='store_true', help='use ArcFace loss' )
parser.add_argument('--circle', action='store_true', help='use Circle loss' )
parser.add_argument('--cosface', action='store_true', help='use CosFace loss' )
parser.add_argument('--contrast', action='store_true', help='use contrast loss' )
parser.add_argument('--instance', action='store_true', help='use instance loss' )
parser.add_argument('--ins_gamma', default=32, type=int, help='gamma for instance loss')
parser.add_argument('--triplet', action='store_true', help='use triplet loss' )
parser.add_argument('--lifted', action='store_true', help='use lifted loss' )
parser.add_argument('--sphere', action='store_true', help='use sphere loss' )
parser.add_argument('--adv', default=0.0, type=float, help='use adv loss as 1.0' )
parser.add_argument('--aiter', default=10, type=float, help='use adv loss with iter' )
parser.add_argument('--num_workers', default=1, type=int, help='number of workers for dataloader' )
parser.add_argument('--dont_test', action='store_true', help='do not run test after training' )
parser.add_argument('--dont_preload', action='store_true', help='do not run preload for image datasets(preload requires much memory)' )
parser.add_argument('--patch_size', default=8, type=int, help='patch size for hma')
parser.add_argument('--embed_size', default=96, type=int, help='patch size for hma')
parser.add_argument('--depth', default=1, type=int, help='patch size for hma')
parser.add_argument('--variant', default='', type=str, help='variants of ablation study (att,avg,wo_glo,wo_loc)')

opt = parser.parse_args()

model_repo.USE_PRETRAINED = opt.use_pretrain
fp16 = opt.fp16
data_dir = opt.data_dir
name = opt.name
str_ids = opt.gpu_ids.split(',')
gpu_ids = []
for str_id in str_ids:
    if str_id == '': continue;
    gid = int(str_id)
    if gid >=0:
        gpu_ids.append(gid)
opt.gpu_ids = gpu_ids
# set gpu ids
if len(gpu_ids)>0:
    #torch.cuda.set_device(gpu_ids[0])
    cudnn.enabled = True
    cudnn.benchmark = True
use_compile=True
######################################################################
# Load Data
# ---------
#

if opt.use_swin:
    h, w = 224, 224
else:
    h, w = 256, 128

dataset_name = os.path.basename(os.path.abspath(os.path.join(opt.data_dir, os.path.pardir)))  # .../Datasets/xxx/pytorch
cur_name = f'{name}_{dataset_name}_{opt.batchsize}_{opt.lr}_{opt.droprate}_{opt.weight_decay}_{opt.depth}_{opt.patch_size}_{opt.total_epoch}'
dir_name = os.path.join('./model', cur_name)
if not os.path.exists(dir_name):
    os.makedirs(dir_name)
else:
    ans ='y'# input('Running case %s is already exist, would you like to cover? y/[n]'%dir_name)
    if not ans.startswith('y'):
        print('Exit')
        exit(0)

transform_train_list = [
        #transforms.RandomResizedCrop(size=128, scale=(0.75,1.0), ratio=(0.75,1.3333), interpolation=3), #Image.BICUBIC)
        transforms.Resize((h, w), interpolation=3),
        transforms.Pad(10),
        transforms.RandomCrop((h, w)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]

transform_val_list = [
        transforms.Resize(size=(h, w),interpolation=3), #Image.BICUBIC
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]

if opt.PCB:
    transform_train_list = [
        transforms.Resize((384,192), interpolation=3),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
    transform_val_list = [
        transforms.Resize(size=(384,192),interpolation=3), #Image.BICUBIC
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]

if opt.erasing_p>0:
    transform_train_list = transform_train_list +  [RandomErasing(probability = opt.erasing_p, mean=[0.0, 0.0, 0.0])]

if opt.color_jitter:
    transform_train_list = [transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0)] + transform_train_list

print(transform_train_list)
data_transforms = {
    'train': transforms.Compose( transform_train_list ),
    'val': transforms.Compose(transform_val_list),
}


train_all = ''
if opt.train_all:
     train_all = '_all'


class PreLoadImageDataset(torch.utils.data.Dataset):
    r"""
    直接将全部的图片执行预处理后，读取到内存中，然后保存到磁盘上
    如果已保存到磁盘，读取到内存。
    如果觉得会爆内存，就使用--dont_preload
    """

    def __init__(self, ds: datasets.ImageFolder):
        super().__init__()
        split_name = os.path.basename(ds.root)
        processed_store_path = os.path.join(ds.root, '..', 'tensor', split_name)
        imgs_save_path = os.path.join(processed_store_path, 'imgs.pt')
        label_save_path = os.path.join(processed_store_path, 'labels.pt')
        if os.path.exists(processed_store_path):
            print(f"Load preprocessed dataset from {processed_store_path}")
            self.imgs = torch.load(imgs_save_path, weights_only=True)
            self.labels = torch.load(label_save_path, weights_only=True)    
        else:
            i, l = ds[0]
            img_shape = i.shape
            # label_shape = 1
            self.imgs = torch.empty([len(ds), *img_shape], dtype=torch.float16)
            print(f"{self.imgs.shape=}")
            self.labels = torch.empty([len(ds)], dtype=torch.long)
            B=256
            for i, (img, label) in enumerate(tqdm(torch.utils.data.DataLoader(ds, 
                batch_size=B, num_workers=opt.num_workers, shuffle=False,
                pin_memory=True), 'preload dataset', ncols=60)):
                self.imgs[i*B:(i+1)*B]=img
                self.labels[i*B:(i+1)*B]=label
            os.makedirs(processed_store_path)
            torch.save(self.imgs, imgs_save_path,)
            torch.save(self.labels, label_save_path)

    def __getitem__(self, index):
        return self.imgs[index].to(torch.float32), self.labels[index]

    def __len__(self):
        return len(self.imgs)


image_datasets = {}
image_datasets['train'] = datasets.ImageFolder(os.path.join(data_dir, 'train' + train_all),
                                          data_transforms['train'])
image_datasets['val'] = datasets.ImageFolder(os.path.join(data_dir, 'val'),
                                          data_transforms['val'])
used_datasets = image_datasets
if not opt.dont_preload:
    preload_datasets = {}
    preload_datasets['train'] = PreLoadImageDataset(image_datasets['train'])
    preload_datasets['val'] = PreLoadImageDataset(image_datasets['val'])
    used_datasets = preload_datasets
dataloaders = {x: torch.utils.data.DataLoader(used_datasets[x], batch_size=opt.batchsize,
                                             shuffle=x=='train', drop_last=x=='train',
                                             num_workers=opt.num_workers, pin_memory=True,
                                             prefetch_factor=2, persistent_workers=True) # 8 workers may work faster
              for x in ['train', 'val']}
# Use extra DG-Market Dataset for training. Please download it from https://github.com/NVlabs/DG-Net#dg-market.
if opt.DG:
    if not os.path.isdir('../DG-Market'):
        os.system('gdown 126Gn90Tzpk3zWp2c7OBYPKc-ZjhptKDo')
        os.system('unzip DG-Market.zip -d ../')
        os.system('rm DG-Market.zip')
        
    image_datasets['DG'] = DGFolder(os.path.join('../DG-Market' ),
                                          data_transforms['train'])
    dataloaders['DG'] = torch.utils.data.DataLoader(image_datasets['DG'], batch_size = max(8, opt.batchsize//2),
                                             shuffle=True, num_workers=opt.num_workers, pin_memory=True)
    DGloader_iter = enumerate(dataloaders['DG'])

dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
class_names = image_datasets['train'].classes

use_gpu = torch.cuda.is_available()

since = time.time()
inputs, classes = next(iter(dataloaders['train']))
print(time.time()-since)
######################################################################
# Training the model
# ------------------
#
# Now, let's write a general function to train a model. Here, we will
# illustrate:
#
# -  Scheduling the learning rate
# -  Saving the best model
#
# In the following, parameter ``scheduler`` is an LR scheduler object from
# ``torch.optim.lr_scheduler``.

y_loss = {} # loss history
y_loss['train'] = []
y_loss['val'] = []
y_err = {}
y_err['train'] = []
y_err['val'] = []

def fliplr(img):
    '''flip horizontal'''
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long().cuda()  # N x C x H x W
    img_flip = img.index_select(3,inv_idx)
    return img_flip


def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    global dir_name
    save_pth_dir = dir_name
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    since = time.time()

    # best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    log_file = open(os.path.join(save_pth_dir, 'train_log.txt'), 'w')
    print(model, file=log_file, flush=True)
    # 获取embedding_size
    if hasattr(model, 'linear_num'):
        embedding_size = model.linear_num
    else:
        embedding_size = 512  # 默认值
    print(f'save to {save_pth_dir}')
    for epoch in range(num_epochs):
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 10)

        # 每个epoch都有训练和验证阶段
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # 设置模型为训练模式
            else:
                model.eval()   # 设置模型为评估模式

            running_loss = 0.0
            running_corrects = 0

            # 遍历数据
            for i, (inputs, labels) in enumerate(tqdm(dataloaders[phase], phase, ncols=60)):
                # print(f'Processing batch {i+1}/{len(dataloaders[phase])}')
                inputs = inputs.to(device)
                labels = labels.to(device)

                # 梯度清零
                optimizer.zero_grad()

                # 前向传播
                with torch.set_grad_enabled(phase == 'train'):
                    # print('Forward pass...')
                    outputs = model(inputs)
                    # print('Output shape:', outputs[0].shape if isinstance(outputs, tuple) else outputs.shape)
                    _, preds = torch.max(outputs[0] if isinstance(outputs, tuple) else outputs, 1)
                    loss = criterion(outputs[0] if isinstance(outputs, tuple) else outputs, labels)
                    loss_item = loss.item()
                    # print('Loss computed:', loss.item())

                    # 反向传播 + 优化
                    if phase == 'train':
                        # print('Backward pass...')
                        if epoch < opt.warm_epoch:
                            loss = loss * (epoch + 1) / opt.warm_epoch

                        loss.backward()
                        optimizer.step()

                # 统计
                running_loss += loss_item * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                # print(f'Batch {i+1} completed. Loss: {loss.item():.4f}')

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            cur = time.time()
            delta = cur - since; mins = delta // 60; 
            hours = mins // 60; mins = mins % 60
            secs = int(delta) % 60
            print(f'{hours:2.0f}:{mins:2.0f}:{secs:2.0f} epoch {epoch}'+'{} Loss: {:.4f} Acc: {:.4f}'.format(
                phase, epoch_loss, epoch_acc))
            print(f'{hours:2.0f}:{mins:2.0f}:{secs:2.0f} epoch {epoch}'+'{} Loss: {:.4f} Acc: {:.4f}'.format(
                phase, epoch_loss, epoch_acc), file=log_file, flush=True)

            # 深度复制模型
            torch.save(model.state_dict(), os.path.join(save_pth_dir, 'net_%s.pth'%epoch))
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                # best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), os.path.join(save_pth_dir, 'net_last.pth'))

        print()

    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60))
    print('Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60), file=log_file, flush=True)
    print('Best val Acc: {:4f}'.format(best_acc))
    print('Best val Acc: {:4f}'.format(best_acc), file=log_file, flush=True)
    print(f'save to {save_pth_dir}')
    # 加载最佳模型权重
    # best_model_wts = torch.load(os.path.join(save_pth_dir, 'net_last.pth'))
    # model.load_state_dict(best_model_wts)
    # return model

######################################################################
# Draw Curve
#---------------------------
x_epoch = []
fig = plt.figure()
ax0 = fig.add_subplot(121, title="loss")
ax1 = fig.add_subplot(122, title="top1err")
def draw_curve(current_epoch):
    x_epoch.append(current_epoch)
    ax0.plot(x_epoch, y_loss['train'], 'bo-', label='train')
    ax0.plot(x_epoch, y_loss['val'], 'ro-', label='val')
    ax1.plot(x_epoch, y_err['train'], 'bo-', label='train')
    ax1.plot(x_epoch, y_err['val'], 'ro-', label='val')
    if current_epoch == 0:
        ax0.legend()
        ax1.legend()
    fig.savefig( os.path.join('./model',name,'train.jpg'))


######################################################################
# Finetuning the convnet
# ----------------------
#
# Load a pretrainied model and reset final fully connected layer.
#

return_feature = opt.arcface or opt.cosface or opt.circle or opt.triplet or opt.contrast or opt.instance or opt.lifted or opt.sphere

from model import (ft_net, ft_net_dense, ft_net_hr, ft_net_swin, ft_net_swinv2, ft_net_convnext, 
                   ft_net_efficient, ft_net_NAS, ft_net_vit, PCB, ft_hma)
if opt.use_dense:
    model = ft_net_dense(len(class_names), opt.droprate, opt.stride, circle = return_feature, linear_num=opt.linear_num)
elif opt.use_NAS:
    model = ft_net_NAS(len(class_names), opt.droprate, linear_num=opt.linear_num)
elif opt.use_swin:
    model = ft_net_swin(len(class_names), opt.droprate, opt.stride, circle = return_feature, linear_num=opt.linear_num)
elif opt.use_swinv2:
    model = ft_net_swinv2(len(class_names), (h, w), opt.droprate, opt.stride, circle = return_feature, linear_num=opt.linear_num)
elif opt.use_efficient:
    model = ft_net_efficient(len(class_names), opt.droprate, circle = return_feature, linear_num=opt.linear_num)
elif opt.use_hr:
    model = ft_net_hr(len(class_names), opt.droprate, circle = return_feature, linear_num=opt.linear_num)
elif opt.use_convnext:
    model = ft_net_convnext(len(class_names), opt.droprate, circle = return_feature, linear_num=opt.linear_num)
elif opt.use_vit:
    model = ft_net_vit(len(class_names), opt.droprate, circle = return_feature, linear_num=opt.linear_num)
elif opt.use_hma:
    model = ft_hma(len(class_names), droprate=opt.droprate, circle = return_feature, linear_num=opt.linear_num, var=opt.variant,
                   patch_size=opt.patch_size, embed_size=opt.embed_size, depth=opt.depth)
    use_compile=False  # compile起来太慢了，40多分钟够跑十几个epoch了
else:
    model = ft_net(len(class_names), opt.droprate, opt.stride, circle = return_feature, ibn=opt.ibn, linear_num=opt.linear_num)

if opt.PCB:
    model = PCB(len(class_names))

opt.nclasses = len(class_names)

# model to gpu
model = model.cuda()

optim_name = optim.AdamW #apex.optimizers.FusedSGD
if opt.FSGD: # apex is needed
    optim_name = FusedSGD

if torch.cuda.get_device_capability()[0]>6 and len(opt.gpu_ids)==1 and int(version[0])>1 and use_compile: # should be >=7 and one gpu
    torch.set_float32_matmul_precision('high')
    print("Compiling model... The first epoch may be slow, which is expected!")
    # https://huggingface.co/docs/diffusers/main/en/optimization/torch2.0
    model = torch.compile(model, mode="reduce-overhead", dynamic = True) # pytorch 2.0

if len(opt.gpu_ids)>1:
    model = torch.nn.DataParallel(model, device_ids=opt.gpu_ids) 
    if not opt.PCB:
        ignored_params = list(map(id, model.module.classifier.parameters() ))
        base_params = filter(lambda p: id(p) not in ignored_params, model.module.parameters())
        classifier_params = model.module.classifier.parameters()
        optimizer_ft = optim_name([
             {'params': base_params, 'lr': 0.1*opt.lr},
             {'params': classifier_params, 'lr': opt.lr}
         ], weight_decay=opt.weight_decay, nesterov=True) # momentum=0.9,
    else:
        ignored_params = list(map(id, model.module.model.fc.parameters() ))
        ignored_params += (list(map(id, model.module.classifier0.parameters() ))
                     +list(map(id, model.module.classifier1.parameters() ))
                     +list(map(id, model.module.classifier2.parameters() ))
                     +list(map(id, model.module.classifier3.parameters() ))
                     +list(map(id, model.module.classifier4.parameters() ))
                     +list(map(id, model.module.classifier5.parameters() ))
                     #+list(map(id, model.module.classifier6.parameters() ))
                     #+list(map(id, model.module.classifier7.parameters() ))
                      )
        base_params = filter(lambda p: id(p) not in ignored_params, model.module.parameters())
        classifier_params = filter(lambda p: id(p) in ignored_params, model.module.parameters())
        optimizer_ft = optim_name([
             {'params': base_params, 'lr': 0.1*opt.lr},
             {'params': classifier_params, 'lr': opt.lr}
         ], weight_decay=opt.weight_decay, momentum=0.9, nesterov=True)
else:
    if not opt.PCB:
        ignored_params = list(map(id, model.classifier.parameters() ))
        base_params = filter(lambda p: id(p) not in ignored_params, model.parameters())
        classifier_params = model.classifier.parameters()
        optimizer_ft = optim_name([
             {'params': base_params, 'lr': 0.1*opt.lr},
             {'params': classifier_params, 'lr': opt.lr}
         ], weight_decay=opt.weight_decay) # momentum=0.9, nesterov=True
    else:
        ignored_params = list(map(id, model.model.fc.parameters() ))
        ignored_params += (list(map(id, model.classifier0.parameters() )) 
                     +list(map(id, model.classifier1.parameters() ))
                     +list(map(id, model.classifier2.parameters() ))
                     +list(map(id, model.classifier3.parameters() ))
                     +list(map(id, model.classifier4.parameters() ))
                     +list(map(id, model.classifier5.parameters() ))
                     #+list(map(id, model.classifier6.parameters() ))
                     #+list(map(id, model.classifier7.parameters() ))
                      )
        base_params = filter(lambda p: id(p) not in ignored_params, model.parameters())
        classifier_params = filter(lambda p: id(p) in ignored_params, model.parameters())
        optimizer_ft = optim_name([
             {'params': base_params, 'lr': 0.1*opt.lr},
             {'params': classifier_params, 'lr': opt.lr}
         ], weight_decay=opt.weight_decay, momentum=0.9, nesterov=True)

# Decay LR by a factor of 0.1 every 40 epochs
step_size=max(opt.total_epoch*2//3,1)
exp_lr_scheduler = optim.lr_scheduler.StepLR(optimizer_ft, step_size=step_size, gamma=0.1)
if opt.cosine:
    exp_lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_ft, opt.total_epoch, eta_min=0.01*opt.lr)

######################################################################
# Train and evaluate
# ^^^^^^^^^^^^^^^^^^
#
# It should take around 1-2 hours on GPU. 
#

#record every run
copyfile('./train.py', dir_name+'/train.py')
copyfile('./model.py', dir_name+'/model.py')
if opt.use_hma:
    copyfile('./hma.py', dir_name+'/hma.py')

# save opts
with open('%s/opts.yaml'%dir_name,'w') as fp:
    yaml.dump(vars(opt), fp, default_flow_style=False)

criterion = nn.CrossEntropyLoss()

if fp16:
    #model = network_to_half(model)
    #optimizer_ft = FP16_Optimizer(optimizer_ft, static_loss_scale = 128.0)
    model, optimizer_ft = amp.initialize(model, optimizer_ft, opt_level = "O1")


train_model(model, criterion, optimizer_ft, exp_lr_scheduler, num_epochs=opt.total_epoch)

# release memory for test
del model
del optimizer_ft
import gc
gc.collect()
torch.cuda.empty_cache()

gpu_ids_str = ','.join(str(g) for g in gpu_ids)
if not opt.dont_test:
    print("Execute test:")
    copy_file_cmd = f'cp {dir_name}/model.py ./model.py'
    if os.path.exists(os.path.join(dir_name, 'hma.py')):
        copy_file_cmd += f'&& cp {dir_name}/hma.py ./hma.py'
    print    (copy_file_cmd)
    os.system(copy_file_cmd)
    print    (f'python test.py --name {cur_name} --gpu_ids {gpu_ids_str} '
              f'--test_dir {opt.data_dir}')
    os.system(f'python test.py --name {cur_name} --gpu_ids {gpu_ids_str} '
              f'--test_dir {opt.data_dir}')
